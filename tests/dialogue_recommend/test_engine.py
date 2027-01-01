import json

import pytest

from app.api.dialogue_recommend.search_games import GameAttributes
from app.api.dialogue_recommend.choose_question import build_catalog
from app.api.dialogue_recommend.conversation_state import Candidate, ChatState, TurnUpdate
from app.api.dialogue_recommend.engine import DialogueEngine, DialogueRequest, ParserUnavailable
from app.api.dialogue_recommend.screen_view import Names


class NamesReader:
    def query(self, cypher, **params):
        if "g.price AS price" in cypher:
            return [{"appid": str(i), "name": f"Game {i}", "price": float(i)} for i in range(30)]
        if "MATCH (t:Tag)" in cypher:
            return [{"tag_id": "genre:action", "name": "Action"}, {"tag_id": "usertag:co_op", "name": "Co-op"},
                    {"tag_id": "usertag:horror", "name": "Horror"}]
        if "MATCH (s:Studio)" in cypher:
            return [{"studio_id": "valve", "name": "Valve"}]
        raise AssertionError(cypher)


# 30 games: even ones are Action, multiples of 3 Co-op, multiples of 5 Horror.
GAMES = {
    str(i): GameAttributes(
        tag_keys=frozenset({"tag:action"} if i % 2 == 0 else set()) | ({"tag:co_op"} if i % 3 == 0 else set())
        | ({"tag:horror"} if i % 5 == 0 else set()),
        studio_keys=frozenset({"studio:valve"} if i < 10 else set()), price=float(i), players=0)
    for i in range(30)
}
CATALOG = build_catalog(GAMES, {"tag:action": {"genre", "usertag"}, "tag:co_op": {"usertag"},
                                "tag:horror": {"usertag"}})


class FakeRetriever:
    """Hard filter on firm keys and exclude; tentative keys only order (most met first), like G-tier."""

    def __init__(self):
        self.states = []

    def retrieve(self, state, k):
        self.states.append(state)
        out = []
        for appid in GAMES:
            if appid in state.unavailable_appids():
                continue
            if any(not CATALOG.has(appid, key) for key in state.firm):
                continue
            if any(CATALOG.has(appid, key) for key in state.exclude):
                continue
            price = GAMES[appid].price
            if (state.max_price is not None and price > state.max_price) or \
                    (state.min_price is not None and price <= state.min_price):
                continue
            met = sum(CATALOG.has(appid, key) for key in state.tentative)
            out.append(Candidate(appid=appid, score=1.0 + met))
        return sorted(out, key=lambda c: (-c.score, int(c.appid)))[:k]


def engine(parse=None, tmp_path=None, context=None):
    return DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader()),
                          lambda appids: {}, parse, mode="tier", log_root=tmp_path, context=context)


def test_free_text_is_tentative_and_the_list_shows_unmet_checks(tmp_path):
    parse = lambda text: TurnUpdate(include=["tag:co_op", "tag:horror"])
    e = engine(parse, tmp_path)
    response = e.turn(DialogueRequest(text="協力プレイのホラー"))
    state = ChatState(**response["state"])
    assert state.tentative == ["tag:co_op", "tag:horror"]
    assert state.turn == 1
    assert len(state.shown) == 10
    view = response["turn"]
    assert view["state"]["tentative"] == ["tag:co_op", "tag:horror"]
    assert [a["label"] for a in view["user"]["include"]] == ["Co-op", "Horror"]
    first = view["candidates"][0]
    assert first["appid"] == "0"  # meets both
    assert all(check["tentative"] for check in first["checks"])
    # past the games meeting both, the list shows which tentative condition a game misses
    assert any(not check["ok"] for c in view["candidates"] for check in c["checks"])
    assert view["question"] is not None
    assert response["state"]["asked"] == [view["question"]["key"]]
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert log[0]["retriever"] == "tier" and len(log[0]["shown"]) == 10
    assert log[0]["unmet_tentative"]["0"] == []


def test_answers_and_buttons_are_firm(tmp_path):
    e = engine(None, tmp_path)
    state = ChatState(include=["tag:co_op", "tag:horror"], tentative=["tag:co_op", "tag:horror"], turn=1)
    response = e.turn(DialogueRequest(state=state, confirm=["tag:co_op"], remove=["tag:horror"],
                                      answer={"key": "tag:action", "answer": "no"}))
    after = ChatState(**response["state"])
    assert after.include == ["tag:co_op"] and after.tentative == []
    assert after.exclude == ["tag:action"]
    assert "tag:horror" in after.asked and "tag:horror" not in after.exclude
    assert after.turn == 2
    assert all(CATALOG.has(c["appid"], "tag:co_op") and not CATALOG.has(c["appid"], "tag:action")
               for c in response["turn"]["candidates"])


def test_confirm_ignores_keys_that_are_not_tentative(tmp_path):
    e = engine(None, tmp_path)
    response = e.turn(DialogueRequest(state=ChatState(), confirm=["tag:horror"]))
    assert ChatState(**response["state"]).include == []


def test_card_buttons_set_a_firm_anchor_or_reject(tmp_path):
    e = engine(None, tmp_path)
    state = ChatState(anchors=["4"], relation="similar", tentative_relation=True, shown=["1", "2"])
    after = ChatState(**e.turn(DialogueRequest(state=state, card={"appid": "2", "action": "same_developer"}))["state"])
    assert after.anchors == ["2"] and after.relation == "same_developer" and not after.tentative_relation
    after = ChatState(**e.turn(DialogueRequest(state=state, card={"appid": "2", "action": "reject"}))["state"])
    assert after.rejected == ["2"] and after.anchors == ["4"]


def test_confirm_relation(tmp_path):
    e = engine(None, tmp_path)
    state = ChatState(anchors=["4"], relation="similar", tentative_relation=True)
    after = ChatState(**e.turn(DialogueRequest(state=state, confirm_relation=True))["state"])
    assert not after.tentative_relation


def test_text_without_parser_raises(tmp_path):
    with pytest.raises(ParserUnavailable):
        engine(None, tmp_path).turn(DialogueRequest(text="ホラー"))


def test_state_from_the_browser_is_validated(tmp_path):
    e = engine(None, tmp_path)
    request = DialogueRequest.model_validate({"state": {"include": ["tag:co_op", "DROP TABLE", "tag:x" * 99],
                                                        "shown": ["1", "abc"]}})
    response = e.turn(request)
    assert ChatState(**response["state"]).include == ["tag:co_op"]


def test_no_results_ask_nothing(tmp_path):
    e = engine(None, tmp_path)
    every_horror_game_rejected = ChatState(include=["tag:horror"], rejected=[str(i) for i in range(0, 30, 5)])
    response = e.turn(DialogueRequest(state=every_horror_game_rejected))
    assert response["turn"]["candidates"] == []
    assert response["turn"]["question"] is None and response["turn"]["why"] is None


def test_japanese_tag_names():
    class JapaneseNamesReader(NamesReader):
        def query(self, cypher, **params):
            rows = super().query(cypher, **params)
            for row in rows:
                if row.get("tag_id") == "usertag:co_op":
                    row["name_ja"] = "協力プレイ"
            return rows

    names = Names(JapaneseNamesReader())
    assert names.attribute("tag:co_op", "ja")["label"] == "協力プレイ"
    assert names.attribute("tag:co_op", "en")["label"] == "Co-op"
    assert names.attribute("tag:horror", "ja")["label"] == "Horror"


def test_nothing_fits_offers_conditions_to_drop_never_exclusions(tmp_path):
    e = engine(None, tmp_path)
    # Co-op and Horror both: 0, 15. Action excluded: 15 left. Budget under 10 leaves none.
    state = ChatState(include=["tag:co_op", "tag:horror"], exclude=["tag:action"], max_price=10)
    response = e.turn(DialogueRequest(state=state))
    view = response["turn"]
    assert view["candidates"] == []
    relax = view["relax"]
    kinds = [(r["kind"], r["key"]) for r in relax]
    assert ("budget", None) in kinds
    assert all(r["kind"] != "exclude" for r in relax)
    assert relax == sorted(relax, key=lambda r: -r["count"])
    budget = next(r for r in relax if r["kind"] == "budget")
    assert budget["count"] == 1 and budget["attribute"] is None  # game 15
    co_op = next(r for r in relax if r["key"] == "tag:co_op")
    assert co_op["attribute"]["label"] == "Co-op"
    assert co_op["count"] == 1  # horror, not action, under 10: game 5
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert log[-1]["relax"] == relax_without_labels(relax)


def relax_without_labels(relax):
    return [{k: v for k, v in r.items() if k != "attribute"} for r in relax]


def test_relaxations_only_when_nothing_fits(tmp_path):
    response = engine(None, tmp_path).turn(DialogueRequest(state=ChatState(include=["tag:co_op"])))
    assert response["turn"]["candidates"] and response["turn"]["relax"] == []


def test_clear_budget_and_anchor(tmp_path):
    e = engine(None, tmp_path)
    state = ChatState(max_price=5, min_price=1, anchors=["3"], relation="same_developer")
    after = ChatState(**e.turn(DialogueRequest(state=state, clear_budget=True))["state"])
    assert after.max_price is None and after.min_price is None and after.anchors == ["3"]
    after = ChatState(**e.turn(DialogueRequest(state=state, clear_anchor=True))["state"])
    assert after.anchors == [] and after.relation is None and after.max_price == 5


# ---- a later message, read in the context of the conversation (next_message.py) ----

from pydantic import Field  # noqa: E402

from app.api.dialogue_recommend.read_message.next_message import ContextReader, ContextReading  # noqa: E402
from app.api.dialogue_recommend.conversation_state import RecentAnswer, RecentRead, RecentTurn, apply_update  # noqa: E402


class FakeParse(TurnUpdate):
    unmatched: list[str] = Field(default_factory=list)


class FakeParser:
    """The parser's readings by text; any other text reads as nothing."""

    def __init__(self, readings=None):
        self.readings = readings or {}
        self.texts = []

    def __call__(self, text):
        self.texts.append(text)
        return self.readings.get(text, FakeParse())


def changes(**given):
    """reconcile's changes: nothing, but what is given."""
    added = {"include": [], "exclude": [], "anchors": [], **given.pop("added", {})}
    return {"vetoed": [], "answer_vetoed": False, "ungrounded": [], "removed": [], "kept": [], "reversed": [],
            "dropped_anchors": [], "cleared": [], "answer": "none", "added": added, "relation": None, "max_price": None, "min_price": None,
            **given}


class FakeContext:
    """next_message.ContextReader.read: records its calls; `reading(state, pending, text)` is what it reads."""

    def __init__(self, reading=None):
        self.reading = reading or (lambda state, pending, text: ContextReading(state=state, changes=changes()))
        self.calls = []

    def __call__(self, state, pending, text, lang):
        self.calls.append({"state": state, "pending": pending, "text": text, "lang": lang})
        return self.reading(state, pending, text)


class Questions:
    """A questioner that asks the given keys in turn."""

    def __init__(self, *keys):
        self.keys = list(keys)

    def choose(self, state, candidates):
        return self.keys.pop(0) if self.keys else None


class AllGames:
    """Every game not shown or rejected yet, whatever the conditions."""

    def retrieve(self, state, k):
        return [Candidate(appid=str(i), score=1.0) for i in range(30) if str(i) not in state.unavailable_appids()][:k]


FIRST = "夜に友達と遊べるやつ"


def test_a_first_message_goes_to_the_parser_and_a_later_one_to_the_context_reader(tmp_path):
    parser = FakeParser({FIRST: FakeParse(include=["tag:co_op", "tag:horror"], unmatched=["夜に"])})
    context = FakeContext()
    e = engine(parser, tmp_path, context)
    first = e.turn(DialogueRequest(text=FIRST))
    question = first["turn"]["question"]["key"]
    assert parser.texts == [FIRST] and context.calls == []
    assert first["state"]["pending"] == question
    assert first["state"]["recent"] == [{"user": FIRST, "button": None, "asked": question, "read": {
        "include": ["tag:co_op", "tag:horror"], "exclude": [], "anchors": [], "relation": None, "max_price": None,
        "min_price": None, "dropped": []}, "offer": None}]
    e.turn(DialogueRequest(state=first["state"], text="  一人でやるのもいい  ", lang="en"))
    assert parser.texts == [FIRST]
    call = context.calls[0]
    assert (call["pending"], call["text"], call["lang"]) == (question, "一人でやるのもいい", "en")
    assert call["state"] == ChatState(**first["state"])
    # a question on screen, or a turn, is enough for a message to be read in context
    for state in (ChatState(pending="tag:action"), ChatState(recent=[{"user": FIRST}])):
        e.turn(DialogueRequest(state=state, text="それで"))
    assert parser.texts == [FIRST] and len(context.calls) == 3


def test_the_button_that_drops_the_budget_leaves_a_note_on_the_last_turn(tmp_path):
    e = engine(FakeParser({FIRST: FakeParse(include=["tag:co_op"], max_price=20.0)}), tmp_path, FakeContext())
    first = e.turn(DialogueRequest(text=FIRST))["state"]
    assert first["max_price"] == 20 and first["recent"][-1]["read"]["dropped"] == []
    after = e.turn(DialogueRequest(state=first, clear_budget=True))["state"]
    assert after["max_price"] is None and len(after["recent"]) == 1
    assert after["recent"][0]["read"] == {**first["recent"][0]["read"], "dropped": ["max_price", "min_price"]}
    assert ChatState(**after).restricted_to({"tag:co_op"}, set()).recent[0].read.dropped == ["max_price", "min_price"]
    # without a turn there is nothing to note
    assert e.turn(DialogueRequest(state=ChatState(max_price=5), clear_budget=True))["state"]["recent"] == []


def test_a_later_message_without_a_context_reader_raises(tmp_path):
    with pytest.raises(ParserUnavailable):
        engine(FakeParser(), tmp_path).turn(DialogueRequest(state=ChatState(pending="tag:action"), text="それで"))


def test_the_buttons_of_the_same_request_come_after_the_text(tmp_path):
    def reading(state, pending, text):
        after = apply_update(state, TurnUpdate(include=["tag:horror", "tag:action"], tentative=True))
        return ContextReading(state=after.model_copy(update={"turn": state.turn}),
                              read=RecentRead(include=["tag:horror", "tag:action"]),
                              changes=changes(added={"include": ["tag:horror", "tag:action"]}))

    context = FakeContext(reading)
    state = ChatState(pending="tag:co_op", recent=[{"user": FIRST, "read": {"include": ["tag:co_op"]}}])
    response = engine(FakeParser(), tmp_path, context).turn(DialogueRequest(
        state=state, text="ホラーでアクションのやつ", remove=["tag:horror"], answer={"key": "tag:action", "answer": "no"}))
    after = ChatState(**response["state"])
    assert after.include == [] and after.exclude == ["tag:action"] and "tag:horror" in after.asked
    assert after.turn == 1 and context.calls[0]["pending"] == "tag:co_op"  # the button answered another question
    last = response["state"]["recent"][-1]
    assert last["button"] == {"key": "tag:action", "answer": "no"}
    assert last["read"]["include"] == ["tag:horror"] and last["read"]["exclude"] == ["tag:action"]


def test_an_older_screens_answer_sent_with_its_text_is_the_answer_and_the_text_does_not_answer_again(tmp_path):
    context = FakeContext()
    state = ChatState(pending="tag:horror",
                      recent=[{"user": FIRST, "read": {"include": ["tag:co_op"]}, "asked": "tag:horror"}])
    response = engine(FakeParser(), tmp_path, context).turn(DialogueRequest(
        state=state, text="怖いのは夜眠れなくなる", answer={"key": "tag:horror", "answer": "no"}))
    assert context.calls[0]["pending"] is None
    user = response["turn"]["user"]
    assert user["answer"] == {"question": {"key": "tag:horror", "kind": "tag", "label": "Horror"}, "answer": "no",
                              "typed": False}
    assert user["unanswered"] is None
    last = response["state"]["recent"][-1]
    assert last["user"] == "怖いのは夜眠れなくなる" and last["button"] == {"key": "tag:horror", "answer": "no"}
    assert last["read"]["exclude"] == ["tag:horror"] and response["state"]["exclude"] == ["tag:horror"]


def test_a_message_that_cannot_be_read_changes_nothing_and_asks_the_question_again(tmp_path):
    def reading(state, pending, text):
        return ContextReading(state=state, fallback="TimeoutError('timed out')", info={"path": "fallback"})

    state = ChatState(include=["tag:action"], asked=["tag:co_op"], pending="tag:co_op", turn=1,
                      recent=[{"user": "アクション多めで頼む", "read": {"include": ["tag:action"]}, "asked": "tag:co_op"}])
    response = engine(FakeParser(), tmp_path, FakeContext(reading)).turn(DialogueRequest(state=state, text="うーん"))
    after = ChatState(**response["state"])
    assert after.include == ["tag:action"] and after.turn == 2
    # the questioner never asks a key twice: this is the question on screen, asked again
    assert response["turn"]["question"]["key"] == "tag:co_op" and after.pending == "tag:co_op"
    user = response["turn"]["user"]
    assert user["fallback"] and user["unanswered"] is None and user["include"] == [] and user["answer"] is None
    assert after.recent[-1] == RecentTurn(user="うーん", asked="tag:co_op")
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert log[-1]["context"]["path"] == "fallback" and log[-1]["context"]["fallback"] == "TimeoutError('timed out')"


def test_the_turns_kept_for_the_next_message(tmp_path):
    def reading(state, pending, text):  # "それもいいね" answers the question on screen: yes
        if text != "それもいいね":
            return ContextReading(state=state, changes=changes())
        after = apply_update(state, TurnUpdate(include=[pending])).model_copy(update={"turn": state.turn})
        return ContextReading(state=after, read=RecentRead(include=[pending]),
                              answered=RecentAnswer(key=pending, answer="yes"), changes=changes(answer="yes"))

    e = DialogueEngine(AllGames(), CATALOG, Names(NamesReader()),
                       lambda appids: {}, FakeParser({FIRST: FakeParse(include=["tag:co_op"])}), log_root=tmp_path,
                       context=FakeContext(reading))
    e.questioner = Questions("tag:action", "price:10", "tag:horror", "studio:valve", "price:5")

    def turn(state=None, **fields):  # every game stays on offer
        return e.turn(DialogueRequest(state={**state, "shown": []} if state else None, **fields))["state"]

    first = turn(text=FIRST)
    assert first["pending"] == "tag:action"
    assert first["recent"] == [RecentTurn(user=FIRST, read={"include": ["tag:co_op"]}, asked="tag:action").model_dump()]
    third = turn(turn(first, answer={"key": "tag:action", "answer": "yes"}), answer={"key": "price:10", "answer": "no"})
    fourth = turn(third, text="それもいいね")
    assert fourth["recent"] == [first["recent"][0],
                                RecentTurn(button={"key": "tag:action", "answer": "yes"},
                                           read={"include": ["tag:action"]}, asked="price:10").model_dump(),
                                RecentTurn(button={"key": "price:10", "answer": "no"}, read={"min_price": 10},
                                           asked="tag:horror").model_dump(),
                                RecentTurn(user="それもいいね", button={"key": "tag:horror", "answer": "yes"},
                                           read={"include": ["tag:horror"]}, asked="studio:valve").model_dump()]
    assert fourth["pending"] == "studio:valve"
    # a turn of other buttons adds no turn, but the question on screen is the new one
    fifth = turn(fourth, confirm=["tag:co_op"])
    assert fifth["recent"] == fourth["recent"] and fifth["pending"] == "price:5"


def test_the_response_says_what_a_later_message_took_back_turned_round_and_answered(tmp_path):
    before = ChatState(include=["tag:horror"], exclude=["tag:action"], anchors=["4"], max_price=20,
                       pending="studio:valve", recent=[{"user": "Game 4みたいなホラーでアクション以外、20ドルまで",
                                                        "read": {"include": ["tag:horror"], "exclude": ["tag:action"],
                                                                 "anchors": ["4"], "max_price": 20},
                                                        "asked": "studio:valve"}])

    def reading(state, pending, text):
        after = ChatState(include=["tag:co_op", "tag:action"], tentative=["tag:co_op", "tag:action"], min_price=5,
                          asked=["tag:horror"], turn=state.turn, pending=state.pending, recent=state.recent)
        return ContextReading(state=after, read=RecentRead(include=["tag:co_op", "tag:action"], min_price=5),
                              changes=changes(removed=["tag:horror"], reversed=["tag:action"], dropped_anchors=["4"],
                                              cleared=["max_price"], added={"include": ["tag:co_op", "tag:action"]},
                                              min_price=5.0))

    user = engine(FakeParser(), tmp_path, FakeContext(reading)).turn(
        DialogueRequest(state=before, text="..."))["turn"]["user"]
    labels = lambda items: [item["label"] for item in items]  # noqa: E731
    assert labels(user["include"]) == ["Co-op", "Action"] and user["exclude"] == []  # Action once
    assert user["removed"] == [{"key": "tag:horror", "kind": "tag", "label": "Horror", "side": "include"}]
    assert user["reversed"] == [{"key": "tag:action", "kind": "tag", "label": "Action", "now": "include"}]
    assert user["dropped_anchors"] == [{"appid": "4", "name": "Game 4"}]
    assert user["cleared_budget"] and user["min_price"] == 5.0 and user["max_price"] is None and not user["kept_budget"]
    assert user["unanswered"] == {"key": "studio:valve", "kind": "studio", "label": "Valve"}
    assert user["answer"] is None and not user["fallback"]

    def complained(state, pending, text):
        return ContextReading(state=state, changes=changes(kept_budget=True))

    user = engine(FakeParser(), tmp_path, FakeContext(complained)).turn(
        DialogueRequest(state=before, text="..."))["turn"]["user"]
    assert user["kept_budget"] and not user["cleared_budget"]

    def answered(state, pending, text):
        return ContextReading(state=state, answered=RecentAnswer(key=pending, answer="no_preference"),
                              changes=changes(answer="either"))

    user = engine(FakeParser(), tmp_path, FakeContext(answered)).turn(
        DialogueRequest(state=before, text="どこの会社でもいい"))["turn"]["user"]
    assert user["answer"] == {"question": {"key": "studio:valve", "kind": "studio", "label": "Valve"},
                              "answer": "no_preference", "typed": True}
    assert user["unanswered"] is None and user["removed"] == [] and user["kept"] == []

    # a condition that a protest agrees with, and one said once more: neither is new
    def agreed(state, pending, text):
        return ContextReading(state=state, changes=changes(kept=["tag:horror"], added={"exclude": ["tag:action"]}))

    user = engine(FakeParser(), tmp_path, FakeContext(agreed)).turn(
        DialogueRequest(state=before, text="ホラー嫌だなんて言った？アクションは嫌だけど"))["turn"]["user"]
    assert [(item["label"], item["side"]) for item in user["kept"]] == [("Horror", "include"), ("Action", "exclude")]
    assert user["include"] == [] and user["exclude"] == []


def test_the_log_says_how_the_text_was_read(tmp_path):
    info = {"path": "review", "meaning": "m", "raw": {"q": "unanswered"}, "links": [], "prompt_chars": 1234,
            "confirm": {"c0": {"wants": "no"}}, "tone": "complains", "agreed": "ok",
            "earlier": {"15で": {"limit": "at_most"}}, "decided_by": "system", "not_meant": "system",
            "calls": [{"model": "x", "seconds": 1.0}]}

    def reading(state, pending, text):
        return ContextReading(state=state, changes=changes(), unmatched=["夜中"], info=info)

    e = engine(FakeParser({FIRST: FakeParse(include=["tag:co_op"], unmatched=["夜に"])}), tmp_path,
               FakeContext(reading))
    first = e.turn(DialogueRequest(text=FIRST))
    e.turn(DialogueRequest(state=first["state"], text="夜中にやる"))
    e.turn(DialogueRequest(state=first["state"], confirm=["tag:co_op"]))
    log = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).open()]
    assert log[0]["context"] == {"path": "first", "unmatched": ["夜に"]}
    assert log[1]["context"] == {"path": "review", "meaning": "m", "raw": {"q": "unanswered"}, "links": [],
                                 "confirm": {"c0": {"wants": "no"}}, "confirm_failed": None,
                                 "reread": None, "misread": None, "objects": None, "sides": None, "address": None,
                                 "tone": "complains", "agreed": "ok", "money": None, "limit": None, "amount": None, "about": None,
                                 "earlier": {"15で": {"limit": "at_most"}}, "decided_by": "system", "dear": None, "not_meant": "system",
                                 "offer_reply": None, "changes": changes(), "unmatched": ["夜中"], "fallback": None, "prompt_chars": 1234,
                                 "calls": [{"model": "x", "seconds": 1.0}]}
    assert log[2]["context"] is None and "correction" not in log[2]


def test_a_pushback_on_the_first_reading_takes_it_back_through_the_review(tmp_path):
    seen = []

    def complete(messages, schema):
        seen.append(messages)
        if "meaning" not in schema["properties"]:  # the second look at c0
            return {"c0": {"dislike_words": "", "dislikes": "no", "withdraw_words": "怖いのとは言ってないよ", "wants": "no"}}
        return {"meaning": "怖いものとは言っていない", "c0": "drop", "q": "unanswered", "mentions": [], "relation": None,
                "max_price": None, "min_price": None, "currency": None}

    class NoLinks:
        def link_mentions(self, text, mentions):
            return {"include": [], "exclude": [], "anchors": [], "unmatched": [], "links": [], "others": []}

    names = Names(NamesReader())
    e = DialogueEngine(FakeRetriever(), CATALOG, names, lambda appids: {},
                       FakeParser({FIRST: FakeParse(include=["tag:horror"])}), mode="tier", log_root=tmp_path,
                       context=ContextReader(NoLinks(), names, complete).read)
    first = e.turn(DialogueRequest(text=FIRST))
    second = e.turn(DialogueRequest(state=first["state"], text="え、怖いのとは言ってないよ"))
    assert f"c0: 「Horror」いま: 欲しい（[1]の発言「{FIRST}」から）" in seen[0][1]["content"]
    after = ChatState(**second["state"])
    assert after.include == [] and "tag:horror" in after.asked and after.turn == 2
    user = second["turn"]["user"]
    assert [item["label"] for item in user["removed"]] == ["Horror"]
    assert user["unanswered"]["key"] == first["state"]["pending"]
    assert after.recent[-1].user == "え、怖いのとは言ってないよ" and after.recent[-1].read == RecentRead()


def test_the_api_answers_503_when_the_parser_cannot_be_loaded(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from app.api.dialogue_recommend import engine as engine_module
    from app.api.main import post_dialogue_turn

    def unavailable():
        raise ParserUnavailable()

    monkeypatch.setattr(engine_module, "_load_parser", unavailable)
    e = engine(engine_module._parse, tmp_path, engine_module._read_in_context)
    for request in (DialogueRequest(text="協力プレイ"),
                    DialogueRequest(state=ChatState(pending="tag:co_op"), text="協力プレイ")):
        with pytest.raises(HTTPException) as raised:
            post_dialogue_turn(request, e)
        assert raised.value.status_code == 503


def test_the_least_to_pay_in_a_first_message_is_kept_and_shown(tmp_path, monkeypatch):
    from app.api.dialogue_recommend import engine as engine_module
    from app.api.dialogue_recommend.read_message import next_message

    class AnyAmountIsTheMost:
        def parse(self, text):
            return FakeParse(include=["tag:co_op"], max_price=10.0)

    said = {next_message.LIMIT_PROMPT: {"limit": "at_least"}, next_message.AMOUNT_PROMPT: {"amount": "minimum"}}
    monkeypatch.setattr(engine_module, "_load_parser", AnyAmountIsTheMost)
    monkeypatch.setattr(engine_module, "_context_complete", lambda messages, schema: said[messages[0]["content"]])
    turn = engine(engine_module._parse, tmp_path, engine_module._read_in_context).turn(DialogueRequest(text="10ドル以上の協力プレイ"))
    after = ChatState(**turn["state"])
    assert (after.min_price, after.max_price) == (10.0, None)
    user = turn["turn"]["user"]
    assert (user["min_price"], user["max_price"]) == (10.0, None)
    assert (after.recent[-1].read.min_price, after.recent[-1].read.max_price) == (10.0, None)


def test_the_api_reads_a_first_message_on_the_first_model(monkeypatch):
    from types import SimpleNamespace

    from app.api.dialogue_recommend import engine as engine_module
    from app.api.dialogue_recommend.read_message import first_message

    calls, loaded = [], []
    monkeypatch.setattr(engine_module, "complete_json", lambda messages, schema, **options: calls.append(options) or {})
    monkeypatch.setattr(first_message, "load_parser", lambda reader, complete: loaded.append(reader)
                        or SimpleNamespace(indexes={}, embed=None))
    monkeypatch.setattr(engine_module, "_parser_box", {})
    monkeypatch.setattr(engine_module, "get_graph_reader", lambda: "reader")
    parser = engine_module._load_parser()
    assert loaded == ["reader"] and parser.complete([], {}) == {}
    assert calls == [{"model": engine_module.FIRST_MODEL, "max_tokens": engine_module.FIRST_MAX_TOKENS}]


def test_the_api_reads_a_later_message_on_the_context_model_with_the_parsers_indexes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.api.dialogue_recommend import engine as engine_module

    calls = []

    def complete(messages, schema, **options):
        calls.append(options)
        return {}  # not a review: nothing changes

    monkeypatch.setattr(engine_module, "complete_json", complete)
    monkeypatch.setattr(engine_module, "_parser_box", {})
    monkeypatch.setattr(engine_module, "_load_parser", lambda: SimpleNamespace(indexes={}, embed=None))
    names = Names(NamesReader())
    monkeypatch.setattr(engine_module, "get_names", lambda: names)
    state = ChatState(pending="tag:co_op")
    reading = engine_module._read_in_context(state, "tag:co_op", "二人で協力するのを探してる", "ja")
    assert reading.fallback == "invalid review" and reading.state is state
    assert calls == [{"model": engine_module.CONTEXT_MODEL, "timeout": engine_module.CONTEXT_TIMEOUT, "max_tokens": engine_module.CONTEXT_MAX_TOKENS}] * 2  # once more when the output is no review
    assert [call["model"] for call in reading.info["calls"]] == [engine_module.CONTEXT_MODEL] * 2


# ---- a condition offered in place of words no tag was found for (offer_tag.py) ----

from app.api.dialogue_recommend.read_message.offer_tag import Suggestion  # noqa: E402
from app.api.dialogue_recommend.conversation_state import Offer  # noqa: E402


class FakeSuggest:
    """offer_tag.Suggester: always the same suggestion; records its calls."""

    def __init__(self, *offers, idle=()):
        self.suggestion = Suggestion(offers=[Offer(key=k, side=s, words=w) for k, s, w in offers], idle=list(idle),
                                     info={"raw": {}})
        self.calls = []

    def __call__(self, state, user, unread, lang):
        self.calls.append((state, user, unread, lang))
        return self.suggestion


def offering(tmp_path, suggest, include=("tag:co_op",), unmatched=("3D",), context=None):
    e = engine(FakeParser({FIRST: FakeParse(include=list(include), unmatched=list(unmatched))}), tmp_path, context)
    e.suggest = suggest
    return e


def test_an_offer_takes_the_place_of_the_question_and_changes_no_condition(tmp_path):
    suggest = FakeSuggest(("tag:horror", "include", "3D"))
    first = offering(tmp_path, suggest).turn(DialogueRequest(text=FIRST))
    turn, state = first["turn"], first["state"]
    assert turn["question"]["key"] == "tag:horror" and turn["offer"] == {"side": "include", "words": "3D"}
    assert turn["why"] is None and turn["user"]["unmatched"] == ["3D"]
    assert state["include"] == ["tag:co_op"] and state["exclude"] == []
    assert state["pending"] == "tag:horror" and "tag:horror" in state["asked"]
    assert state["offer"] == state["recent"][0]["offer"] == {"key": "tag:horror", "side": "include", "words": "3D"}
    seen, user, unread, lang = suggest.calls[0]
    assert (seen.include, user["text"], unread, lang) == (["tag:co_op"], FIRST, ["3D"], "ja")
    log = [json.loads(line) for path in tmp_path.glob("*.jsonl") for line in path.read_text("utf-8").splitlines()]
    assert log[0]["context"]["offer"] == {"raw": {}, "offered": state["offer"], "idle": []}


@pytest.mark.parametrize("side, answer, include, exclude", [
    ("include", "yes", ["tag:co_op", "tag:horror"], []), ("exclude", "yes", ["tag:co_op"], ["tag:horror"]),
    # a no declines the offer; it does not say that the user avoids (or wants) the tag
    ("include", "no", ["tag:co_op"], []), ("exclude", "no", ["tag:co_op"], []),
    ("include", "no_preference", ["tag:co_op"], []),
])
def test_the_answer_to_an_offer(tmp_path, side, answer, include, exclude):
    e = offering(tmp_path, FakeSuggest(("tag:horror", side, "3D")))
    first = e.turn(DialogueRequest(text=FIRST))
    second = e.turn(DialogueRequest(state=first["state"], answer={"key": "tag:horror", "answer": answer}))
    assert (second["state"]["include"], second["state"]["exclude"]) == (include, exclude)
    assert second["state"]["offer"] is None and second["turn"]["offer"] is None
    assert second["turn"]["user"]["answer"]["offer"] is True
    assert (second["turn"]["question"] or {}).get("key") != "tag:horror"
    assert len(e.suggest.calls) == 1  # a button has no unread words


def test_the_same_answer_to_an_ordinary_question_keeps_its_meaning(tmp_path):
    e = offering(tmp_path, FakeSuggest())
    second = e.turn(DialogueRequest(state=ChatState(pending="tag:horror", turn=1),
                                    answer={"key": "tag:horror", "answer": "no"}))
    assert second["state"]["exclude"] == ["tag:horror"]
    assert "offer" not in second["turn"]["user"]["answer"]


@pytest.mark.parametrize("offers, idle, unread", [
    ([("tag:co_op", "include", "3D")], [], []),  # already a condition: the words are read
    ([("tag:co_op", "exclude", "3D")], [], ["3D"]),  # against a condition: not offered
    ([], ["3D"], []),  # asks for nothing new
    ([], [], ["3D"]),
])
def test_what_is_not_offered(tmp_path, offers, idle, unread):
    turn = offering(tmp_path, FakeSuggest(*offers, idle=idle)).turn(DialogueRequest(text=FIRST))["turn"]
    assert turn["offer"] is None and turn["user"]["unmatched"] == unread
    assert turn["question"] is not None and turn["why"] is not None  # the questioner's own question


def test_an_offer_that_would_leave_no_game_gives_way_to_the_next(tmp_path):
    class NoHorror(FakeRetriever):
        def retrieve(self, state, k):
            return [] if "tag:horror" in state.firm else super().retrieve(state, k)

    e = offering(tmp_path, FakeSuggest(("tag:horror", "include", "3D"), ("tag:action", "exclude", "速いの")),
                 unmatched=["3D", "速いの"])
    e.retriever = NoHorror()
    turn = e.turn(DialogueRequest(text=FIRST))["turn"]
    assert turn["question"]["key"] == "tag:action" and turn["offer"] == {"side": "exclude", "words": "速いの"}
    assert turn["user"]["unmatched"] == ["3D", "速いの"]


def test_a_later_message_is_not_offered_what_it_took_back_or_was_asked_before(tmp_path):
    def reading(state, pending, text):
        after = state.model_copy(update={"include": []})
        return ContextReading(state=after, changes=changes(removed=["tag:horror"]), unmatched=["怖いの", "速いの"])

    e = offering(tmp_path, FakeSuggest(("tag:horror", "exclude", "怖いの"), ("tag:action", "include", "速いの")),
                 context=FakeContext(reading))
    state = ChatState(include=["tag:horror"], asked=["tag:action"], turn=1, recent=[{"user": FIRST}])
    turn = e.turn(DialogueRequest(state=state, text="怖いのは頼んでないよ"))["turn"]
    assert turn["offer"] is None and turn["user"]["unmatched"] == ["速いの"]


def test_a_reply_that_cannot_be_read_repeats_the_offer(tmp_path):
    context = FakeContext(lambda state, pending, text: ContextReading(state=state, fallback="timed out"))
    e = offering(tmp_path, FakeSuggest(("tag:horror", "include", "3D")), context=context)
    first = e.turn(DialogueRequest(text=FIRST))
    second = e.turn(DialogueRequest(state=first["state"], text="うーん"))
    assert second["turn"]["question"]["key"] == "tag:horror"
    assert second["turn"]["offer"] == {"side": "include", "words": "3D"} and second["state"]["offer"] == first["state"]["offer"]

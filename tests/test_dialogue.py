import json

import pytest

from app.api.chat_queries import GameAttributes
from app.api.chat_questioner import build_catalog
from app.api.chat_state import Candidate, ChatState, TurnUpdate
from app.api.dialogue import DialogueEngine, DialogueRequest, ParserUnavailable
from app.api.dialogue_view import Names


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


def engine(parse=None, tmp_path=None):
    return DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                          lambda appids: {}, parse, mode="tier", log_root=tmp_path)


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


def test_japanese_tag_names(tmp_path):
    names_file = tmp_path / "ja.json"
    names_file.write_text(json.dumps({"tag:co_op": {"en": "Co-op", "ja": "協力プレイ"}}), "utf-8")
    names = Names(NamesReader(), tag_names_ja=names_file)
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

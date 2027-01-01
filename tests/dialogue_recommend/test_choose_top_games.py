import json

import pytest

from app.api.dialogue_recommend.read_message.next_message import ContextReading
from app.api.dialogue_recommend.conversation_state import ChatState, Wish
from app.api.dialogue_recommend.engine import DialogueEngine, DialogueRequest
from app.api.dialogue_recommend.read_message.check_tag_meaning import CheckedParse, Unread
from app.api.dialogue_recommend.choose_top_games import LATER, POOL, TOP, Selector, passage, request_text
from app.api.dialogue_recommend.screen_view import Names
from tests.dialogue_recommend.test_engine import CATALOG, FakeContext, FakeRetriever, NamesReader, changes


class ReviewReader:
    def __init__(self, reviews=()):
        self.reviews = [{"appid": appid, "text": text} for appid, text in reviews]

    def query(self, cypher, appids):
        return [row for row in self.reviews if row["appid"] in appids]


class Llm:
    """Picks the games whose number is in `wanted`, by the labels it is shown."""

    def __init__(self, wanted=(), answer=None):
        self.wanted, self.answer, self.calls = wanted, answer, []

    def __call__(self, messages, schema):
        self.calls.append((messages[0]["content"], messages[1]["content"]))
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer is not None:
            return self.answer
        lines = messages[1]["content"].splitlines()
        labels = [next(line.split(":")[0] for line in lines if line.endswith(f": Game {n}")) for n in self.wanted]
        return {f"pick{i + 1}": label for i, label in enumerate(labels)}


def views(count):
    return [{"appid": str(i), "name": f"Game {i}", "price": 1.0, "info": {"top_tags": ["Horror"], "year": 2015},
             "evidence": [], "checks": []} for i in range(count)]


def engine(tmp_path, parse=None, llm=None, reading=None, log=False):
    return DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader()),
                          lambda appids: {}, parse, log_root=tmp_path if log else None, context=FakeContext(reading),
                          selector=Selector(ReviewReader(), llm) if llm else None)


CAT = [Unread(word="猫", english="cat")]


# ---- the selector ----

def test_a_passage_is_around_the_whole_word():
    assert passage("A category of its own", ["cat"]) is None
    assert "two cats" in passage("x " * 200 + "two cats sleep here", ["cat"])
    assert passage("  a\n b ", []) == "a b"


def test_the_message_has_the_wish_its_words_without_a_tag_and_the_reviews():
    llm = Llm([4, 1, 2])
    selector = Selector(ReviewReader([("4", "Best game ever, many hours of it"), ("4", "you play as a cat here")]), llm)
    wish = Wish(text="猫のゲーム", wanted=["猫"], english=["cat"])
    assert selector.select(views(6), [wish], []) == ["4", "1", "2"]
    prompt, content = llm.calls[0]
    assert content.startswith("お客さんの希望: 猫のゲーム\nタグにない希望: 猫\n\n候補:\n") and LATER not in prompt
    assert "レビュー: you play as a cat here\n  レビュー: Best game ever" in content


def test_later_turns_add_the_conditions_and_avoided_words_are_named_as_such():
    text = request_text([Wish(text="猫は嫌", avoided=["猫"]), Wish(text="安いの")], ["「Horror」を避けたい"])
    assert text.splitlines() == ["お客さんの希望: 猫は嫌 → 安いの", "タグにない、避けたいこと: 猫", "いまの条件: 「Horror」を避けたい"]
    assert request_text([], ["「Horror」が欲しい"]) == "お客さんの希望: 「Horror」が欲しい"


@pytest.mark.parametrize("answer, expected", [(OSError(), []), ([], []), ({"pick1": "g99"}, [])])
def test_a_failed_call_picks_nothing(answer, expected):
    assert Selector(ReviewReader(), Llm(answer=answer)).select(views(6), [Wish(text="x")], []) == expected


def test_repeated_picks_count_once_and_there_must_be_something_to_choose_by():
    llm = Llm(answer={"pick1": "g1", "pick2": "g1", "pick3": "g2"})
    selector = Selector(ReviewReader(), llm)
    assert len(selector.select(views(6), [Wish(text="x")], [])) == 2
    assert selector.select(views(3), [Wish(text="x")], []) == selector.select(views(6), [], []) == []
    assert len(llm.calls) == 1


# ---- in the dialogue ----

def test_the_picks_come_first_and_question_and_counts_stay(tmp_path):
    parse = lambda text: CheckedParse(include=["tag:action"], unmatched=["猫"], unread=CAT)
    request = DialogueRequest(text="猫のアクション")
    plain = engine(tmp_path, parse).turn(request)
    found = [c["appid"] for c in plain["turn"]["candidates"]]
    picks = ["28", "26", "0", "24", "22"]  # among the 15 Action games
    chosen = engine(tmp_path, parse, Llm(picks), log=True).turn(request)
    cards = [c["appid"] for c in chosen["turn"]["candidates"]]
    assert len(picks) == TOP and cards == picks + found[1:6]
    assert chosen["turn"]["selected"] == picks and plain["turn"]["selected"] == []
    assert chosen["turn"]["question"] == plain["turn"]["question"]
    assert set(chosen["state"]["shown"]) == set(cards) and chosen["state"]["asked"] == plain["state"]["asked"]
    # the word without a tag took part in the choice, and only there
    assert chosen["turn"]["user"]["unmatched"] == chosen["turn"]["weighed"] == ["猫"] and plain["turn"]["weighed"] == []
    log = json.loads(next(tmp_path.glob("*.jsonl")).read_text("utf-8"))
    assert log["selected"] == picks and log["found"][0] == "0" and len(log["found"]) <= POOL


def test_the_reply_counts_the_same_games_whatever_was_picked(tmp_path):
    from app.api.dialogue_recommend.explain_games import Explainer

    def facts(llm):
        seen = []
        e = engine(tmp_path, lambda text: CheckedParse(include=["tag:action"]), llm)
        e.explainer = Explainer(lambda messages, schema: seen.append(messages[-1]["content"]) or {}, top=1)
        e.turn(DialogueRequest(text="アクション"))
        return seen[0]

    assert facts(Llm(["28", "26", "0", "24", "22"])) == facts(None)


def test_a_failed_selection_shows_the_retrievers_list(tmp_path):
    parse = lambda text: CheckedParse(include=["tag:action"], unmatched=["猫"], unread=CAT)
    plain = engine(tmp_path, parse).turn(DialogueRequest(text="猫のアクション"))
    failed = engine(tmp_path, parse, Llm(answer=OSError())).turn(DialogueRequest(text="猫のアクション"))
    assert failed["turn"] == plain["turn"]


def test_wishes_are_carried_to_later_turns(tmp_path):
    first = engine(tmp_path, lambda text: CheckedParse(unmatched=["猫"], unread=CAT), Llm([1, 2, 3])).turn(
        DialogueRequest(text="猫のゲーム"))
    wish = {"text": "猫のゲーム", "wanted": ["猫"], "avoided": [], "english": ["cat"]}
    assert first["state"]["wishes"] == [wish]
    llm = Llm(answer={})
    button = engine(tmp_path, llm=llm).turn(DialogueRequest(
        state=first["state"], answer={"key": first["turn"]["question"]["key"], "answer": "yes"}))
    assert button["state"]["wishes"] == [wish]
    assert "お客さんの希望: 猫のゲーム" in llm.calls[0][1] and "いまの条件: " in llm.calls[0][1] and LATER in llm.calls[0][0]


@pytest.mark.parametrize("change, unmatched, kept", [
    ({"added": {"include": ["tag:horror"]}}, [], True), ({"max_price": 10}, [], True), ({}, ["速いの"], True),
    ({"removed": ["tag:action"]}, [], True),  # "やっぱりアクションじゃなくていい" stands after the wish it takes back
    ({}, [], False),  # only an answer, or nothing new
])
def test_a_later_message_is_a_wish_when_it_asks_for_something(tmp_path, change, unmatched, kept):
    reading = lambda state, pending, text: ContextReading(state=state, changes=changes(**change), unmatched=unmatched)
    state = {"include": ["tag:action"], "turn": 1, "recent": [{"user": "アクション"}], "wishes": [{"text": "アクション"}]}
    after = engine(tmp_path, llm=Llm(answer={}), reading=reading).turn(DialogueRequest(state=state, text="次の話"))
    assert [wish["text"] for wish in after["state"]["wishes"]] == ["アクション"] + ["次の話"] * kept


def test_an_avoided_word_is_not_a_wish(tmp_path):
    parse = lambda text: CheckedParse(unmatched=["猫"], unread=[Unread(word="猫", english="cat", avoided=True)])
    wishes = engine(tmp_path, parse, Llm(answer={})).turn(DialogueRequest(text="猫は嫌"))["state"]["wishes"]
    assert wishes == [{"text": "猫は嫌", "wanted": [], "avoided": ["猫"], "english": []}]


def test_without_conditions_or_wishes_the_llm_is_not_asked(tmp_path):
    llm = Llm(answer={})
    engine(tmp_path, llm=llm).turn(DialogueRequest(state=ChatState()))
    assert llm.calls == []

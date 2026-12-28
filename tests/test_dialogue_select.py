import json

import pytest

from app.api.chat_state import ChatState, TurnUpdate
from app.api.dialogue import DialogueEngine, DialogueRequest
from app.api.dialogue_reading import CheckedParse, Reading
from app.api.dialogue_select import LATER, POOL, Selector, Wish, passage, request_text
from app.api.dialogue_view import Names
from app.api.dialogue_words import DialogueWriter
from tests.test_dialogue import CATALOG, FakeRetriever, NamesReader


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


def engine(tmp_path, parse=None, llm=None, reader=None, log=False, explain=False):
    write = lambda messages, schema: {"intro": "承りました。", "ask": "いかがですか？"}
    return DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                          lambda appids: {}, parse, log_root=tmp_path if log else None, reader=reader,
                          explainer=DialogueWriter(write) if explain else None,
                          selector=Selector(ReviewReader(), llm) if llm else None)


class FakeReader:
    def __init__(self, kind, rest=""):
        self.reading = Reading(kind=kind, rest=rest)

    def read(self, *seen):
        return self.reading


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
    parse = lambda text: CheckedParse(include=["tag:action"], unmatched=["猫"], english={"猫": "cat"})
    request = DialogueRequest(text="猫のアクション")
    plain = engine(tmp_path, parse, explain=True).turn(request)
    found = [c["appid"] for c in plain["turn"]["candidates"]]
    llm = Llm([28, 26, 0])  # the 15th, 14th and first of the 15 Action games
    chosen = engine(tmp_path, parse, llm, log=True, explain=True).turn(request)
    cards = [c["appid"] for c in chosen["turn"]["candidates"]]
    assert found[0] == "0" and cards == ["28", "26", "0"] + found[1:8]
    assert chosen["turn"]["selected"] == ["28", "26", "0"]
    assert chosen["turn"]["question"] == plain["turn"]["question"]
    assert set(chosen["state"]["shown"]) == set(cards) and chosen["state"]["asked"] == plain["state"]["asked"]
    assert "条件にできませんでした" in plain["turn"]["reply"]["intro"]
    assert "「猫」というタグはないので絞り込みには使えませんが、上の3件を選ぶときに考えに入れました。" in chosen["turn"]["reply"]["intro"]
    count = lambda response: response["turn"]["reply"]["intro"].split("。")[-2]
    assert count(chosen) == count(plain)
    log = json.loads(next(tmp_path.glob("*.jsonl")).read_text("utf-8"))
    assert log["selected"] == ["28", "26", "0"] and log["found"][0] == "0" and len(log["found"]) <= POOL


def test_a_failed_selection_shows_the_retrievers_list(tmp_path):
    parse = lambda text: CheckedParse(include=["tag:action"], unmatched=["猫"])
    plain = engine(tmp_path, parse, explain=True).turn(DialogueRequest(text="猫のアクション"))
    failed = engine(tmp_path, parse, Llm(answer=OSError()), explain=True).turn(DialogueRequest(text="猫のアクション"))
    assert failed["turn"]["candidates"] == plain["turn"]["candidates"]
    assert failed["turn"]["reply"] == plain["turn"]["reply"] and failed["turn"]["selected"] == []


def test_wishes_are_carried_to_later_turns_and_a_misread_one_is_dropped(tmp_path):
    parse = lambda text: CheckedParse(unmatched=["猫"], english={"猫": "cat"}) if "猫" in text else CheckedParse()
    llm = Llm([1, 2, 3])
    first = engine(tmp_path, parse, llm).turn(DialogueRequest(text="猫のゲーム"))
    assert first["wishes"] == [{"text": "猫のゲーム", "wanted": ["猫"], "avoided": [], "english": ["cat"]}]
    key = first["turn"]["question"]["key"]
    llm = Llm(answer={})
    button = engine(tmp_path, parse, llm).turn(DialogueRequest(
        state=first["state"], wishes=first["wishes"], answer={"key": key, "answer": "yes"}))
    assert button["wishes"] == first["wishes"]
    assert "お客さんの希望: 猫のゲーム" in llm.calls[0][1] and "いまの条件: " in llm.calls[0][1] and LATER in llm.calls[0][0]
    wrong = engine(tmp_path, parse, Llm(answer={}), FakeReader("correction")).turn(DialogueRequest(
        text="違う", state=first["state"], wishes=first["wishes"], last={"said": "猫のゲーム", "question": key}))
    assert wrong["wishes"] == []


def test_an_avoided_word_is_not_a_wish(tmp_path):
    parse = lambda text: CheckedParse(unmatched=["猫"], avoided=["猫"], english={"猫": "cat"})
    wishes = engine(tmp_path, parse, Llm(answer={})).turn(DialogueRequest(text="猫は嫌"))["wishes"]
    assert wishes == [{"text": "猫は嫌", "wanted": [], "avoided": ["猫"], "english": []}]


def test_without_conditions_or_wishes_the_llm_is_not_asked(tmp_path):
    llm = Llm(answer={})
    engine(tmp_path, llm=llm).turn(DialogueRequest(state=ChatState()))
    assert llm.calls == []


def test_a_wish_the_parser_read_nothing_in_still_counts(tmp_path):
    response = engine(tmp_path, lambda text: CheckedParse(), Llm([2, 4, 6]), FakeReader("new"), explain=True).turn(
        DialogueRequest(text="安いのがいい", state={"include": ["tag:action"], "turn": 1}, last={"said": "アクション"},
                        wishes=[{"text": "アクション"}]))
    assert [wish["text"] for wish in response["wishes"]] == ["アクション", "安いのがいい"]
    assert response["turn"]["reply"]["intro"].startswith("はっきりした条件は読み取れませんでしたが、上の3件を")

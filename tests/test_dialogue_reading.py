import numpy as np
import pytest

from app.api.chat_nlu import Entry, NameIndex, Parser
from app.api.chat_state import ChatState, TurnUpdate
from app.api.dialogue import DialogueEngine, DialogueRequest
from app.api.chat_queries import GameAttributes
from app.api.chat_questioner import build_catalog
from app.api.dialogue_cover import MAX_COVERED, Coverer
from app.api.dialogue_reading import CheckedParse, CheckedParser, Instead, Reading, ReplyReader
from app.api.dialogue_view import Names
from app.api.dialogue_words import DialogueWriter
from tests.test_dialogue import CATALOG, FakeRetriever, NamesReader


# ---- the check of each linked tag ----

TAGS = [Entry("tag:2d", "2D"), Entry("tag:3d_vision", "3D Vision"), Entry("tag:relaxing", "Relaxing")]


def checked_parser(mentions, pick, relation):
    calls = []

    def complete(messages, schema):
        calls.append(messages)
        if "mentions" in schema["properties"]:
            return {"mentions": mentions, "relation": None, "max_price": None, "currency": None}
        if "m0" in schema["properties"]:
            return {"m0": [pick]}
        return {"p0": relation}

    empty = NameIndex([], np.zeros((0, 3), dtype=np.float32))
    indexes = {"tag": NameIndex(TAGS, np.eye(3, dtype=np.float32)), "game": empty, "studio": empty}
    embed = lambda texts: np.tile(np.array([[0.62, 0.2, 0.75]], dtype=np.float32), (len(texts), 1))
    return CheckedParser(Parser(indexes, complete, embed), complete), calls


def mention(text, english, polarity="exclude"):
    return [{"text": text, "kind": "tag", "polarity": polarity, "english": english}]


def test_an_opposite_tag_is_dropped_and_offered_instead():
    parser, _ = checked_parser(mention("3D", "3D"), 1, "opposite")
    parsed = parser.parse("3Dゲームが苦手です")
    assert parsed.exclude == [] and parsed.include == []
    assert parsed.unmatched == ["3D"]
    assert parsed.instead == [Instead(word="3D", key="tag:2d")]
    assert parsed.avoided == ["3D"] and parsed.english == {"3D": "3D"}
    assert parser.parse("3Dゲームが苦手です").instead == [Instead(word="3D", key="tag:2d")]  # not piled up


def test_an_opposite_of_a_wanted_word_is_only_dropped():
    parser, _ = checked_parser(mention("3D", "3D", "include"), 1, "opposite")
    parsed = parser.parse("3Dのゲームがやりたい")
    assert parsed.include == [] and parsed.instead == [] and parsed.unmatched == ["3D"]


@pytest.mark.parametrize("relation, kept", [("same", True), ("close", True), ("different", False), ("?", True)])
def test_only_same_or_close_links_stay(relation, kept):
    parser, _ = checked_parser(mention("まったり", "Laid-back", "include"), 0, relation)
    assert parser.parse("まったりしたい").include == (["tag:relaxing"] if kept else [])


def test_a_letter_for_letter_name_needs_no_check():
    parser, calls = checked_parser(mention("2D", "2D"), 1, "opposite")
    assert parser.parse("2Dは苦手").exclude == ["tag:2d"]
    assert len(calls) == 2  # extract and link only


# ---- reading a typed reply ----

def test_reader_keeps_only_the_users_words_and_needs_a_question_for_answers():
    reader = ReplyReader(lambda messages, schema: {"kind": "no", "rest": "20 ドル以下"})
    assert reader.read("いいえ、20ドル以下で", "", "", "予算は？").rest == "20 ドル以下"
    assert reader.read("いいえ", "", "", "予算は？").rest == ""
    assert reader.read("いいえ", "", "", None).kind == "new"


@pytest.mark.parametrize("answer", [{}, {"kind": "maybe", "rest": ""}, None])
def test_an_unreadable_answer_is_a_new_wish(answer):
    assert ReplyReader(lambda messages, schema: answer).read("はい", "", "", "？") == Reading()


# ---- the engine ----

class FakeReader:
    def __init__(self, kind, rest=""):
        self.reading, self.seen = Reading(kind=kind, rest=rest), None

    def read(self, *seen):
        self.seen = seen
        return self.reading


def engine(tmp_path, parse=None, reader=None, llm=None, coverer=None):
    return DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                          lambda appids: {}, parse, log_root=None, reader=reader, coverer=coverer,
                          explainer=DialogueWriter(llm) if llm else None)


def llm(intro="承りました。", ask="いかがですか？"):
    return lambda messages, schema: {"intro": intro, "ask": ask}


def test_the_reported_dialogue(tmp_path):
    """"3D is hard for me" was read as avoiding 2D, and "I'm bad at it, I don't play it" as "more than $10".
    Here action stands in for 2D, and co_op for a tag the user really named."""
    parsed = CheckedParse(unmatched=["3D"], instead=[Instead(word="3D", key="tag:action")])
    e = engine(tmp_path, lambda text: parsed, llm=llm("3Dが苦手とのこと、承りました。"))
    first = e.turn(DialogueRequest(text="3Dゲームが苦手です"))
    assert first["turn"]["state"]["exclude"] == []
    assert first["turn"]["question"]["key"] == "tag:action" and first["turn"]["why"] is None
    assert first["turn"]["reply"] == {
        "intro": "「3D」は、条件にできませんでした。まだ条件がないので、よく遊ばれているゲームから出しています。",
        "ask": "「3D」の代わりに、「Action」のゲームを探しますか？"}

    # "no" to the alternative, typed or by the button, does not avoid it as well
    last = {"said": "3Dゲームが苦手です", "question": "tag:action", "instead": "3D", "state": None}
    reader = FakeReader("no")
    typed = engine(tmp_path, lambda text: parsed, reader).turn(
        DialogueRequest(text="？苦手ですよ、遊ばないよ", state=first["state"], last=last))
    pressed = e.turn(DialogueRequest(answer={"key": "tag:action", "answer": "no"}, state=first["state"], last=last))
    assert reader.seen[2:] == ("「3D」は条件にできなかった", "「3D」の代わりに、「Action」のゲームを探しますか？")
    assert typed["state"]["exclude"] == pressed["state"]["exclude"] == []

    # said again rather than answered: the same offer, not another question
    again = engine(tmp_path, lambda text: CheckedParse(), FakeReader("correction"), llm()).turn(
        DialogueRequest(text="？苦手ですよ、遊ばないよ", state=first["state"], last=last))["turn"]
    assert again["question"]["key"] == "tag:action" and again["instead"] == "3D"
    assert again["reply"]["intro"].startswith("「3D」は避けたいのですね。")

    # the old misreading, then the user's protest while the system asks about the price
    misread = {"exclude": ["tag:action"], "turn": 1, "shown": ["1"], "asked": ["price:10"]}
    reader = FakeReader("correction")
    e = engine(tmp_path, lambda text: CheckedParse(unmatched=["苦手"]), reader, llm())
    second = e.turn(DialogueRequest(text="？苦手ですよ、遊ばないよ", state=misread,
                                    last={"said": "3Dゲームが苦手です", "question": "price:10", "state": None}))
    assert reader.seen[1:] == ("3Dゲームが苦手です", "「Action」を避けたい", "予算は $10 以下がよいですか？")
    state = ChatState(**second["state"])
    assert state.exclude == [] and state.min_price is None and state.max_price is None
    assert state.turn == 2 and "1" in state.shown and "price:10" in state.asked
    assert second["turn"]["user"]["undone"] == ["「Action」を避けたい"]
    assert second["turn"]["reply"]["intro"].startswith("失礼しました。直前の読み取り（「Action」を避けたい）を取り消しました。")


def test_a_correction_that_names_the_condition_only_turns_it_around(tmp_path):
    state = {"include": ["tag:horror", "tag:co_op"], "turn": 2}
    e = engine(tmp_path, lambda text: TurnUpdate(exclude=["tag:horror"]), FakeReader("correction"))
    after = e.turn(DialogueRequest(text="ホラーは嫌いって言ったよ", state=state,
                                   last={"said": "はい", "question": None, "state": {"include": ["tag:horror"]}}))
    assert after["turn"]["user"]["undone"] is None
    assert after["state"]["exclude"] == ["tag:horror"] and after["state"]["include"] == ["tag:co_op"]


@pytest.mark.parametrize("kind, include, exclude", [("yes", ["tag:horror"], []), ("no", [], ["tag:horror"]),
                                                    ("any", [], [])])
def test_a_typed_answer_is_firm_and_its_rest_goes_to_the_parser(tmp_path, kind, include, exclude):
    seen = []
    parse = lambda text: seen.append(text) or TurnUpdate(max_price=20)
    e = engine(tmp_path, parse, FakeReader(kind, "20ドル以下で"))
    response = e.turn(DialogueRequest(text="うーん、20ドル以下で", state={"turn": 1},
                                      last={"said": "", "question": "tag:horror", "state": None}))
    assert seen == ["20ドル以下で"]
    state = response["state"]
    assert (state["include"], state["exclude"], state["tentative"]) == (include, exclude, [])
    assert state["max_price"] == 20 and "tag:horror" in state["asked"] + include + exclude


@pytest.mark.parametrize("answer", ["no", "no_preference"])
def test_no_to_a_price_leaves_the_budget_open_and_is_not_asked_again(tmp_path, answer):
    response = engine(tmp_path).turn(DialogueRequest(state=ChatState(turn=1), answer={"key": "price:10", "answer": answer}))
    state = response["state"]
    assert state["min_price"] is None and state["max_price"] is None
    assert {"price:0", "price:5", "price:10", "price:20"} <= set(state["asked"])
    assert response["turn"]["question"]["kind"] != "price"


@pytest.mark.parametrize("key, answer, said", [
    ("price:10", "yes", "予算を $10 までにしました。"), ("price:10", "no", "予算は条件にせずに探します。"),
    ("tag:horror", "no", "「Horror」は避けて探します。"), ("tag:horror", "no_preference", "「Horror」にはこだわらずに探します。")])
def test_an_answer_is_acknowledged_by_the_program(tmp_path, key, answer, said):
    e = engine(tmp_path, llm=llm("予算は$10以内ですね。"))
    reply = e.turn(DialogueRequest(state=ChatState(turn=1), answer={"key": key, "answer": answer}))["turn"]["reply"]
    assert reply["intro"].startswith(said) and "以内" not in reply["intro"]


def test_an_acknowledgement_that_states_results_is_dropped(tmp_path):
    parse = lambda text: TurnUpdate(include=["tag:horror"])
    for wrong in ("すべてに合うゲームは見つかりませんでした。", "ホラーですね。1000 件あります。"):
        reply = engine(tmp_path, parse, llm=llm(wrong)).turn(DialogueRequest(text="ホラー"))["turn"]["reply"]
        assert reply["intro"] == "条件にすべて合うゲームは6件です。"


def test_an_acknowledgement_that_settles_the_next_question_is_dropped(tmp_path):
    parse = lambda text: TurnUpdate(include=["tag:horror"])
    reply = engine(tmp_path, parse, llm=llm("ホラーで、Actionのゲームを探します。")).turn(DialogueRequest(text="ホラー"))
    assert reply["turn"]["question"]["label"] == "Action"
    assert reply["turn"]["reply"]["intro"] == "条件にすべて合うゲームは6件です。"


def test_the_writer_is_not_given_counts(tmp_path):
    seen = []
    write = lambda messages, schema: seen.append(messages[1]["content"]) or {"intro": "ホラーですね。", "ask": "協力は？"}
    parse = lambda text: CheckedParse(include=["tag:horror"], unmatched=["猫"])
    reply = engine(tmp_path, parse, llm=write).turn(DialogueRequest(text="猫のホラー"))["turn"]["reply"]
    facts = next(text for text in seen if text.startswith("会話の事実:"))
    assert "猫" not in facts and "候補のゲーム" not in facts and "合うゲーム" not in facts and "読み取れなかった" not in facts and "次に聞くこと" in facts
    assert reply["intro"] == "ホラーですね。「猫」は、条件にできませんでした。条件にすべて合うゲームは6件です。"


# ---- avoiding a word without a tag by the tags close to it ----

def cover_catalog():
    """200 games with enough tags: the first 100 are 2D, the others FPS, VR (or both) or neither; Indie is on all."""
    filler = {f"tag:f{i}" for i in range(7)}
    games = {}
    for i in range(200):
        own = {"tag:2d"} if i < 100 else {"tag:fps"} if i < 135 else {"tag:vr"} if i < 170 else {"tag:other"}
        games[str(i)] = GameAttributes(tag_keys=frozenset(filler | own | {"tag:indie"}), studio_keys=frozenset(),
                                       price=1.0, players=0)
    # games with few tags, which must not count as evidence against 2D
    for i in range(200, 600):
        games[str(i)] = GameAttributes(tag_keys=frozenset({"tag:indie"}), studio_keys=frozenset(), price=1.0, players=0)
    return build_catalog(games, {})


def coverer(answers, seen=None):
    def complete(messages, schema):
        if seen is not None:
            seen.append(messages[1]["content"])
        return answers

    return Coverer(cover_catalog(), lambda key: key.removeprefix("tag:"), complete)


def test_the_candidates_are_tags_that_never_go_with_the_opposite():
    assert coverer({}).rivals("tag:2d") == ["tag:fps", "tag:vr", "tag:other"]  # not Indie, nor the rest on every game


def test_the_llm_sorts_the_candidates_once_per_word():
    seen = []
    c = coverer({"t0": "A", "t1": "both", "t2": "B"}, seen)
    first = c.cover("3D", "tag:2d")
    assert first == [c.rivals("tag:2d")[0]] and len(first) <= MAX_COVERED
    assert c.cover("3D", "tag:2d") == first and len(seen) == 1
    assert c.cover("3D", "tag:unknown") == [] and len(seen) == 1  # no candidates, no call


def test_nothing_is_covered_when_too_much_would_go_or_the_llm_fails():
    c = coverer({"t0": "A", "t1": "A", "t2": "A"})
    assert len(c.cover("3D", "tag:2d")) == 3  # 100 of 600 games
    c.total = 400
    assert c.cover("3Dゲーム", "tag:2d") == []
    assert coverer(None).cover("3D", "tag:2d") == []


class FakeCoverer:
    def cover(self, word, opposite):
        return {"3D": ["tag:co_op", "tag:horror"]}.get(word, [])


AVOIDS_3D = CheckedParse(unmatched=["3D"], instead=[Instead(word="3D", key="tag:action")])


def last_of(response, said, before=None):
    turn = response["turn"]
    return {"said": said, "question": turn["question"]["key"], "instead": turn["instead"], "state": before,
            "covered": [tag["key"] for item in turn["covered"] for tag in item["tags"]]}


def test_an_avoided_word_without_a_tag_is_avoided_by_the_tags_close_to_it(tmp_path):
    first = engine(tmp_path, lambda text: AVOIDS_3D, llm=llm(), coverer=FakeCoverer()).turn(
        DialogueRequest(text="3Dゲームが苦手です"))
    assert first["state"]["exclude"] == ["tag:co_op", "tag:horror"] and first["turn"]["user"]["unmatched"] == []
    assert first["turn"]["question"]["key"] == "tag:action"
    reply = first["turn"]["reply"]
    assert reply["intro"].startswith("「3D」というタグはないので、近いタグ（Co-op、Horror）が付いたゲームを避けて探します。")
    assert "条件にできません" not in reply["intro"] and reply["ask"] == "「Action」のゲームに絞りますか？"

    # said again: nothing is undone, the offer stays
    for parsed in (CheckedParse(), AVOIDS_3D):
        reader = FakeReader("correction")
        again = engine(tmp_path, lambda text: parsed, reader, llm(), FakeCoverer()).turn(DialogueRequest(
            text="？苦手ですよ、遊ばないよ", state=first["state"], last=last_of(first, "3Dゲームが苦手です")))
        assert reader.seen[2] == "「3D」を避けたい"
        assert again["state"]["exclude"] == ["tag:co_op", "tag:horror"] and again["turn"]["user"]["undone"] is None
        assert again["turn"]["user"]["repeated"] is True
        assert again["turn"]["question"]["key"] == "tag:action"
        assert again["turn"]["reply"]["intro"].startswith("「3D」は避けたいのですね。")
        assert last_of(again, "")["covered"] == ["tag:co_op", "tag:horror"]

    # "that is wrong" takes all of them back, as one thing
    wrong = engine(tmp_path, lambda text: CheckedParse(), FakeReader("correction"), llm(), FakeCoverer()).turn(
        DialogueRequest(text="違います", state=first["state"], last=last_of(first, "3Dゲームが苦手です")))
    assert wrong["state"]["exclude"] == [] and wrong["turn"]["user"]["undone"] == ["「3D」を避けたい"]

    # declining the opposite keeps them; taking one off keeps the others
    e = engine(tmp_path, coverer=FakeCoverer())
    no = e.turn(DialogueRequest(answer={"key": "tag:action", "answer": "no"}, state=first["state"],
                                last=last_of(first, "3Dゲームが苦手です")))
    assert no["state"]["exclude"] == ["tag:co_op", "tag:horror"]
    assert e.turn(DialogueRequest(remove=["tag:horror"], state=first["state"]))["state"]["exclude"] == ["tag:co_op"]


def test_covering_tags_spare_what_the_user_wants_and_the_users_own_exclusions(tmp_path):
    e = engine(tmp_path, lambda text: AVOIDS_3D, coverer=FakeCoverer())
    wants = e.turn(DialogueRequest(text="3Dは苦手", state={"include": ["tag:co_op"], "turn": 1}))
    assert wants["state"]["include"] == ["tag:co_op"] and wants["state"]["exclude"] == ["tag:horror"]
    own = [f"tag:own{i}" for i in range(11)]
    full = e.turn(DialogueRequest(text="3Dは苦手", state={"exclude": own, "turn": 1}))
    assert full["state"]["exclude"] == own + ["tag:co_op"]
    assert [tag["key"] for tag in full["turn"]["covered"][0]["tags"]] == ["tag:co_op"]

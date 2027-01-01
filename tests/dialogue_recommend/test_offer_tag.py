"""offer_tag.py: what is offered in place of words the graph has no tag for. No LLM: the tests give its output."""

import pytest

from app.api.dialogue_recommend.read_message.first_message import Entry, Parser
from app.api.dialogue_recommend.read_message.offer_tag import MAX_WORDS, Suggester, read, schema
from app.api.dialogue_recommend.conversation_state import ChatState
from tests.dialogue_recommend.test_next_message import NAMES
from tests.dialogue_recommend.test_first_message import INDEXES, embed, index

TAGS = [Entry("tag:3d_vision", "3D Vision"), Entry("tag:2d", "2D"), Entry("tag:horror", "Horror")]


def answer(tag, relation, wish):
    return {"thing": "", "tag": tag, "relation": relation, "meaning": "", "wish": wish}


@pytest.mark.parametrize("wish, relation, side", [
    ("avoid", "opposite", "include"),  # "3Dは苦手": only the 2D games
    ("want", "opposite", "exclude"),  # "3Dがいい": without the 2D games
    ("want", "same", "include"), ("avoid", "same", "exclude"),
])
def test_the_side_follows_from_the_wish_and_the_tags_relation_to_the_word(wish, relation, side):
    found = read({"w0": answer(1, relation, wish)}, ["3D"], [TAGS])
    assert [offer.model_dump() for offer in found.offers] == [{"key": "tag:2d", "side": side, "words": "3D"}]
    assert found.idle == []


@pytest.mark.parametrize("given", [
    answer(1, "loose", "avoid"), answer(-1, "opposite", "avoid"), answer(3, "same", "want"), answer(True, "same", "want"),
    answer(None, "same", "want"), {}, None, "2D"])
def test_no_offer_without_a_valid_pick(given):
    found = read({"w0": given}, ["3D"], [TAGS])
    assert (found.offers, found.idle) == ([], [])
    assert read([], ["3D"], [TAGS]).offers == [] and read({}, ["3D"], [TAGS]).offers == []


def test_words_that_ask_for_nothing_new_are_told_apart():
    raw = {"w0": answer(-1, "loose", "base"), "w1": answer(2, "same", "none"), "w2": answer(1, "opposite", "avoid")}
    found = read(raw, ["ああいう感じ", "ホラー", "3D"], [TAGS] * 3)
    assert found.idle == ["ああいう感じ", "ホラー"] and [offer.words for offer in found.offers] == ["3D"]


def test_a_base_game_that_the_graph_does_not_have_stays_unread():
    raw = {"w0": answer(-1, "loose", "base")}
    assert read(raw, ["ポケモン"], [TAGS], based=False).idle == []
    assert read(raw, ["ああいう感じ"], [TAGS], based=True).idle == ["ああいう感じ"]


def test_two_words_offer_a_tag_once():
    raw = {"w0": answer(1, "opposite", "avoid"), "w1": answer(1, "same", "want")}
    assert [offer.words for offer in read(raw, ["3D", "平面"], [TAGS] * 2).offers] == ["3D"]


def suggester(complete, japanese=None):
    class Names:
        def attribute(self, key, lang="en"):
            return {"key": key, "kind": "tag", "label": {"tag:puzzle": "パズル", "tag:horror": "ホラー"}.get(key, key)}

        game = staticmethod(NAMES.game)

    return Suggester(Parser(INDEXES, None, embed), Names(), complete, japanese)


def test_the_candidates_come_from_both_languages_without_repeats():
    japanese = index([Entry("tag:horror", "ホラー"), Entry("tag:gone", "猫")])  # a tag the graph no longer has
    found = suggester(None, japanese).candidates(["ホラー"])
    assert sorted(entry.id for entry in found[0]) == ["tag:horror", "tag:puzzle", "tag:sci_fi"]
    assert found[0][0].id == "tag:horror" and found[0][0].name == "Horror"


def test_the_llm_sees_the_message_the_conditions_and_numbered_tags():
    seen = {}

    def complete(messages, fmt):
        seen.update(text=messages[1]["content"], schema=fmt)
        return {"w0": answer(0, "same", "want")}

    user = {"text": "怖いパズル", "removed": [{"key": "tag:horror"}],
            "answer": {"question": {"key": "tag:horror"}, "answer": "no"}}
    state = ChatState(include=["tag:puzzle"], anchors=["400"])
    found = suggester(complete)(state, user, ["怖い", "怖い", " "], "ja")
    lines = seen["text"].splitlines()
    assert lines[:5] == ["発言: 「怖いパズル」", "いま欲しい条件: パズル", "この発言で外した条件: ホラー", "基準のゲーム: Portal",
                         "この発言で答えた質問: 「ホラー」→ いらない"]
    assert "言葉 w0: 「怖い」の候補" in lines and "言葉 w1" not in seen["text"]
    assert any(line.endswith(": Puzzle（パズル）") for line in lines)
    assert seen["schema"]["required"] == ["w0"]
    assert seen["schema"]["properties"]["w0"]["properties"]["tag"]["enum"] == [-1, 0, 1, 2]
    assert len(found.offers) == 1 and found.offers[0].words == "怖い"


def test_the_budget_is_a_candidate_so_that_cheap_is_not_called_unread():
    seen = {}

    def complete(messages, fmt):
        seen.update(text=messages[1]["content"], enum=fmt["properties"]["w0"]["properties"]["tag"]["enum"])
        return {"w0": answer(3, "same", "want")}

    user = {"text": "安いのがいい、1000円以下"}
    found = suggester(complete)(ChatState(max_price=6.67), user, ["安い"], "ja")
    assert "  3: Price（値段。いまの条件: $6.67 以下）" in seen["text"].splitlines() and seen["enum"] == [-1, 0, 1, 2, 3]
    assert found.idle == ["安い"] and found.offers == []
    # without a budget there is no such number
    suggester(complete)(ChatState(), user, ["安い"], "ja")
    assert "Price" not in seen["text"] and seen["enum"] == [-1, 0, 1, 2]


def test_no_words_no_call_and_a_failed_call_offers_nothing():
    def broken(messages, fmt):
        raise OSError("no Ollama")

    state, user = ChatState(), {"text": "x"}
    assert suggester(broken)(state, user, [], "ja").info == {}
    failed = suggester(broken)(state, user, ["猫"], "ja")
    assert failed.offers == [] and failed.idle == [] and "no Ollama" in failed.info["failed"]


def test_a_message_has_at_most_a_few_words_looked_at():
    seen = {}

    def complete(messages, fmt):
        seen["required"] = fmt["required"]
        return {}

    suggester(complete)(ChatState(), {"text": "x"}, [f"語{i}" for i in range(6)], "ja")
    assert len(seen["required"]) == MAX_WORDS
    assert schema([TAGS])["required"] == ["w0"]

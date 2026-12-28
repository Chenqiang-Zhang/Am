import numpy as np
import pytest

from app.api.chat_context import ContextReading
from app.api.chat_nlu import Entry, Mention, NameIndex, Parser
from app.api.chat_offer import Suggestion
from app.api.chat_queries import GameAttributes
from app.api.chat_questioner import build_catalog
from app.api.chat_state import ChatState, Cover, RecentRead, TurnUpdate, apply_update
from app.api.dialogue import DialogueEngine, DialogueRequest
from app.api.dialogue_cover import MAX_COVERED, CoveredNames, Coverer, as_said, as_searched
from app.api.dialogue_reading import CheckedParse, CheckedParser, Instead, Unread
from app.api.dialogue_view import Names
from tests.test_dialogue import CATALOG, FakeContext, FakeRetriever, NamesReader, changes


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
    assert parsed.unread == [Unread(word="3D", english="3D", avoided=True)]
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


def test_a_later_messages_new_mentions_carry_the_same_findings():
    parser, _ = checked_parser([], 1, "opposite")
    linked = parser.link_mentions("3Dは苦手", [Mention(text="3D", kind="tag", polarity="exclude", english="3D")])
    assert linked["unmatched"] == ["3D"] and linked["exclude"] == []
    assert linked["instead"] == [Instead(word="3D", key="tag:2d")]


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


# ---- a cover in the conversation ----

COVERED = ["tag:co_op", "tag:horror"]  # they stand in for First-Person and VR, tag:action for 2D
HELD = {"exclude": COVERED, "covers": [{"id": "tag:covered_0", "word": "3D", "keys": COVERED}], "turn": 1,
        "recent": [{"user": "3Dゲームが苦手です", "read": {"exclude": ["tag:covered_0"]}}]}
AVOIDS_3D = CheckedParse(unmatched=["3D"], instead=[Instead(word="3D", key="tag:action")],
                         unread=[Unread(word="3D", english="3D", avoided=True)])


class FakeCoverer:
    def cover(self, word, opposite):
        return COVERED if word in ("3D", "3Dゲーム") else []


def engine(tmp_path, parse=None, reading=None, idle=()):
    suggest = lambda state, user, unread, lang: Suggestion(offers=[], idle=list(idle), info={})
    return DialogueEngine(FakeRetriever(), CATALOG, Names(NamesReader(), tag_names_ja=tmp_path / "none.json"),
                          lambda appids: {}, parse, log_root=None, context=FakeContext(reading), suggest=suggest,
                          coverer=FakeCoverer())


def test_the_reader_sees_one_condition_in_the_users_word_and_the_search_the_tags():
    state = ChatState(**{**HELD, "exclude": ["tag:own", *COVERED]})
    said = as_said(state)
    assert said.exclude == ["tag:own", "tag:covered_0"]
    assert CoveredNames(None, state.covers).attribute("tag:covered_0", "ja")["label"] == "3D"
    assert as_searched(said) == state
    taken_back = as_searched(said.model_copy(update={"exclude": ["tag:own"]}))
    assert taken_back.exclude == ["tag:own"] and taken_back.covers[0].keys == []
    wants_one = as_searched(said.model_copy(update={"include": ["tag:horror"]}))
    assert wants_one.exclude == ["tag:own", "tag:co_op"] and wants_one.include == ["tag:horror"]


def test_a_browser_cannot_send_a_cover_under_another_tags_name():
    assert Cover(id="tag:covered_1", word="3D", keys=["tag:x"]).keys == ["tag:x"]
    with pytest.raises(ValueError):
        Cover(id="tag:horror", word="3D", keys=[])


def test_an_avoided_word_without_a_tag_is_avoided_by_the_tags_that_go_with_it(tmp_path):
    e = engine(tmp_path, lambda text: AVOIDS_3D)
    first = e.turn(DialogueRequest(text="3Dゲームが苦手です"))
    turn, state = first["turn"], first["state"]
    assert state["exclude"] == COVERED and turn["user"]["unmatched"] == []
    assert [item["label"] for item in turn["user"]["exclude"]] == ["3D"]
    assert turn["covered"][0]["word"] == "3D" and [tag["key"] for tag in turn["covered"][0]["tags"]] == COVERED
    assert turn["question"]["key"] == "tag:action" and turn["offer"] == {"side": "include", "words": "3D"}
    assert state["recent"][-1]["read"]["exclude"] == ["tag:covered_0"]

    yes = e.turn(DialogueRequest(state=state, answer={"key": "tag:action", "answer": "yes"}))["state"]
    assert yes["include"] == ["tag:action"] and yes["exclude"] == COVERED
    no = e.turn(DialogueRequest(state=state, answer={"key": "tag:action", "answer": "no"}))["state"]
    assert no["include"] == [] and no["exclude"] == COVERED  # not 2D as well

    e.turn(DialogueRequest(state=state, text="うーん"))
    assert e.context.calls[-1]["state"].exclude == ["tag:covered_0"]


def test_a_typed_yes_to_the_opposite_leaves_the_covering_tags_avoided(tmp_path):
    """Read tag by tag, "はい" to 2D once moved VR to the wanted side."""
    def yes(state, pending, text):
        after = apply_update(state, TurnUpdate(include=["tag:action"])).model_copy(update={"turn": state.turn})
        return ContextReading(state=after, read=RecentRead(include=["tag:action"]), changes=changes(answer="yes"))

    after = engine(tmp_path, reading=yes).turn(DialogueRequest(state=HELD, text="はい"))["state"]
    assert after["include"] == ["tag:action"] and after["exclude"] == COVERED


def test_the_word_said_again_changes_nothing_and_is_not_unread(tmp_path):
    again = lambda state, pending, text: ContextReading(
        state=state, changes=changes(), unmatched=["3Dゲーム"],
        info={"instead": [Instead(word="3Dゲーム", key="tag:action")]})
    response = engine(tmp_path, reading=again).turn(DialogueRequest(state=HELD, text="だから3Dゲームは苦手"))
    user = response["turn"]["user"]
    assert response["state"]["exclude"] == COVERED and len(response["state"]["covers"]) == 1
    assert user["unmatched"] == [] and user["exclude"] == []
    assert [(item["label"], item["side"]) for item in user["kept"]] == [("3D", "exclude")]


def test_a_word_the_user_never_asked_to_avoid_is_not_covered(tmp_path):
    """"3Dが嫌だなんて言った？": the suggester says that the word asks for nothing."""
    protest = lambda state, pending, text: ContextReading(
        state=state, changes=changes(), unmatched=["3D"], info={"instead": [Instead(word="3D", key="tag:action")]})
    state = {"include": ["tag:action"], "turn": 1, "recent": [{"user": "アクション"}]}
    after = engine(tmp_path, reading=protest, idle=["3D"]).turn(DialogueRequest(state=state, text="3Dが嫌だなんて言った？"))
    assert after["state"]["exclude"] == [] and after["turn"]["covered"] == [] and after["turn"]["offer"] is None


def test_a_protest_that_takes_the_cover_back_does_not_bring_it_in_again(tmp_path):
    """"3Dが嫌だなんて言ってないよ" also reads as a mention of 3D."""
    reading = lambda state, pending, text: ContextReading(
        state=state.model_copy(update={"exclude": []}), changes=changes(removed=["tag:covered_0"]), unmatched=["3D"],
        info={"instead": [Instead(word="3D", key="tag:action")]})
    response = engine(tmp_path, reading=reading).turn(DialogueRequest(state=HELD, text="3Dが嫌だなんて言ってないよ"))
    assert response["state"]["exclude"] == [] and response["turn"]["user"]["unmatched"] == []
    assert response["turn"]["covered"] == [] and response["turn"]["offer"] is None


@pytest.mark.parametrize("wants", [False, True])
def test_a_cover_is_taken_back_as_one(tmp_path, wants):
    """"3Dでもいい" drops it; "3Dがやりたい" does too, and says that there is no such tag to look for."""
    def reading(state, pending, text):
        after = state.model_copy(update={"exclude": [], "include": ["tag:covered_0"] if wants else []})
        name = "reversed" if wants else "removed"
        return ContextReading(state=after, read=RecentRead(include=["tag:covered_0"] if wants else []),
                              changes=changes(**{name: ["tag:covered_0"]}))

    response = engine(tmp_path, reading=reading).turn(DialogueRequest(state=HELD, text="やっぱり3Dで"))
    state, user = response["state"], response["turn"]["user"]
    assert state["include"] == state["exclude"] == [] and state["covers"][0]["keys"] == []
    assert [item["label"] for item in user["removed"]] == ["3D"] and user["reversed"] == []
    assert user["unmatched"] == (["3D"] if wants else [])
    assert state["recent"][-1]["read"]["include"] == []


def test_covering_tags_spare_what_the_user_wants_and_the_users_own_exclusions(tmp_path):
    later = lambda state, pending, text: ContextReading(
        state=state, changes=changes(), unmatched=["3D"], info={"instead": [Instead(word="3D", key="tag:action")]})
    e = engine(tmp_path, reading=later)
    recent = [{"user": "x"}]
    wants = e.turn(DialogueRequest(text="3Dは苦手", state={"include": ["tag:co_op"], "turn": 1, "recent": recent}))
    assert wants["state"]["include"] == ["tag:co_op"] and wants["state"]["exclude"] == ["tag:horror"]
    own = [f"tag:own{i}" for i in range(11)]
    full = e.turn(DialogueRequest(text="3Dは苦手", state={"exclude": own, "turn": 1, "recent": recent}))
    assert full["state"]["exclude"] == own + ["tag:co_op"]
    assert [tag["key"] for tag in full["turn"]["covered"][0]["tags"]] == ["tag:co_op"]


def test_a_tag_taken_off_with_its_button_leaves_the_cover(tmp_path):
    state = engine(tmp_path).turn(DialogueRequest(state=HELD, remove=["tag:horror"]))["state"]
    assert state["exclude"] == state["covers"][0]["keys"] == ["tag:co_op"]


def test_the_reply_is_told_the_users_word_not_the_tags(tmp_path):
    from app.api.chat_evidence import Explainer

    seen = []
    e = engine(tmp_path, lambda text: AVOIDS_3D)
    e.explainer = Explainer(lambda messages, schema: seen.append(messages[-1]["content"]) or {}, top=1)
    e.turn(DialogueRequest(text="3Dゲームが苦手です"))
    assert "3D" in seen[0] and "Co-op" not in seen[0] and "Horror" not in seen[0]

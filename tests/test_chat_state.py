import json

import pytest
from pydantic import ValidationError

from app.api.chat_state import (
    MAX_ANCHORS,
    MAX_ATTRIBUTES,
    MAX_KEPT,
    MAX_TURN_TEXT,
    Candidate,
    ChatState,
    RecentAnswer,
    RecentRead,
    RecentTurn,
    TurnLog,
    TurnUpdate,
    append_turn_log,
    apply_update,
    rank_candidates,
    record_question,
    record_shown,
    tag_key,
)


def test_tag_key_merges_kinds_of_the_same_name():
    assert tag_key("genre:action") == tag_key("usertag:action") == "tag:action"


def test_untrusted_state_drops_malformed_ids_and_duplicates():
    state = ChatState.model_validate(
        {
            "include": ["tag:rogue_like", "tag:rogue_like", "Rogue-like", "tag:", 3, "studio:"],
            "anchors": ["105600", "Terraria", "105600"],
            "shown": ["730", "<script>"],
            "unknown_field": "ignored",
        }
    )
    assert state.include == ["tag:rogue_like"]
    assert state.anchors == ["105600"]
    assert state.shown == ["730"]


def test_lists_are_capped_keeping_the_latest():
    state = ChatState(include=[f"tag:t{i}" for i in range(MAX_ATTRIBUTES + 5)], anchors=["1", "2", "3", "4", "5"])
    assert len(state.include) == MAX_ATTRIBUTES
    assert state.include[-1] == f"tag:t{MAX_ATTRIBUTES + 4}"
    assert state.anchors == [str(i) for i in range(5 - MAX_ANCHORS + 1, 6)]


def test_exclude_wins_when_a_key_is_in_both():
    state = ChatState(include=["tag:horror", "tag:co_op"], exclude=["tag:horror"])
    assert state.include == ["tag:co_op"]
    assert state.exclude == ["tag:horror"]


def test_price_keys_become_max_price():
    state = ChatState(include=["price:10", "tag:racing"], exclude=["price:5"], max_price=20)
    assert state.max_price == 10
    assert state.include == ["tag:racing"]
    assert state.exclude == []


def test_relation_follows_anchors():
    assert ChatState(anchors=["105600"]).relation == "similar"
    assert ChatState(relation="co_played").relation is None


def test_first_turn_with_negation_and_budget():
    update = TurnUpdate(include=["tag:rogue_like"], exclude=["tag:horror"], max_price=10)
    state = apply_update(ChatState(), update)
    assert state.include == ["tag:rogue_like"]
    assert state.exclude == ["tag:horror"]
    assert state.max_price == 10
    assert state.turn == 1


def test_conditions_carry_over_and_a_later_turn_overrides():
    state = apply_update(ChatState(), TurnUpdate(include=["tag:co_op"], max_price=30))
    state = apply_update(state, TurnUpdate(exclude=["tag:co_op"], max_price=20))
    assert state.include == []
    assert state.exclude == ["tag:co_op"]
    assert state.max_price == 20


def test_two_turn_example_keeps_both_conditions():
    # 「協力プレイ必須」→「予算は20ドルまで」: the budget turn must not drop co-op
    state = apply_update(ChatState(), TurnUpdate(include=["tag:co_op"]))
    state = apply_update(state, TurnUpdate(max_price=20))
    assert state.include == ["tag:co_op"]
    assert state.max_price == 20


def test_no_preference_removes_the_key_and_stops_asking_about_it():
    state = ChatState(include=["tag:co_op"], exclude=["tag:online_co_op"])
    state = apply_update(state, TurnUpdate(no_preference=["tag:co_op", "tag:online_co_op"]))
    assert state.include == []
    assert state.exclude == []
    assert state.asked == ["tag:co_op", "tag:online_co_op"]


def test_reject_shown_moves_presented_games_to_rejected():
    state = record_shown(ChatState(), ["1", "2", "3"])
    state = apply_update(state, TurnUpdate(reject_shown=True, include=["tag:co_op"]))
    assert state.rejected == ["1", "2", "3"]
    assert set(state.unavailable_appids()) == {"1", "2", "3"}


def test_new_anchor_without_relation_is_similar_and_relation_alone_updates():
    state = apply_update(ChatState(), TurnUpdate(anchors=["620"], relation="same_developer"))
    assert state.relation == "same_developer"
    state = apply_update(state, TurnUpdate(anchors=["105600"]))
    assert state.anchors == ["620", "105600"]
    assert state.relation == "similar"
    state = apply_update(state, TurnUpdate(relation="co_played"))
    assert state.relation == "co_played"


def test_anchors_are_unavailable_as_results():
    state = ChatState(anchors=["105600"], shown=["730"], rejected=["730", "4000"])
    assert state.unavailable_appids() == ["105600", "730", "4000"]


def test_restricted_to_drops_unknown_ids_but_keeps_conditions():
    state = ChatState(include=["tag:rogue_like", "tag:made_up"], anchors=["105600", "999"], max_price=10, turn=2)
    restricted = state.restricted_to({"tag:rogue_like"}, {"105600"})
    assert restricted.include == ["tag:rogue_like"]
    assert restricted.anchors == ["105600"]
    assert restricted.max_price == 10
    assert restricted.turn == 2


def test_record_question_and_shown_do_not_duplicate():
    state = record_question(record_question(ChatState(), "tag:pixel_graphics"), "tag:pixel_graphics")
    assert state.asked == ["tag:pixel_graphics"]
    state = record_shown(record_shown(state, ["1", "2"]), ["2", "3"])
    assert state.shown == ["1", "2", "3"]


def test_rank_candidates_breaks_ties_by_appid_as_string():
    ranked = rank_candidates(
        [Candidate(appid="20", score=1.0), Candidate(appid="100", score=1.0), Candidate(appid="5", score=2.0)]
    )
    assert [candidate.appid for candidate in ranked] == ["5", "100", "20"]


def test_turn_log_is_one_json_line(tmp_path):
    path = tmp_path / "logs" / "turns.jsonl"
    state = ChatState()
    log = TurnLog(
        dialogue_id="u1-s0",
        turn=1,
        state_before=state,
        update=TurnUpdate(include=["tag:co_op"]),
        state_after=apply_update(state, TurnUpdate(include=["tag:co_op"])),
        pool_size=42,
        shown=[Candidate(appid="730", score=1.5)],
        question="tag:pixel_graphics",
        entropy={"tag:pixel_graphics": 0.97},
    )
    append_turn_log(path, log)
    append_turn_log(path, log)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert TurnLog.model_validate(json.loads(lines[0])) == log


def test_a_no_to_a_price_band_becomes_a_floor_that_only_rises():
    state = apply_update(ChatState(), TurnUpdate(exclude=["price:5"]))
    assert state.min_price == 5 and state.exclude == []
    state = apply_update(state, TurnUpdate(exclude=["price:0"]))
    assert state.min_price == 5
    state = apply_update(state, TurnUpdate(exclude=["price:10"], include=["price:20"]))
    assert (state.min_price, state.max_price) == (10, 20)
    assert state.restricted_to(set(), set()).min_price == 10


def test_tentative_keys_come_from_a_tentative_update_and_a_firm_answer_confirms_them():
    state = apply_update(ChatState(), TurnUpdate(include=["tag:action", "tag:horror"], anchors=["10"],
                                                 relation="same_developer", tentative=True))
    assert state.tentative == ["tag:action", "tag:horror"] and state.tentative_relation
    assert state.firm == []
    state = apply_update(state, TurnUpdate(include=["tag:action", "tag:puzzle"]))
    assert state.tentative == ["tag:horror"] and state.firm == ["tag:action", "tag:puzzle"]
    state = apply_update(state, TurnUpdate(exclude=["tag:horror"]))
    assert state.tentative == [] and state.tentative_relation


def test_a_tentative_update_never_makes_a_firm_key_tentative():
    state = apply_update(ChatState(), TurnUpdate(include=["tag:action"]))
    state = apply_update(state, TurnUpdate(include=["tag:action", "tag:horror"], tentative=True))
    assert state.tentative == ["tag:horror"]


def test_tentative_keys_stay_inside_include_and_the_relation_needs_anchors():
    state = ChatState(include=["tag:action"], tentative=["tag:action", "tag:horror"], tentative_relation=True)
    assert state.tentative == ["tag:action"] and not state.tentative_relation
    state = apply_update(ChatState(), TurnUpdate(anchors=["10"], tentative=True))
    assert state.tentative_relation
    assert not apply_update(state, TurnUpdate(anchors=["20"])).tentative_relation


def test_a_state_from_before_the_question_and_the_turns_reads_as_none():
    # what a page opened before them sends back, with the fields of the version before (ignored)
    state = ChatState.model_validate({"include": ["tag:co_op"], "turn": 2, "last_text": "ホラー以外で",
                                      "last_read": ["tag:horror"], "last_read_anchors": ["10"]})
    assert state.pending is None and state.recent == [] and state.include == ["tag:co_op"]
    assert "last_text" not in state.model_dump()
    assert ChatState(**state.model_dump()) == state


def test_a_turn_from_the_browser_is_cleaned_field_by_field():
    turn = RecentTurn.model_validate({
        "user": "  友達とできるのがいい" + "あ" * MAX_TURN_TEXT, "button": {"key": "bad key", "answer": "yes"},
        "read": {"include": ["tag:co_op", "tag:co_op", "DROP TABLE", 7], "anchors": ["10", "Portal"], "max_price": 15},
        "asked": "bad key"})
    assert turn.user.startswith("友達とできるのがいい") and len(turn.user) == MAX_TURN_TEXT
    assert turn.button is None and turn.asked is None
    assert turn.read == RecentRead(include=["tag:co_op"], anchors=["10"], max_price=15)
    assert RecentTurn.model_validate({"user": "   ", "button": None, "read": None, "asked": 3}) == RecentTurn()
    assert RecentTurn.model_validate({"button": {"key": "price:10", "answer": "no"}}).button == \
        RecentAnswer(key="price:10", answer="no")
    for broken in ({"button": {"key": "tag:horror", "answer": "maybe"}}, {"read": {"max_price": -1}},
                   {"read": {"relation": "friends"}}):
        with pytest.raises(ValidationError):
            RecentTurn.model_validate(broken)


def test_the_question_and_the_turns_from_the_browser_keep_what_is_valid_and_the_latest():
    turns = [{"user": f"{n}つ目の話", "read": {"include": ["tag:co_op"]}} for n in range(MAX_KEPT + 1)]
    state = ChatState.model_validate({"pending": "tag:horror", "recent": [
        "not a turn", None, turns[0], {"button": {"key": "tag:horror", "answer": "maybe"}}, turns[1], turns[2],
        {"read": {"relation": "friends"}}, *turns[3:]]})
    assert state.pending == "tag:horror" and len(state.recent) == MAX_KEPT
    assert [turn.user for turn in state.recent] == [turn["user"] for turn in turns[1:]]
    assert ChatState.model_validate({"pending": "DROP TABLE", "recent": "x"}) == ChatState()


def test_updates_and_searches_carry_the_question_and_the_turns():
    state = ChatState(exclude=["tag:2d"], pending="price:10", recent=[{"user": "平面のは苦手", "read": {"exclude": ["tag:2d"]}}])
    after = record_question(record_shown(apply_update(state, TurnUpdate(include=["tag:co_op"])), ["1"]), "price:10")
    assert after.pending == "price:10" and after.recent == state.recent


def test_restricted_to_also_filters_the_question_and_the_turns():
    state = ChatState(pending="tag:made_up", recent=[
        {"user": "協力できるの", "button": {"key": "tag:made_up", "answer": "yes"},
         "read": {"include": ["tag:co_op", "tag:made_up"], "exclude": ["tag:gone"], "anchors": ["400", "999"],
                  "max_price": 10}, "asked": "tag:made_up"},
        {"button": {"key": "price:10", "answer": "no"}, "read": {"min_price": 10}, "asked": "tag:co_op"}])
    restricted = state.restricted_to({"tag:co_op"}, {"400"})
    assert restricted.pending is None
    first, second = restricted.recent
    assert first.button is None and first.asked is None and first.user == "協力できるの"
    assert first.read == RecentRead(include=["tag:co_op"], anchors=["400"], max_price=10)
    assert second.button == RecentAnswer(key="price:10", answer="no") and second.asked == "tag:co_op"
    assert ChatState(pending="price:10").restricted_to(set(), set()).pending == "price:10"


def test_an_offer_belongs_to_the_question_on_screen():
    offer = {"key": "tag:2d", "side": "include", "words": " 3D " + "x" * 100}
    state = ChatState(pending="tag:2d", offer=offer, recent=[{"user": "a", "asked": "tag:2d", "offer": offer}])
    assert state.offer.words == ("3D " + "x" * 100)[:60] and state.recent[0].offer == state.offer
    assert ChatState(**state.model_dump()) == state
    assert apply_update(state, TurnUpdate(include=["tag:cute"])).offer == state.offer
    # another question on screen, or a malformed offer from the browser: none
    assert ChatState(pending="tag:cute", offer=offer).offer is None
    assert ChatState(offer=offer).offer is None
    assert ChatState(recent=[{"user": "a", "asked": "tag:cute", "offer": offer}]).recent[0].offer is None
    for bad in ({"key": "price:5", "side": "include", "words": "a"}, {"key": "tag:2d", "side": "both", "words": "a"},
                {"key": "tag:2d", "side": "include", "words": " "}, "tag:2d", 3):
        assert ChatState(pending="tag:2d", offer=bad).offer is None
    known = state.restricted_to({"tag:cute"}, set())
    assert known.offer is None and known.pending is None and known.recent[0].offer is None
    assert state.restricted_to({"tag:2d"}, set()).offer == state.offer

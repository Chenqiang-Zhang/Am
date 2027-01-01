import pytest

import math

from app.api.dialogue_recommend.search_games import (
    CO_PLAY_MIN_HOURS,
    CO_PLAY_QUERY,
    GAME_PLAYERS_QUERY,
    PLAYERS_QUERY,
    POPULARITY_WEIGHT,
    SOFT_FILL,
    TENTATIVE_QUERY,
    STUDIO_STRENGTH,
    CONDITIONS_QUERY,
    SAME_STUDIO_QUERY,
    UNRANKED_TAG_STRENGTH,
    AnchorProfile,
    GameAttributes,
    GraphRetriever,
    Vocabulary,
    anchor_profile,
    co_play_lift,
    feature_only_keys,
    one_edge_per_cover,
    score_co_play_rows,
    score_similar_rows,
    score_studio_rows,
    score_matching_rows,
    soft_met,
    condition_parameters,
    tag_strength,
)
from app.api.dialogue_recommend.conversation_state import ChatState

VOCABULARY = Vocabulary(
    tag_ids_by_key={
        "tag:action": ["genre:action", "usertag:action"],
        "tag:rogue_like": ["usertag:rogue_like"],
        "tag:horror": ["usertag:horror"],
    },
    studio_keys={"studio:valve"},
    appids={"10", "20", "30", "105600"},
)


class RecordingReader:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def query(self, cypher, **params):
        self.calls.append((cypher, params))
        if "max(COUNT" in cypher:
            return [{"n": 1000}]
        return self.rows


def test_tag_strength_runs_from_rank_one_to_the_cut():
    assert tag_strength(1) == pytest.approx(1.0)
    assert tag_strength(10) == pytest.approx(0.1)
    assert tag_strength(None) == UNRANKED_TAG_STRENGTH
    assert tag_strength(1) > tag_strength(2) > tag_strength(10)


def test_parameters_expand_tag_groups_and_split_studios():
    state = ChatState(
        include=["tag:action", "studio:valve"],
        exclude=["tag:horror"],
        max_price=10,
        anchors=["105600"],
        shown=["10"],
    )
    params = condition_parameters(state, VOCABULARY)
    assert params["include_tags"] == [["genre:action", "usertag:action"]]
    assert params["exclude_tags"] == [["usertag:horror"]]
    assert params["include_studios"] == ["valve"]
    assert params["exclude_studios"] == []
    assert params["wanted_tag_ids"] == ["genre:action", "usertag:action"]
    assert params["max_price"] == 10
    assert params["unavailable"] == ["105600", "10"]


def test_scores_add_the_strongest_edge_of_each_included_tag_group():
    rows = [
        {"appid": "10", "players": 0, "matched": [{"tag_id": "genre:action", "rank": None},
                                                  {"tag_id": "usertag:action", "rank": 1}]},
        {"appid": "20", "players": 0, "matched": [{"tag_id": "usertag:action", "rank": 5}]},
    ]
    ranked = score_matching_rows(rows, max_players=100)
    assert [candidate.appid for candidate in ranked] == ["10", "20"]
    assert ranked[0].score == pytest.approx(1.0)
    assert [(item.bridge_id, item.share) for item in ranked[0].evidence] == [("usertag:action", pytest.approx(1.0))]


def test_popularity_only_breaks_near_ties():
    rows = [
        {"appid": "10", "players": 1000, "matched": [{"tag_id": "usertag:action", "rank": 2}]},
        {"appid": "20", "players": 0, "matched": [{"tag_id": "usertag:action", "rank": 1}]},
        {"appid": "30", "players": 1000, "matched": [{"tag_id": "usertag:action", "rank": 1}]},
    ]
    ranked = score_matching_rows(rows, max_players=1000)
    assert [candidate.appid for candidate in ranked] == ["30", "20", "10"]
    assert ranked[0].score == pytest.approx(1.0 + POPULARITY_WEIGHT)


def test_equal_scores_come_out_by_appid():
    rows = [{"appid": appid, "players": 0, "matched": []} for appid in ("30", "100", "20")]
    assert [candidate.appid for candidate in score_matching_rows(rows, max_players=0)] == ["100", "20", "30"]


def test_retriever_drops_unknown_ids_before_querying_and_caps_k():
    reader = RecordingReader([{"appid": str(i), "players": i, "matched": []} for i in range(5)])
    retriever = GraphRetriever(reader, VOCABULARY)
    state = ChatState(include=["tag:action", "tag:made_up"], anchors=["999"])
    result = retriever.retrieve(state, k=3)
    cypher, params = reader.calls[-1]
    assert params["include_tags"] == [["genre:action", "usertag:action"]]
    assert params["unavailable"] == []
    assert len(result) == 3
    assert [candidate.appid for candidate in result] == ["4", "3", "2"]


def test_parameters_carry_the_price_floor():
    assert condition_parameters(ChatState(min_price=5), VOCABULARY)["min_price"] == 5


def test_studio_rows_add_one_strength_per_shared_developer_and_cite_the_anchor():
    rows = [
        {"appid": "10", "players": 0, "matched": [], "studios": [{"studio_id": "valve", "anchor": "620"}]},
        {"appid": "20", "players": 0, "matched": [],
         "studios": [{"studio_id": "valve", "anchor": "620"}, {"studio_id": "hidden_path", "anchor": "620"}]},
    ]
    ranked = score_studio_rows(rows, max_players=0)
    assert [candidate.appid for candidate in ranked] == ["20", "10"]
    assert ranked[1].score == pytest.approx(STUDIO_STRENGTH)
    assert [(item.path, item.bridge_id, item.anchor_appid) for item in ranked[1].evidence] == [
        ("studio", "valve", "620")
    ]


def test_co_play_lift_favours_games_the_fans_play_more_than_everyone_does():
    # Half of the fans play both games, but the second one is played by everyone.
    assert co_play_lift(co=50, fans=100, players=100, all_players=1000) > co_play_lift(
        co=50, fans=100, players=1000, all_players=1000)
    # With few players the pseudo-count holds the lift down.
    assert co_play_lift(co=5, fans=100, players=5, all_players=1000) < co_play_lift(
        co=50, fans=100, players=100, all_players=1000)


def test_co_play_rows_keep_only_games_that_pass_the_conditions_and_that_a_fan_played():
    rows = [{"appid": appid, "players": 100, "matched": []} for appid in ("10", "20", "30")]
    co_rows = [
        {"anchor": "620", "fans": 100, "appid": "10", "co": 20},
        {"anchor": "620", "fans": 100, "appid": "20", "co": 60},
        {"anchor": "620", "fans": 100, "appid": "40", "co": 90},  # fails the conditions
    ]
    ranked = score_co_play_rows(rows, co_rows, max_players=100, all_players=1000)
    assert [candidate.appid for candidate in ranked] == ["20", "10"]
    lift = co_play_lift(60, 100, 100, 1000)
    assert ranked[0].score == pytest.approx(math.log(lift) + POPULARITY_WEIGHT)
    evidence = ranked[0].evidence[0]
    assert (evidence.path, evidence.anchor_appid, evidence.count, evidence.share) == ("co_play", "620", 60, 0.6)


class RoutingReader:
    """Answers each template with its own rows and records the calls."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def query(self, cypher, **params):
        self.calls.append((cypher, params))
        if "max(COUNT" in cypher:
            return [{"n": 1000}]
        return self.routes.get(cypher, [])


def test_relation_picks_the_template():
    reader = RoutingReader({
        SAME_STUDIO_QUERY: [{"appid": "10", "players": 0, "matched": [],
                           "studios": [{"studio_id": "valve", "anchor": "105600"}]}],
        CONDITIONS_QUERY: [{"appid": "20", "players": 0, "matched": []}],
        CO_PLAY_QUERY: [{"anchor": "105600", "fans": 10, "appid": "20", "co": 5}],
        PLAYERS_QUERY: [{"n": 1000}],
    })
    retriever = GraphRetriever(reader, VOCABULARY)

    same = retriever.retrieve(ChatState(anchors=["105600"], relation="same_developer"), k=10)
    assert [candidate.appid for candidate in same] == ["10"]
    assert reader.calls[-1][0] == SAME_STUDIO_QUERY and reader.calls[-1][1]["anchors"] == ["105600"]

    co = retriever.retrieve(ChatState(anchors=["105600"], relation="co_played"), k=10)
    assert [candidate.appid for candidate in co] == ["20"]
    co_call = next(params for cypher, params in reader.calls if cypher == CO_PLAY_QUERY)
    assert co_call == {"anchors": ["105600"], "min_hours": CO_PLAY_MIN_HOURS}
    assert reader.calls[-1] == (PLAYERS_QUERY, {})

    retriever._profile_box["profile"] = AnchorProfile({"20": frozenset({"tag:action"})}, {"tag:action": 1.0})
    similar = retriever.retrieve(ChatState(anchors=["105600"]), k=10)
    assert [candidate.appid for candidate in similar] == ["20"]
    assert reader.calls[-1][0] == CONDITIONS_QUERY


def test_co_play_and_studio_queries_leave_the_anchor_out():
    assert "NOT c.appid IN $anchors" in CO_PLAY_QUERY
    assert "NOT g.appid IN $unavailable" in SAME_STUDIO_QUERY
    assert "s.studio_id <> ''" in SAME_STUDIO_QUERY


def test_co_play_counts_are_cached_per_anchor_set():
    reader = RoutingReader({
        CONDITIONS_QUERY: [{"appid": "20", "players": 0, "matched": []}],
        CO_PLAY_QUERY: [{"anchor": "105600", "fans": 10, "appid": "20", "co": 5}],
        PLAYERS_QUERY: [{"n": 1000}],
    })
    retriever = GraphRetriever(reader, VOCABULARY)
    state = ChatState(anchors=["105600"], relation="co_played")
    retriever.retrieve(state, k=10)
    retriever.retrieve(state.model_copy(update={"include": ["tag:action"]}), k=10)
    assert sum(cypher == CO_PLAY_QUERY for cypher, _ in reader.calls) == 1


def attributes(tags, studios=()):
    return GameAttributes(tag_keys=frozenset(tags), studio_keys=frozenset(studios), price=None, players=0)


def test_anchor_profile_weights_rare_keys_more():
    profile = anchor_profile({
        "1": attributes({"tag:action", "tag:rogue_like"}, {"studio:valve"}),
        "2": attributes({"tag:action"}),
        "3": attributes({"tag:action"}),
        "4": attributes({"tag:horror"}),
    })
    assert profile.idf["tag:rogue_like"] == pytest.approx(math.log(4))
    assert profile.idf["tag:action"] == pytest.approx(math.log(4 / 3))
    assert profile.keys_by_appid["1"] == {"tag:action", "tag:rogue_like", "studio:valve"}


def test_similar_rows_add_the_idf_of_what_each_game_shares_with_the_anchor():
    profile = anchor_profile({
        "620": attributes({"tag:action", "tag:rogue_like"}, {"studio:valve"}),
        "10": attributes({"tag:action", "tag:rogue_like"}),
        "20": attributes({"tag:action"}, {"studio:valve"}),
        "30": attributes({"tag:horror"}),
        "40": attributes({"tag:horror"}),
    })
    rows = [{"appid": appid, "players": 0, "matched": []} for appid in ("10", "20", "30")]
    ranked = score_similar_rows(rows, profile, ["620"], max_players=0)
    # 10 shares action and rogue_like, 20 shares action and Valve: both rare keys sit in 2 of 5 games
    assert [candidate.appid for candidate in ranked] == ["10", "20", "30"]
    assert ranked[0].score == pytest.approx(math.log(5 / 3) + math.log(5 / 2))
    assert ranked[1].score == pytest.approx(ranked[0].score)
    assert ranked[2].score == 0
    studio = [item for item in ranked[1].evidence if item.path == "studio"]
    assert [(item.bridge_id, item.anchor_appid) for item in studio] == [("valve", "620")]
    assert {item.bridge_id for item in ranked[0].evidence if item.path == "anchor_tag"} == {
        "tag:action", "tag:rogue_like"}


def test_the_profile_is_loaded_once():
    retriever = GraphRetriever(RoutingReader({}), VOCABULARY)
    assert retriever.profile() is retriever.profile()


def test_feature_only_groups_do_not_count_toward_anchor_similarity():
    vocabulary = Vocabulary(
        tag_ids_by_key={
            "tag:valve_anti_cheat_enabled": ["feature:valve_anti_cheat_enabled"],
            "tag:co_op": ["feature:co_op", "usertag:co_op"],
            "tag:action": ["genre:action", "usertag:action"],
        },
        studio_keys=set(),
        appids=set(),
    )
    assert feature_only_keys(vocabulary) == {"tag:valve_anti_cheat_enabled"}
    profile = anchor_profile({
        "1": attributes({"tag:valve_anti_cheat_enabled", "tag:co_op"}),
        "2": attributes({"tag:valve_anti_cheat_enabled", "tag:co_op"}),
        "3": attributes({"tag:action"}),
    }, feature_only_keys(vocabulary))
    assert profile.keys_by_appid["1"] == {"tag:co_op"}
    assert "tag:valve_anti_cheat_enabled" not in profile.idf


def soft_call(reader):
    return [params for cypher, params in reader.calls if cypher == TENTATIVE_QUERY][-1]


def soft_row(appid, tags=(), soft_studios=(), studios=()):
    return {"appid": appid, "players": 0, "matched": [{"tag_id": t, "rank": 1} for t in tags],
            "soft_studios": list(soft_studios), "studios": [{"studio_id": s, "anchor": "105600"} for s in studios]}


def test_tier_mode_keeps_a_firm_state_on_the_hard_path():
    reader = RoutingReader({CONDITIONS_QUERY: [{"appid": "20", "players": 0, "matched": []}]})
    retriever = GraphRetriever(reader, VOCABULARY, tier=True)
    retriever.retrieve(ChatState(include=["tag:action"]), k=10)
    assert reader.calls[-1][0] == CONDITIONS_QUERY


def test_tier_mode_ranks_tentative_keys_instead_of_filtering():
    reader = RoutingReader({TENTATIVE_QUERY: [
        soft_row("10", ["usertag:action"]), soft_row("20", ["usertag:action", "usertag:horror"]), soft_row("30"),
    ]})
    retriever = GraphRetriever(reader, VOCABULARY, tier=True)
    state = ChatState(include=["tag:action", "tag:horror", "tag:rogue_like"],
                      tentative=["tag:action", "tag:horror"])
    ranked = retriever.retrieve(state, k=10)
    assert [c.appid for c in ranked] == ["20", "10", "30"]
    assert ranked[0].score - ranked[1].score == pytest.approx(1.0)
    params = soft_call(reader)
    assert params["include_tags"] == [VOCABULARY.tag_ids_by_key["tag:rogue_like"]]  # only the firm key filters
    assert set(params["wanted_tag_ids"]) == {"genre:action", "usertag:action", "usertag:horror", "usertag:rogue_like"}
    assert params["require_shared_studio"] is False


def test_tier_mode_counts_a_tentative_same_developer_relation():
    reader = RoutingReader({TENTATIVE_QUERY: [soft_row("10", studios=["valve"]), soft_row("20")]})
    retriever = GraphRetriever(reader, VOCABULARY, tier=True)
    state = ChatState(anchors=["105600"], relation="same_developer", tentative_relation=True)
    ranked = retriever.retrieve(state, k=10)
    assert [c.appid for c in ranked] == ["10", "20"]
    assert ranked[0].score - ranked[1].score == pytest.approx(STUDIO_STRENGTH)
    assert soft_call(reader)["require_shared_studio"] is False
    firm = ChatState(include=["studio:valve"], tentative=["studio:valve"], anchors=["105600"], relation="same_developer")
    retriever.retrieve(firm, k=10)
    assert soft_call(reader)["require_shared_studio"] is True
    assert soft_call(reader)["soft_studios"] == ["valve"] and soft_call(reader)["include_studios"] == []


def test_soft_met_counts_each_tentative_key_met():
    state = ChatState(include=["tag:action", "studio:valve"], tentative=["tag:action", "studio:valve"])
    assert soft_met(soft_row("1", ["genre:action"], ["valve"]), state) == 2
    assert soft_met(soft_row("1"), state) == 0


def test_tier_mode_counts_players_once():
    reader = RoutingReader({
        TENTATIVE_QUERY: [soft_row("10"), soft_row("20")],
        GAME_PLAYERS_QUERY: [{"appid": "10", "players": 7}, {"appid": "20", "players": 3}],
    })
    retriever = GraphRetriever(reader, VOCABULARY, tier=True)
    assert retriever.players() == {"10": 7, "20": 3}
    assert retriever.players() == {"10": 7, "20": 3}
    assert sum(cypher == GAME_PLAYERS_QUERY for cypher, _ in reader.calls) == 1


def test_tier_mode_returns_the_best_tier_and_fills_one_list_with_near_misses():
    rows = [soft_row(str(i), ["usertag:action", "usertag:horror"]) for i in range(100, 103)]
    rows += [soft_row(str(i), ["usertag:action"]) for i in range(200, 220)]
    reader = RoutingReader({TENTATIVE_QUERY: rows})
    retriever = GraphRetriever(reader, VOCABULARY, tier=True)
    state = ChatState(include=["tag:action", "tag:horror"], tentative=["tag:action", "tag:horror"])
    assert [c.appid for c in retriever.retrieve(state, k=50)][:3] == ["100", "101", "102"]
    assert len(retriever.retrieve(state, k=50)) == SOFT_FILL
    assert retriever.retrieve(state, k=50)[0].score < 10  # no tier bonus in the score the questioner weighs
    reader.routes[TENTATIVE_QUERY] = rows * 1 + [soft_row(str(i), ["usertag:action", "usertag:horror"]) for i in range(300, 320)]
    assert {c.appid for c in retriever.retrieve(state, k=50)} == {str(i) for i in [*range(100, 103), *range(300, 320)]}


# ---- a wanted word that several tags stand for (conversation_state.Cover) ----

def covered_state(**more):
    return ChatState(include=["tag:covered_0"], covers=[{"id": "tag:covered_0", "word": "3D",
                                                         "keys": ["tag:fps", "tag:vr", "tag:gone"]}], **more)


COVER_VOCABULARY = Vocabulary({"tag:fps": ["usertag:fps"], "tag:vr": ["usertag:vr", "feature:vr"]}, set(), {"1", "2"})


def test_any_tag_of_a_wanted_cover_meets_it():
    state = covered_state().restricted_to(COVER_VOCABULARY.attribute_keys, COVER_VOCABULARY.appids)
    assert state.include == ["tag:covered_0"] and state.covers[0].keys == ["tag:fps", "tag:vr"]
    assert condition_parameters(state, COVER_VOCABULARY)["include_tags"] == [["usertag:fps", "usertag:vr", "feature:vr"]]
    row = soft_row("1", tags=["usertag:vr"])
    assert soft_met(row, covered_state(tentative=["tag:covered_0"])) == 1
    assert soft_met(soft_row("2"), covered_state(tentative=["tag:covered_0"])) == 0


def test_a_cover_whose_tags_are_not_in_the_graph_is_dropped():
    bare = ChatState(include=["tag:covered_0"], covers=[{"id": "tag:covered_0", "word": "3D", "keys": ["tag:gone"]}])
    assert bare.restricted_to(COVER_VOCABULARY.attribute_keys, set()).include == []


def test_a_wanted_cover_counts_as_one_condition_in_the_score():
    ranks = {"usertag:fps": 2, "usertag:vr": 1, "usertag:other": 4}
    rows = [{"appid": "1", "matched": [{"tag_id": tag, "rank": rank} for tag, rank in ranks.items()]}]
    slim = one_edge_per_cover(rows, covered_state())
    assert [match["tag_id"] for match in slim[0]["matched"]] == ["usertag:vr", "usertag:other"]
    assert one_edge_per_cover(rows, ChatState(include=["tag:fps"])) is rows

"""The scores of the walks: co-play, tags and studios."""

import itertools
import math

import pytest

from eval.static.methods import rank_by_item_knn
from tests.fake_graph import GAMES, PLAYS, FakeGraphReader
from tests.static_recommend.walks import recommend_along, rows_of_walks

TOTAL_GAMES = len(GAMES)


# u1 hides Charlie(30) and keeps Alpha(10), Bravo(20) and Golf(70).
U1 = rows_of_walks(FakeGraphReader(), "u1", {"30"})


def describe_links(links):
    return [(link["seed_appid"], link["studio_id"], link["seed_role"], link["game_role"]) for link in links]


# ---- co-play -------------------------------------------------------------------------------------


def test_co_play_is_normalised_by_both_degrees_without_the_player():
    # Echo(50) is played by p1, p2, solo. Alpha's other players: p1, p2, p5; Bravo's: p1, p3.
    echo = U1["peer"]["50"]
    assert echo["score"] == pytest.approx(2 / math.sqrt(3 * 3) + 1 / math.sqrt(2 * 3))
    assert [(seed["appid"], seed["co_players"]) for seed in echo["seeds"]] == [("10", 2), ("20", 1)]


def test_the_hidden_game_does_not_count_the_player():
    # u1 still has the PLAYED edge to Charlie(30) in the graph; p2, p4, p5 are the other players.
    charlie = U1["peer"]["30"]["seeds"][0]
    seed_players = len(FakeGraphReader().players_by_game[charlie["appid"]]) - 1
    assert charlie["term"] == pytest.approx(charlie["co_players"] / math.sqrt(seed_players * 3))


def test_hiding_a_game_equals_deleting_the_edge():
    with_edge = FakeGraphReader()
    without_edge = FakeGraphReader(plays=[play for play in PLAYS if play[:2] != ("u1", "30")])
    hidden = frozenset({"30"})
    assert rows_of_walks(with_edge, "u1", hidden) == rows_of_walks(without_edge, "u1", hidden)
    assert [item.model_dump() for item in recommend_along("peer", with_edge, "u1", 20, "en", hidden)] == [
        item.model_dump() for item in recommend_along("peer", without_edge, "u1", 20, "en", hidden)
    ]


def test_hiding_all_of_a_players_games_leaks_nothing():
    # p7 only played Delta(40). With it hidden only popularity is left, and it must not count p7.
    hidden = frozenset({"40"})
    with_edge = FakeGraphReader()
    without_edge = FakeGraphReader(plays=[play for play in PLAYS if play[:2] != ("p7", "40")])
    items = recommend_along("peer", with_edge, "p7", len(GAMES), "en", hidden)
    assert [item.model_dump() for item in items] == [
        item.model_dump() for item in recommend_along("peer", without_edge, "p7", len(GAMES), "en", hidden)
    ]
    assert {evidence.path for item in items for evidence in item.evidence} == {"popular"}
    delta = next(item for item in items if item.appid == "40")
    assert delta.evidence[0].count == 1  # p3; p7's own hidden edge does not count


def test_one_shared_game_is_enough_for_co_play():
    # solo only played Echo(50).
    assert set(rows_of_walks(FakeGraphReader(), "solo")["peer"]) == {"10", "20", "30", "60"}


@pytest.mark.parametrize("player_id,hidden", [("u1", {"30"}), ("u1", set()), ("p2", {"60"}), ("p6", {"90"})])
def test_co_play_reproduces_item_knn(player_id, hidden):
    """Co-play is the leak-free item-KNN."""
    reader = FakeGraphReader()
    rows = rows_of_walks(reader, player_id, hidden)["peer"]
    ranked = sorted(rows, key=lambda appid: (-round(rows[appid]["score"], 12), appid))
    item_knn = rank_by_item_knn(reader.all_play_records())(player_id, len(ranked), set(hidden))
    # Same order up to ties: item-KNN orders tied games its own way.
    position = 0
    for _, group in itertools.groupby(ranked, key=lambda appid: round(rows[appid]["score"], 6)):
        members = set(group)
        assert set(item_knn[position : position + len(members)]) == members
        position += len(members)
    assert position == len(ranked) > 0


# ---- tags ----------------------------------------------------------------------------------------


def tag_weight(preference, document_frequency):
    return preference * math.log(TOTAL_GAMES / document_frequency)


def test_tag_idf_and_matching_use_the_same_edges():
    # Action: genre or rank <= 10 on Alpha, Bravo, Echo, Foxtrot, India, Kilo. Charlie's rank-11 edge
    # is used neither for matching nor for the IDF.
    action = next(match for match in U1["tag"]["50"]["matches"] if match["concept"] == "action")
    assert action["term"] == pytest.approx(tag_weight(2, 6) / math.sqrt(U1["tag"]["50"]["concept_count"]))
    assert (action["seed_appid"], action["seed_name"], action["name"]) == ("10", "Alpha", "Action")


def test_tag_score_is_divided_by_the_square_root_of_the_tag_count():
    # India has 10 tags after merging genres with user tags (Casual is rank 11): Action, Indie, RPG,
    # Strategy, Puzzle, Shooter, Open World, Relaxing, Simulation, Multiplayer.
    expected = (
        tag_weight(2, 6)  # action
        + tag_weight(1, 3)  # shooter
        + tag_weight(1, 4)  # indie
        + tag_weight(1, 4)  # puzzle
        + tag_weight(1, 2)  # simulation
        + tag_weight(1, 2)  # relaxing
    ) / math.sqrt(10)
    india = U1["tag"]["90"]
    assert (india["concept_count"], len(india["matched"])) == (10, 6)
    assert india["score"] == pytest.approx(expected)


def test_genre_and_user_tag_with_one_name_count_once():
    # Alpha has both genre:action and usertag:action; Kilo(110) too. Kilo has one tag: action.
    kilo = U1["tag"]["110"]
    assert kilo["concept_count"] == 1
    assert kilo["score"] == pytest.approx(tag_weight(2, 6))


def test_feature_tags_are_not_used():
    assert "120" not in U1["tag"]  # Lima only has a Feature tag
    concepts = {match["concept"] for row in U1["tag"].values() for match in row["matches"]}
    assert not concepts & {"single_player", "co_op", "online_pvp"}


# ---- studios -------------------------------------------------------------------------------------


def test_self_published_seed_counts_once():
    # Valve developed and published both Alpha and Echo; Valve has 2 titles.
    echo = U1["studio"]["50"]
    assert echo["score"] == pytest.approx(1.0 / math.log(2 + 2))
    assert describe_links(echo["links"]) == [("10", "valve", "developer", "developer")]


def test_seed_sharing_two_studios_counts_once_through_the_stronger_one():
    # Mike(130) and Bravo(20): Indie Co developed both (3 titles), Big Pub published both (6 titles).
    # Golf(70) is only linked through Big Pub, as publisher of both.
    mike = U1["studio"]["130"]
    assert mike["score"] == pytest.approx(1.0 / math.log(2 + 3) + 0.5 / math.log(2 + 6))
    assert describe_links(mike["links"]) == [
        ("20", "indie_co", "developer", "developer"),
        ("70", "big_pub", "publisher", "publisher"),
    ]


def test_mixed_roles_get_the_publisher_weight():
    # Big Pub developed Kilo(110) but only published Bravo(20).
    link = next(link for link in U1["studio"]["110"]["links"] if link["seed_appid"] == "20")
    assert (link["seed_role"], link["game_role"]) == ("publisher", "developer")
    assert link["term"] == pytest.approx(0.5 / math.log(2 + 6))

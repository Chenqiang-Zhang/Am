"""Runs the Cypher in app/api/graph_queries.py against a real, throwaway Neo4j loaded with the fixture
graph (through data.steps.load, so the schema is the real one) and checks it against
tests/fake_graph.py.

Skipped unless TEST_NEO4J_URI and TEST_NEO4J_PASSWORD point at a Neo4j 5
database that is empty or was filled by this test before. Everything in it is deleted. Example:

    docker run -d --rm --name test-neo4j -p 127.0.0.1:17687:7687 \\
        -e NEO4J_AUTH=neo4j/<password> neo4j:5.26-community
    TEST_NEO4J_URI=bolt://127.0.0.1:17687 TEST_NEO4J_PASSWORD=<password> \\
        python -m pytest tests/utils/test_cypher_integration.py
"""

import os

import pytest
from neo4j import GraphDatabase

import data.steps.load
import app.api.graph_queries as graph_queries
from tests.static_recommend.walks import recommend_along, rows_of_walks
from tests.fake_graph import GAMES, PLAYER_IDS, FakeGraphReader, write_loader_input
from utils import settings
from app.api.graph_queries import RecommendGraphReader
from eval.graph_data import load_play_records, load_tag_ids_by_game

MARKER_LABEL = "TestFixture"

pytestmark = pytest.mark.skipif(
    not (os.environ.get("TEST_NEO4J_URI") and os.environ.get("TEST_NEO4J_PASSWORD")),
    reason="needs a throwaway Neo4j (TEST_NEO4J_URI / TEST_NEO4J_PASSWORD)",
)

# (player_id, hidden appids) pairs to compare on.
CASES = [
    ("u1", []), ("u1", ["30"]), ("u1", ["10"]), ("p2", ["60"]), ("p6", []), ("solo", []), ("p7", []), ("p7", ["40"]),
    ("p8", []), ("p8", ["150"]),
]


def write(cypher, **params):
    connection = settings.neo4j_connection()
    driver = GraphDatabase.driver(connection["uri"], auth=(connection["user"], connection["password"]))
    with driver, driver.session(database=connection["database"]) as session:
        session.run(cypher, **params).consume()


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    original_connection = settings.neo4j_connection
    settings.neo4j_connection = lambda: {
        "uri": os.environ["TEST_NEO4J_URI"],
        "user": "neo4j",
        "password": os.environ["TEST_NEO4J_PASSWORD"],
        "database": "neo4j",
    }
    connection = settings.neo4j_connection()
    driver = GraphDatabase.driver(connection["uri"], auth=(connection["user"], connection["password"]))
    with driver, driver.session(database=connection["database"]) as session:
        nodes = session.run("MATCH (n) RETURN count(n) AS n").single()["n"]
        markers = session.run(f"MATCH (n:{MARKER_LABEL}) RETURN count(n) AS n").single()["n"]
        if nodes and not markers:
            pytest.fail(f"{connection['uri']} holds data this test did not create; refusing to delete it")
        # Mark the database first and unmark it never: an interrupted run can always be cleaned up next time.
        session.run(f"MERGE (:{MARKER_LABEL})").consume()
        session.run("MATCH ()-[r]->() CALL { WITH r DELETE r } IN TRANSACTIONS OF 10000 ROWS").consume()
        session.run(
            f"MATCH (n) WHERE NOT n:{MARKER_LABEL} CALL {{ WITH n DELETE n }} IN TRANSACTIONS OF 10000 ROWS"
        ).consume()

        directory = tmp_path_factory.mktemp("graph")
        write_loader_input(directory)
        original = data.steps.load.data_dir
        data.steps.load.data_dir = lambda name: directory
        try:
            data.steps.load.load_graph()
        finally:
            data.steps.load.data_dir = original

    graph_reader = RecommendGraphReader()
    yield graph_reader
    graph_reader.close()
    settings.neo4j_connection = original_connection


def normalize(value):
    """Round floats and sort the per-game tag list, whose order the database does not fix."""
    if isinstance(value, float):
        return round(value, 9)
    if isinstance(value, dict):
        normalized = {key: normalize(inner) for key, inner in value.items()}
        if isinstance(normalized.get("tags"), list):
            normalized["tags"] = sorted(normalized["tags"], key=repr)
        return normalized
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return value


def assert_same(actual, expected):
    assert normalize(actual) == normalize(expected)


@pytest.mark.parametrize("player_id,hidden", CASES)
def test_played_games_match_the_reference(reader, player_id, hidden):
    fake = FakeGraphReader()
    played = reader.played_games(player_id, hidden)
    assert_same(played, fake.played_games(player_id, hidden))


def test_popular_games_reviews_and_players_match_the_reference(reader):
    fake = FakeGraphReader()
    assert_same(reader.popular_games(12), fake.popular_games(12))
    assert_same(reader.top_reviews("10", 5), fake.top_reviews("10", 5))
    assert_same(reader.sample_players(10), fake.sample_players(10))
    assert sorted(load_play_records(reader)) == sorted(fake.all_play_records())
    assert load_tag_ids_by_game(reader) == fake.tag_ids_by_game()
    assert {row["player_id"] for row in reader.sample_players(50)} <= set(PLAYER_IDS)


@pytest.mark.parametrize("player_id,hidden", CASES)
def test_path_queries_match_the_formulas(reader, player_id, hidden):
    hidden_appids = frozenset(hidden)
    assert_same(
        rows_of_walks(reader, player_id, hidden_appids),
        rows_of_walks(FakeGraphReader(), player_id, hidden_appids),
    )


def test_played_edges_run_from_a_player_to_a_game_without_parallels(reader):
    """co_play_scores relies on both: it matches PLAYED without labels, and its count fields cannot
    carry only if no player has two edges to one game."""
    assert reader.query("MATCH (a)-[r:PLAYED]->(b) WHERE NOT (a:Player AND b:Game) RETURN count(r) AS n") == [{"n": 0}]
    assert reader.query(
        "MATCH (p:Player)-[r:PLAYED]->(g:Game) WITH p, g, count(r) AS edges WHERE edges > 1 RETURN count(*) AS n"
    ) == [{"n": 0}]


@pytest.mark.parametrize("seed_batch,word_bits", [(1, 63), (2, 3)])
@pytest.mark.parametrize("player_id,hidden", CASES)
def test_co_play_counts_do_not_depend_on_batch_or_word_size(
    reader, monkeypatch, player_id, hidden, seed_batch, word_bits
):
    played = reader.played_games(player_id, hidden)
    appids = [game["appid"] for game in played]
    args = (player_id, appids, appids, 3)
    expected = reader.co_play_scores(*args)
    monkeypatch.setattr(graph_queries, "SEED_BATCH", seed_batch)
    monkeypatch.setattr(graph_queries, "WORD_BITS", word_bits)
    assert reader.co_play_scores(*args) == expected


def test_co_play_seeds_the_player_did_not_play_match_the_reference(reader):
    graph = FakeGraphReader()
    others = sorted(appid for appid, players in graph.players_by_game.items() if players and "u1" not in players)
    seeds = others + ["10"]
    args = ("u1", seeds, ["10"], len(seeds))
    rows = reader.co_play_scores(*args)
    assert_same(rows, graph.co_play_scores(*args))


@pytest.mark.parametrize("player_id,hidden", CASES)
def test_tag_and_popularity_rows_match_the_reference(reader, player_id, hidden):
    """Also with seeds outside played_appids, no played_appids, an unknown seed and an unknown player."""
    fake = FakeGraphReader()
    played = reader.played_games(player_id, [])
    seeds = ["999"] + [game["appid"] for game in played]
    for concept_limit in (30, 2):
        assert_same(reader.tag_concepts(seeds, concept_limit), fake.tag_concepts(seeds, concept_limit))
    visible = [game["appid"] for game in played if game["appid"] not in hidden]
    for played_appids in (visible, visible[::2], []):
        for concept_limit, evidence_limit in ((30, 3), (2, 1), (30, 20)):
            args = (fake.tag_concepts(seeds, concept_limit), played_appids, evidence_limit)
            assert_same(reader.tag_concept_scores(*args), fake.tag_concept_scores(*args))
        for popularity_of in (player_id, "nobody"):
            assert reader.game_popularity(popularity_of, played_appids) == fake.game_popularity(
                popularity_of, played_appids
            )


@pytest.mark.parametrize("player_id", ["u1", "p1", "nobody"])
def test_the_queries_of_the_static_walks_match_the_reference(reader, player_id):
    fake = FakeGraphReader()
    for appids in (["10", "20", "30", "70"], ["40"], []):
        assert reader.studios_of(appids) == fake.studios_of(appids)
        assert reader.most_players(appids) == fake.most_players(appids)
    assert reader.praise(player_id) == fake.praise(player_id)


def test_a_tag_condition_only_lets_games_with_its_tags_through(reader):
    played = ["10", "20", "30", "70"]
    fake = FakeGraphReader()
    for wanted in ({"shooter"}, {"puzzle", "indie"}, set()):
        group = [concept for concept in fake.tag_concepts(played, 30) if concept["concept"] in wanted]
        rows = reader.tag_concept_scores(group, played, 3)
        expected = fake.tag_concept_scores(group, played, 3)
        assert [row["appid"] for row in rows] == [row["appid"] for row in expected]
        assert [row["score"] for row in rows] == pytest.approx([row["score"] for row in expected])
        assert {match["concept"] for row in rows for match in row["matches"]} == wanted


def test_the_loader_sets_the_japanese_tag_names(reader):
    rows = reader.query("MATCH (t:Tag {tag_id: 'usertag:action'}) RETURN t.name_ja AS name_ja")
    assert rows == [{"name_ja": "アクション"}]


def test_games_by_appids_match_the_reference(reader):
    appids = [game["appid"] for game in reversed(GAMES)] + ["999"]
    rows = reader.games_by_appids(appids)
    assert_same(rows, FakeGraphReader().games_by_appids(appids))
    assert [row["appid"] for row in rows] == appids[:-1]


@pytest.mark.parametrize("player_id,hidden", CASES + [("nobody", [])])
def test_recommendations_match_the_reference(reader, player_id, hidden):
    for lang in ("en", "ja"):
        actual = recommend_along("tag", reader, player_id, 20, lang, frozenset(hidden))
        expected = recommend_along("tag", FakeGraphReader(), player_id, 20, lang, frozenset(hidden))
        assert_same([item.model_dump() for item in actual], [item.model_dump() for item in expected])


@pytest.mark.parametrize("player_id,appid,hours", [("u1", "30", 5.0), ("p7", "40", 4.0)])
def test_deleting_the_hidden_edge_changes_nothing(reader, player_id, appid, hours):
    """Hiding a game in the query equals deleting the player's PLAYED edge."""
    hidden = frozenset({appid})
    before = rows_of_walks(reader, player_id, hidden)
    before_items = [item.model_dump() for item in recommend_along("tag", reader, player_id, 20, "en", hidden)]
    edge = {"player_id": player_id, "appid": appid}
    write("MATCH (:Player {player_id: $player_id})-[edge:PLAYED]->(:Game {appid: $appid}) DELETE edge", **edge)
    try:
        assert rows_of_walks(reader, player_id, hidden) == before
        assert [item.model_dump() for item in recommend_along("tag", reader, player_id, 20, "en", hidden)] == before_items
    finally:
        write(
            "MATCH (p:Player {player_id: $player_id}), (g:Game {appid: $appid}) "
            "MERGE (p)-[edge:PLAYED]->(g) SET edge.hours = $hours, edge.hours_2w = 0.0",
            hours=hours,
            **edge,
        )

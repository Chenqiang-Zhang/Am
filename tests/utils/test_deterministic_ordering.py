"""The same user always gets the same Top-K and the same reasons."""

import pytest

from tests.fake_graph import FakeGraphReader
from tests.recording_reader import (
    UNIQUE_SORT_KEYS,
    CoPlayReader,
    PopularityReader,
    RecordingGraphReader,
    TagConceptReader,
    last_sort_key,
    order_by_clauses,
)
from tests.static_recommend.walks import recommend_along


def summarize(recommendations):
    return [
        (
            item.appid,
            round(item.score, 12),
            item.explanation,
            [(reason.kind, reason.label) for reason in item.reasons],
            [evidence.model_dump() for evidence in item.evidence or []],
        )
        for item in recommendations
    ]


@pytest.mark.parametrize("lang", ["en", "ja"])
def test_three_runs_give_identical_top_k_and_reasons(lang):
    reader = FakeGraphReader()
    runs = [summarize(recommend_along("tag", reader, "u1", 10, lang, frozenset({"30"}))) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    assert runs[0], "the fixture user should get recommendations"


@pytest.mark.parametrize("player_id,hidden", [("u1", {"30"}), ("p2", set()), ("solo", set())])
def test_result_does_not_depend_on_database_row_order(player_id, hidden):
    expected = summarize(recommend_along("tag", FakeGraphReader(), player_id, 10, "en", frozenset(hidden)))
    for shuffle_seed in range(5):
        reader = FakeGraphReader(shuffle_seed=shuffle_seed)
        assert summarize(recommend_along("tag", reader, player_id, 10, "en", frozenset(hidden))) == expected


SEEDS = ["10"]
# co_play_scores, game_popularity and the candidates of tag_concept_scores are sorted in Python (tested
# at the end of this file); the concept table is still sorted in Cypher.
RANKING_QUERIES = {
    "popular_games": lambda reader: reader.popular_games(10),
    "played_games": lambda reader: reader.played_games("u1", []),
    "tag_concepts": lambda reader: reader.tag_concepts(SEEDS, 30),
    "studio_scores": lambda reader: reader.studio_scores(SEEDS, ["10"], 1.0, 0.5, 3),
}


@pytest.mark.parametrize("name", sorted(RANKING_QUERIES))
def test_every_order_by_in_ranking_queries_ends_with_a_unique_key(name):
    reader = RecordingGraphReader()
    RANKING_QUERIES[name](reader)
    clauses = [clause for statement in reader.statements for clause in order_by_clauses(statement)]
    assert clauses, f"{name} should sort its rows"
    for clause in clauses:
        assert any(key in last_sort_key(clause) for key in UNIQUE_SORT_KEYS), (name, clause)


@pytest.mark.parametrize("name", ["tag_concepts", "studio_scores"])
def test_head_or_slice_of_collect_is_preceded_by_an_explicit_order(name):
    reader = RecordingGraphReader()
    RANKING_QUERIES[name](reader)
    clauses = reader.statements[0].split(" WITH ")
    picking = [index for index, clause in enumerate(clauses) if "head(collect(" in clause or ")[..$" in clause]
    assert picking
    for index in picking:
        assert "ORDER BY" in clauses[index - 1], (name, clauses[index - 1], clauses[index])


@pytest.mark.parametrize("player_id,hidden", [("u1", ["30"]), ("p6", []), ("p8", ["150"])])
def test_co_play_scores_sorts_rows_and_evidence_itself(player_id, hidden):
    """Rows by (-score, appid), the evidence of a row by (-term, seed appid), whatever order the
    database returns its rows and candidates in."""
    played = FakeGraphReader().played_games(player_id, hidden)
    appids = [game["appid"] for game in played]
    args = (player_id, appids, appids, 3)
    expected = CoPlayReader(FakeGraphReader()).co_play_scores(*args)
    assert expected == sorted(expected, key=lambda row: (-row["score"], row["appid"]))
    for row in expected:
        assert row["seeds"] == sorted(row["seeds"], key=lambda seed: (-seed["term"], seed["appid"]))
    for shuffle_seed in range(5):
        assert CoPlayReader(FakeGraphReader(), shuffle_seed=shuffle_seed).co_play_scores(*args) == expected


@pytest.mark.parametrize("player_id,hidden", [("u1", ["30"]), ("p6", []), ("p8", ["150"])])
def test_tag_concept_scores_sorts_rows_and_evidence_itself(player_id, hidden):
    """Rows by (-score, appid), the matches of a row by (-term, concept), whatever order the database
    returns the concepts, the candidates and their matched concepts in."""
    played = FakeGraphReader().played_games(player_id, hidden)
    appids = [game["appid"] for game in played]

    def scores(reader):
        return reader.tag_concept_scores(reader.tag_concepts(appids, 30), appids, 3)

    expected = scores(TagConceptReader(FakeGraphReader()))
    assert expected == sorted(expected, key=lambda row: (-row["score"], row["appid"]))
    for row in expected:
        assert row["matches"] == sorted(row["matches"], key=lambda match: (-match["term"], match["concept"]))
    for shuffle_seed in range(5):
        assert scores(TagConceptReader(FakeGraphReader(), shuffle_seed=shuffle_seed)) == expected


@pytest.mark.parametrize("player_id,hidden", [("u1", ["30"]), ("p8", ["150"]), ("nobody", [])])
def test_game_popularity_sorts_rows_itself(player_id, hidden):
    """Rows by (-players, appid), whatever order the database collects the games in."""
    played_appids = [game["appid"] for game in FakeGraphReader().played_games(player_id, hidden)]
    expected = PopularityReader(FakeGraphReader()).game_popularity(player_id, played_appids)
    assert expected == sorted(expected, key=lambda row: (-row["players"], row["appid"]))
    for shuffle_seed in range(5):
        reader = PopularityReader(FakeGraphReader(), shuffle_seed=shuffle_seed)
        assert reader.game_popularity(player_id, played_appids) == expected

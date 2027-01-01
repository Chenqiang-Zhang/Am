"""tag_concept_scores reads the concept table, then the concepts each candidate matched, and adds the
terms up in Python. Against a stand-in for Neo4j it must equal the formula, written concept by concept
in FakeGraphReader.tag_concept_scores. The stand-in answers TAG_CONCEPTS with a concept table of its own,
which must equal FakeGraphReader.concept_table; that one is pinned where the appid order decides."""

import math

import pytest

from tests.fake_graph import FakeGraphReader
from tests.recording_reader import RecordingGraphReader, TagConceptReader
from tests.static_recommend.walks import recommend_along
from app.api.graph_queries import TAG_CANDIDATES, TAG_CONCEPTS

CASES = [("u1", ["30"]), ("u1", []), ("p2", ["60"]), ("p6", []), ("p8", []), ("p8", ["150"]), ("solo", [])]


def played_appids_of(player_id, hidden):
    return [game["appid"] for game in FakeGraphReader().played_games(player_id, hidden)]


def scores(reader, seeds, played_appids, concept_limit, evidence_limit):
    return reader.tag_concept_scores(reader.tag_concepts(seeds, concept_limit), played_appids, evidence_limit)


class CannedReader(RecordingGraphReader):
    """Answers each statement with the next of the given answers and keeps the parameters."""

    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)
        self.params = []

    def query(self, cypher, **params):
        self.statements.append(cypher)
        self.params.append(params)
        return self.answers.pop(0)


def concept_row(concept, weight):
    return {
        "concept": concept,
        "weight": weight,
        "seed_appid": "10",
        "seed_name": "Alpha",
        "name": concept.upper(),
        "tag_ids": [f"genre:{concept}", f"usertag:{concept}"],
    }


def test_the_concept_table_orders_seeds_by_appid_as_a_string():
    # p8's games as seeds: Mike(130) comes before India(90).
    seeds = sorted(FakeGraphReader().games_by_player["p8"], key=int)
    table = FakeGraphReader().concept_table(seeds, 30)
    assert [
        (row["concept"], [holder["appid"] for holder in row["holders"]], row["seed_appid"], row["document_frequency"])
        for row in table
    ] == [
        ("strategy", ["80", "90"], "80", 2),
        ("indie", ["130", "90"], "130", 4),
        ("puzzle", ["130", "90"], "130", 4),
        ("multiplayer", ["90"], "90", 2),
        ("relaxing", ["90"], "90", 2),
        ("simulation", ["90"], "90", 2),
        ("open_world", ["90"], "90", 3),
        ("rpg", ["90"], "90", 3),
        ("shooter", ["90"], "90", 3),
        ("action", ["90"], "90", 6),
    ]
    for row in table:
        assert row["games"] == 22
        assert row["weight"] == len(row["holders"]) * math.log(22 / row["document_frequency"])
        assert row["seed_name"] == row["holders"][0]["name"]


@pytest.mark.parametrize("player_id,hidden", CASES)
def test_the_concept_table_equals_the_formula(player_id, hidden):
    seeds = ["999"] + played_appids_of(player_id, hidden)
    for concept_limit in (1, 3, 30):
        reader = TagConceptReader(FakeGraphReader())
        assert reader.tag_concepts(seeds, concept_limit) == FakeGraphReader().tag_concepts(seeds, concept_limit)
        assert reader.statements == [TAG_CONCEPTS]


@pytest.mark.parametrize("player_id,hidden", CASES)
def test_scores_equal_the_formula(player_id, hidden):
    played = played_appids_of(player_id, hidden)
    reader = TagConceptReader(FakeGraphReader())
    assert scores(reader, played, played, 30, 3) == scores(FakeGraphReader(), played, played, 30, 3)
    assert reader.statements == [TAG_CONCEPTS, TAG_CANDIDATES]


@pytest.mark.parametrize("player_id,hidden", [("p6", []), ("p8", ["150"])])
def test_other_limits_equal_the_formula(player_id, hidden):
    # Terms tie often: ties go by concept, equal scores by appid.
    for concept_limit in (1, 3, 30):
        for evidence_limit in (0, 1, 3, 20):
            played = played_appids_of(player_id, hidden)
            expected = scores(FakeGraphReader(), played, played, concept_limit, evidence_limit)
            assert scores(TagConceptReader(FakeGraphReader()), played, played, concept_limit, evidence_limit) == expected


def test_seeds_outside_played_appids_and_unknown_seeds_equal_the_formula():
    # All of u1's games are seeds but only Alpha is visible, so the other three are candidates too.
    seeds = ["999"] + played_appids_of("u1", [])
    for played_appids in (["10"], []):
        args = (seeds, played_appids, 30, 3)
        rows = scores(TagConceptReader(FakeGraphReader()), *args)
        assert rows == scores(FakeGraphReader(), *args)
        assert {"20", "30", "70"} <= {row["appid"] for row in rows}


def test_without_concepts_the_candidates_are_not_read():
    reader = TagConceptReader(FakeGraphReader())
    assert scores(reader, [], ["10"], 30, 3) == []
    assert scores(reader, ["140"], [], 30, 3) == []  # November has no tags
    assert reader.statements == [TAG_CONCEPTS, TAG_CONCEPTS]


class TagPathReader(TagConceptReader):
    """Records and answers the tag statements as TagConceptReader; the other path queries come from the fake."""

    def played_games(self, player_id, hide_appids):
        return self.graph.played_games(player_id, hide_appids)

    def co_play_scores(self, *args):
        return self.graph.co_play_scores(*args)

    def studio_scores(self, *args):
        return self.graph.studio_scores(*args)

    def game_popularity(self, *args):
        return self.graph.game_popularity(*args)

    def studios_of(self, *args):
        return self.graph.studios_of(*args)

    def most_players(self, *args):
        return self.graph.most_players(*args)

    def praise(self, *args):
        return self.graph.praise(*args)

    def games_by_appids(self, *args):
        return self.graph.games_by_appids(*args)


@pytest.mark.parametrize(
    "player_id,hidden,statements",
    [("u1", ["30"], [TAG_CONCEPTS, TAG_CANDIDATES]), ("p8", [], [TAG_CONCEPTS, TAG_CANDIDATES]), ("p7", ["40"], [])],
)
def test_the_tag_walk_reads_the_concept_table_once(player_id, hidden, statements):
    """The player's concept table is passed on to tag_concept_scores, so the tag walk runs TAG_CONCEPTS and
    TAG_CANDIDATES once each (none without seeds: p7 hides its only game)."""
    reader = TagPathReader(FakeGraphReader())
    found = recommend_along("tag", reader, player_id, 10, "en", hidden)
    assert reader.statements == statements
    assert found == recommend_along("tag", FakeGraphReader(), player_id, 10, "en", hidden)


def test_a_candidate_is_built_from_the_concept_rows_it_matched():
    concepts = [concept_row("b", 2.0), concept_row("a", 2.0), concept_row("c", 1.0)]
    columns = {"appids": ["20", "10", "30"], "matched": [[2, 0], [1, 0, 2], [1]], "concept_counts": [4, 4, 1]}
    reader = CannedReader([columns])
    rows = reader.tag_concept_scores(concepts, ["40"], 2)
    assert reader.params[0]["tag_ids"] == [concept["tag_ids"] for concept in concepts]
    # term = weight / sqrt(concept_count); the evidence is the first 2 by (-term, concept)
    assert [(row["appid"], row["score"], row["concept_count"]) for row in rows] == [
        ("10", 2.5, 4),
        ("30", 2.0, 1),
        ("20", 1.5, 4),
    ]
    assert [(match["concept"], match["term"]) for match in rows[0]["matches"]] == [("a", 1.0), ("b", 1.0)]
    assert [row["matched"] for row in rows] == [["a", "b", "c"], ["a"], ["b", "c"]]  # all, by (-term, concept)
    seed = {"seed_appid": "10", "seed_name": "Alpha"}
    assert rows[2]["matches"] == [
        {"concept": "b", "name": "B", **seed, "term": 1.0},
        {"concept": "c", "name": "C", **seed, "term": 0.5},
    ]


def test_terms_are_added_one_by_one_from_the_largest():
    """As Cypher's sum() after ORDER BY term DESC: 1e16 + 1 rounds back to 1e16, twice. Added from the
    smallest, or with Python's sum() (which compensates rounding since 3.12), the total is 1e16 + 2."""
    concepts = [concept_row("x", 1.0), concept_row("y", 1e16), concept_row("z", 1.0)]
    reader = CannedReader([{"appids": ["10"], "matched": [[0, 1, 2]], "concept_counts": [1]}])
    [row] = reader.tag_concept_scores(concepts, [], 3)
    assert row["score"] == 1e16

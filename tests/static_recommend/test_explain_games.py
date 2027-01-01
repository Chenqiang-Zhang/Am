"""Evidence as paths. The reason text states nothing but evidence fields."""

import math

import pytest
from fastapi.testclient import TestClient

from app.api.graph_queries import tag_row
from app.api.main import app, get_recommend_graph
from app.api.schemas import Evidence, Reason, Recommendation
from app.api.static_recommend import read_player as player_module
from app.api.static_recommend.explain_games import build_evidence, describe_evidence, tag_anchor
from app.api.static_recommend.read_player import generic_tags, read_player
from app.api.static_recommend.search_games import EVIDENCE_PER_PATH
from tests.fake_graph import GAMES, FakeGraphReader
from tests.static_recommend.walks import recommend_along

U1_CONCEPTS = read_player(FakeGraphReader(), "u1", frozenset({"30"})).concepts
UCSD_GAMES = 9192


@pytest.mark.parametrize("walk", ["peer", "tag", "studio"])
def test_every_game_of_a_walk_carries_evidence_that_explains_its_score(walk):
    for item in recommend_along(walk, FakeGraphReader(), "u1", len(GAMES), "en", {"30"}):
        assert item.evidence, item.appid
        if item.score == 0:
            assert [evidence.path for evidence in item.evidence] == ["popular"]
            continue
        assert {evidence.path for evidence in item.evidence} == {walk}
        assert 0 < sum(evidence.share for evidence in item.evidence) <= 1 + 1e-9


def tag(seed, name):
    return Evidence(path="tag", seed_appid=seed.lower(), seed_name=seed, bridge_id=name.lower(), bridge_name=name, share=0.1)


def test_the_tag_sentence_states_the_tags_of_one_seed():
    evidence = [tag("Alpha", "Action"), tag("Bravo", "Indie"), tag("Alpha", "Shooter")]
    reasons, text = describe_evidence(evidence, "en", "bravo")
    assert text == "Shares Indie with Bravo"
    assert [(reason.kind, reason.label) for reason in reasons] == [("game", "Bravo"), ("tag", "Indie")]
    assert describe_evidence(evidence, "ja", "bravo")[1] == "『Bravo』と共通するタグ: Indie"
    # No instance names the anchor (or there is none): the seed of the first instance.
    for anchor in ("charlie", None):
        reasons, text = describe_evidence(evidence, "en", anchor)
        assert text == "Shares Action, Shooter with Alpha"
        assert [(reason.kind, reason.label) for reason in reasons] == [
            ("game", "Alpha"),
            ("tag", "Action"),
            ("tag", "Shooter"),
        ]
    assert describe_evidence(evidence, "ja")[1] == "『Alpha』と共通するタグ: Action、Shooter"


def test_generic_tags_are_stated_only_if_all_instances_of_the_seed_are_generic():
    generic = {"multiplayer", "singleplayer"}
    evidence = [tag("Alpha", "Multiplayer"), tag("Alpha", "Shooter"), tag("Alpha", "Singleplayer")]
    reasons, text = describe_evidence(evidence, "en", "alpha", generic)
    assert text == "Shares Shooter with Alpha"
    assert [(reason.kind, reason.label) for reason in reasons] == [("game", "Alpha"), ("tag", "Shooter")]
    # Only the instances count: Bravo's Shooter does not, nor would a tag of Alpha outside the 3.
    only_generic = [evidence[0], evidence[2], tag("Bravo", "Shooter")]
    assert describe_evidence(only_generic, "en", "alpha", generic)[1] == "Shares Multiplayer, Singleplayer with Alpha"


def test_seeds_with_the_same_name_are_told_apart_by_appid():
    # The real graph has two games named Dark Matter (251410 and 345130).
    first = Evidence(path="tag", seed_appid="251410", seed_name="Dark Matter", bridge_id="action", bridge_name="Action")
    other = first.model_copy(update={"seed_appid": "345130", "bridge_id": "puzzle", "bridge_name": "Puzzle"})
    evidence = [first, other, first.model_copy(update={"bridge_id": "indie", "bridge_name": "Indie"})]
    assert describe_evidence(evidence, "en", "345130") == (
        [Reason(kind="game", label="Dark Matter"), Reason(kind="tag", label="Puzzle")],
        "Shares Puzzle with Dark Matter",
    )
    assert describe_evidence(evidence, "en")[1] == "Shares Action, Indie with Dark Matter"


def concept(name, weight, *holders):
    """A row of the concept table; holders are appids."""
    held = [{"appid": appid, "name": f"Seed {appid}"} for appid in holders]
    return {
        "concept": name,
        "weight": weight,
        "seed_appid": held[0]["appid"],
        "seed_name": held[0]["name"],
        "name": name.upper(),
        "tag_ids": [f"usertag:{name}"],
        "holders": held,
        "document_frequency": 10,
        "games": UCSD_GAMES,
    }


def tag_only(*concepts):
    """The row of a game that matched all the concepts, and the concept table."""
    row = tag_row("g", len(concepts), list(concepts), EVIDENCE_PER_PATH)
    return row, {item["concept"]: item for item in concepts}


def test_the_anchor_holds_the_largest_part_of_the_tag_score():
    # A concept's term is split equally among the seeds with the concept. Seed 1 has the strongest concept a and
    # half of b, but seed 2's half of b, c and d add up to more (5.0 against 3.5). d is not among the 3 evidence
    # instances and still counts: without it seed 1 is the anchor.
    concepts = [
        concept("a", 2.5, "1"),
        concept("b", 2.0, "1", "2"),
        concept("c", 2.0, "2"),
        concept("d", 2.0, "2"),
    ]
    row, table = tag_only(*concepts)
    assert tag_anchor(row, table) == "2"
    evidence = build_evidence("tag", row, table, "2")
    assert [(item.bridge_id, item.seed_appid, item.seed_name) for item in evidence] == [
        ("a", "1", "Seed 1"),
        ("b", "2", "Seed 2"),
        ("c", "2", "Seed 2"),
    ]
    assert [item.share for item in evidence] == [item.share for item in build_evidence("tag", row, table, None)]
    assert describe_evidence(evidence, "en", "2")[1] == "Shares B, C with Seed 2"
    assert tag_anchor(*tag_only(*concepts[:3])) == "1"


def test_anchor_ties_go_to_the_smaller_appid():
    # a and b weigh the same, so each seed holds half of the tag score; seed 30's concept comes first.
    row, table = tag_only(concept("a", 2.0, "30"), concept("b", 2.0, "20"))
    assert tag_anchor(row, table) == "20"


def test_anchor_parts_tie_to_score_decimals_and_appids_compare_as_strings():
    # Seed 20's part is larger only in the 15th decimal, so the parts tie; "102700" comes before "20".
    row, table = tag_only(concept("a", 2.0 + 1e-14, "20"), concept("b", 2.0, "102700"))
    assert row["matched"] == ["a", "b"]
    assert tag_anchor(row, table) == "102700"


def test_anchor_parts_that_differ_before_the_12th_decimal_do_not_tie():
    # Seed 20's part is larger by 1e-9, so it is the anchor although "102700" comes first as a string.
    row, table = tag_only(concept("a", 2.0 + 1e-9, "20"), concept("b", 2.0, "102700"))
    assert tag_anchor(row, table) == "20"


def test_without_an_instance_of_the_anchor_the_first_instance_names_the_seed():
    # Seed 2 holds five weaker concepts that add up to more than seed 1's three, which fill the evidence. Seed 1
    # is the only seed with a listed tag, so it is the anchor, unless all of its tags are generic: then every
    # seed is a candidate, seed 2 owns the most, and the reason names the first instance's seed instead.
    strong = [concept(name, 3.0, "1") for name in "abc"]
    weak = [concept(name, 2.0, "2") for name in "vwxyz"]
    row, table = tag_only(*strong, *weak)
    assert tag_anchor(row, table) == "1"
    generic = {"a", "b", "c"}
    assert tag_anchor(row, table, generic) == "2"
    evidence = build_evidence("tag", row, table, "2")
    assert {item.seed_appid for item in evidence} == {"1"}
    assert describe_evidence(evidence, "en", "2", generic)[1] == "Shares A, B, C with Seed 1"


def test_a_tag_instance_names_the_anchor_if_the_anchor_has_the_tag():
    # p8, tag path only. Mike(130) and India(90) both have Indie and Puzzle,
    # and the first seed with them is Mike: "130" comes before "90" as a string.
    items = {item.appid: item for item in recommend_along("tag", FakeGraphReader(), "p8", 10, "en")}
    # Delta(40) has only Indie and Puzzle: Mike and India own equal parts, and the tie goes to "130".
    assert items["40"].explanation == "Shares Indie, Puzzle with Mike"
    # Bravo(20) also has Action, which only India has, so India is the anchor and Indie and Puzzle name it.
    bravo = items["20"]
    assert [(item.bridge_id, item.seed_name) for item in bravo.evidence if item.path == "tag"] == [
        ("indie", "India"),
        ("puzzle", "India"),
        ("action", "India"),
    ]
    assert bravo.explanation == "Shares Indie, Puzzle, Action with India"
    assert [(reason.kind, reason.label) for reason in bravo.reasons] == [
        ("game", "India"),
        ("tag", "Indie"),
        ("tag", "Puzzle"),
        ("tag", "Action"),
    ]


def idf_concept(name, document_frequency, *holders):
    """A row of the concept table as TAG_CONCEPTS makes it on a graph of 9,192 games: weight(c) = number of
    holders · ln(N / df(c)). holders are appids."""
    held = sorted(holders)
    weight = len(held) * math.log(UCSD_GAMES / document_frequency)
    row = concept(name, weight, *held)
    return dict(row, name=name.replace("_", " ").title(), document_frequency=document_frequency)


def test_a_seed_with_only_a_widely_held_tag_is_not_the_anchor():
    # Multiplayer (on 1,328 games) is on seeds 10-50, Roguelike (150) and Pixel Graphics (300) only
    # on seed 70. Multiplayer has the largest term, but each of its five seeds owns a fifth of it.
    concepts = [
        idf_concept("multiplayer", 1328, "10", "20", "30", "40", "50"),
        idf_concept("roguelike", 150, "70"),
        idf_concept("pixel_graphics", 300, "70"),
    ]
    row, table = tag_only(*concepts)
    assert tag_anchor(row, table) == "70"
    evidence = build_evidence("tag", row, table, "70")
    assert [(item.bridge_id, item.seed_appid) for item in evidence] == [
        ("multiplayer", "10"),
        ("roguelike", "70"),
        ("pixel_graphics", "70"),
    ]
    generic = generic_tags(concepts)
    assert generic == {"multiplayer"}
    assert describe_evidence(evidence, "en", "70", generic)[1] == "Shares Roguelike, Pixel Graphics with Seed 70"


def test_the_anchor_is_a_seed_with_a_listed_tag_that_is_not_generic():
    # Seed 10 owns the most of the tag score through four tags on 900 games each, which are not
    # among the 3 listed instances; its only listed one is Multiplayer (generic, shared by five seeds). Seed 70
    # has Roguelike and Pixel Graphics, both listed. Among the seeds with a listed tag that is not generic,
    # seed 70 owns the most, so the reason names it and states its tags instead of only Multiplayer.
    concepts = [
        idf_concept("multiplayer", 1328, "10", "20", "30", "40", "50"),
        idf_concept("roguelike", 150, "70"),
        idf_concept("pixel_graphics", 300, "70"),
        *[idf_concept(f"niche_{index}", 900, "10") for index in range(4)],
    ]
    row, table = tag_only(*concepts)
    assert [match["concept"] for match in row["matches"]] == ["multiplayer", "roguelike", "pixel_graphics"]
    generic = generic_tags(concepts)
    assert generic == {"multiplayer"}
    assert tag_anchor(row, table) == "10"  # by its own part alone
    assert describe_evidence(build_evidence("tag", row, table, "10"), "en", "10", generic)[1] == (
        "Shares Multiplayer with Seed 10"
    )
    assert tag_anchor(row, table, generic) == "70"
    evidence = build_evidence("tag", row, table, "70")
    assert describe_evidence(evidence, "en", "70", generic)[1] == "Shares Roguelike, Pixel Graphics with Seed 70"
    # When every listed instance is generic, the seed with the largest part is the anchor again.
    row, table = tag_only(concepts[0], *concepts[3:])
    assert tag_anchor(row, table, {"multiplayer", "niche_0", "niche_1"}) == "10"


def test_recommendations_pass_the_generic_tags_to_the_anchor():
    # p4, tag path only. For India(90) the listed tags are Open World and RPG (generic in the fixture,
    # on 3 or more of its 22 games) and Strategy. Foxtrot owns the largest part but has only the generic two;
    # Hotel has Strategy, so the reason names Hotel and a tag that says something.
    items = {item.appid: item for item in recommend_along("tag", FakeGraphReader(), "p4", 10, "en")}
    assert items["90"].explanation == "Shares Strategy with Hotel"


@pytest.mark.parametrize("games,fewest", [(UCSD_GAMES, 1000), (100, 11), (len(GAMES), 3)])
def test_generic_tags_are_on_the_same_share_of_the_games_of_any_graph(games, fewest):
    # 1,000 of UCSD's 9,192 games, 11 of 100 (10.9), 3 of the fixture's 22 (2.4).
    rows = [
        dict(concept(f"on_{df}", 1.0, "1"), document_frequency=df, games=games) for df in (fewest - 1, fewest)
    ]
    assert generic_tags(rows) == {f"on_{fewest}"}


def test_the_fixture_has_generic_tags_too():
    # u1's tags on 3 or more of the 22 games; Simulation and Relaxing are on 2.
    assert {entry["concept"]: entry["document_frequency"] for entry in U1_CONCEPTS} == {
        "action": 6,
        "shooter": 3,
        "indie": 4,
        "puzzle": 4,
        "simulation": 2,
        "relaxing": 2,
    }
    assert generic_tags(U1_CONCEPTS) == {"action", "shooter", "indie", "puzzle"}


def test_generic_tags_stay_in_the_evidence(monkeypatch):
    # Generic means on 6 of the 22 games: only Action (the next tags are on 4).
    monkeypatch.setattr(player_module, "GENERIC_TAG_GAMES", 6)
    monkeypatch.setattr(player_module, "GENERIC_TAG_GRAPH_GAMES", len(GAMES))
    assert generic_tags(U1_CONCEPTS) == {"action"}
    recommended = recommend_along("tag", FakeGraphReader(), "u1", len(GAMES), "en", {"30"})
    items = {item.appid: item for item in recommended}
    # India(90) for u1: Golf shares two tags that are not generic, so Golf is the anchor. Action is listed but not said.
    assert items["90"].explanation == "Shares Relaxing, Simulation with Golf"
    assert [(item.bridge_id, item.seed_name) for item in items["90"].evidence if item.path == "tag"] == [
        ("action", "Alpha"),
        ("relaxing", "Golf"),
        ("simulation", "Golf"),
    ]
    # Kilo(110) has no other tag.
    assert [item.bridge_id for item in items["110"].evidence if item.path == "tag"] == ["action"]


@pytest.mark.parametrize(
    "seed_role,candidate_role,english,japanese",
    [
        ("developer", "developer", "Developed by Valve, the developer of Alpha", "『Alpha』の開発元 Valve が開発したゲーム"),
        ("publisher", "publisher", "Published by Valve, the publisher of Alpha", "『Alpha』の販売元 Valve が販売したゲーム"),
        ("developer", "publisher", "Published by Valve, the developer of Alpha", "『Alpha』の開発元 Valve が販売したゲーム"),
        ("publisher", "developer", "Developed by Valve, the publisher of Alpha", "『Alpha』の販売元 Valve が開発したゲーム"),
    ],
)
def test_studios_are_stated_with_their_roles(seed_role, candidate_role, english, japanese):
    evidence = [
        Evidence(
            path="studio",
            seed_appid="10",
            seed_name="Alpha",
            bridge_id="valve",
            bridge_name="Valve",
            count=2,
            seed_role=seed_role,
            candidate_role=candidate_role,
        )
    ]
    reasons, text = describe_evidence(evidence, "en")
    assert text == english
    assert [(reason.kind, reason.label) for reason in reasons] == [("game", "Alpha"), ("studio", "Valve")]
    assert describe_evidence(evidence, "ja")[1] == japanese


def test_co_play_states_the_exact_count_of_its_seed():
    peer = Evidence(path="peer", seed_appid="10", seed_name="Alpha", count=2, share=0.5)
    assert describe_evidence([peer], "en")[1] == "2 other players who played Alpha also played this game"
    assert describe_evidence([peer.model_copy(update={"count": 1})], "en")[1] == (
        "1 other player who played Alpha also played this game"
    )
    assert describe_evidence([peer], "ja")[1] == "『Alpha』を遊んだ他のプレイヤーのうち 2人が、このゲームも遊んでいます"


def test_counts_are_written_with_thousands_separators():
    peer = Evidence(path="peer", seed_appid="10", seed_name="Alpha", count=31390, share=0.5)
    assert describe_evidence([peer], "en")[1] == "31,390 other players who played Alpha also played this game"
    assert describe_evidence([peer], "ja")[1] == "『Alpha』を遊んだ他のプレイヤーのうち 31,390人が、このゲームも遊んでいます"
    popular = Evidence(path="popular", count=1234567, share=1.0)
    assert describe_evidence([popular], "en")[1] == "Played by 1,234,567 other players"
    assert describe_evidence([popular], "ja")[1] == "他のプレイヤー 1,234,567人が遊んでいるゲーム"


def test_popularity_states_the_count():
    popular = Evidence(path="popular", count=3, share=1.0)
    assert describe_evidence([popular], "en") == ([], "Played by 3 other players")
    assert describe_evidence([popular], "ja") == ([], "他のプレイヤー 3人が遊んでいるゲーム")


def test_api_returns_evidence_and_contributions():
    app.dependency_overrides[get_recommend_graph] = FakeGraphReader
    try:
        body = TestClient(app).post("/recommend", json={"player_id": "u1", "limit": 3, "lang": "ja"}).json()
    finally:
        app.dependency_overrides.clear()
    first = Recommendation(**body["recommendations"][0])
    assert first.evidence and len(first.contributions) == 1
    assert body["recommendations"][0]["evidence"][0].keys() == Evidence.model_fields.keys()

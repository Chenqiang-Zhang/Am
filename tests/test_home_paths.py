"""Home recommendations along a path the LLM picks (app/api/home_paths.py)."""

import json
import math
import threading
from dataclasses import replace

import pytest

from app.api import home_paths
from app.api.home_paths import STANDOUT_WORDS, PathChooser, Plan, choice_schema, choose_plan, describe_player
from app.api.home_paths import offered, read_choice, read_player, recommend_home
from tests.fake_graph import GAMES, FakeGraphReader
from tests.test_chat_interfaces import make_client

WORDS = {"games": [3, 1], "taste_ja": "のんびり遊ぶのが好き", "taste_en": "Likes a slow pace"}
PLAYED = {"10", "20", "30", "70"}  # by u1
# More praise than the shared graph has: Alpha and Charlie, which u1 played, and three other games.
REVIEWS = [
    (f"x{index}", "p5", appid, "", recommended, 0, "2016-01-01", aspects)
    for index, (appid, recommended, aspects) in enumerate(
        [("30", True, ["story"]), ("40", True, ["gameplay"]), ("50", True, ["gameplay", "graphics"]), ("80", False, ["story"])]
    )
]


def fake(**options):
    return FakeGraphReader(reviews=REVIEWS, **options)


def answer(walk="peer", **conditions):
    return {**WORDS, "walk": walk, "same_studio": False, "tags": [], "aspects": [], **conditions}


def player_of(player_id="u1", hidden=(), reader=None):
    return read_player(reader or fake(), player_id, frozenset(hidden))


def number(player, concept):
    return [row["concept"] for row in player.special_concepts()].index(concept) + 1


def with_tag(player, played_with_it, games_with_it):
    """The player with one tag, which so many of the played games and of 1,000 games have."""
    concept = next(row for row in player_of().concepts if row["concept"] == "simulation")
    counts = {"holders": player.appids[:played_with_it], "document_frequency": games_with_it, "games": 1000}
    return replace(player, concepts=[{**concept, **counts}])


def home(plan, limit=5, lang="en", player_id="u1", hidden=(), reader=None):
    return recommend_home(reader or fake(), lambda player: plan, player_id, limit, lang, frozenset(hidden))


def concepts_of(appid):
    return FakeGraphReader().concepts(appid)


# ---- the choice ----


def test_a_walk_alone_is_a_candidate_path_and_conditions_make_a_new_one():
    _, path = home(read_choice(answer("tag"), player_of()))
    assert (path.source, path.walk, path.conditions) == ("candidate", "tag", [])
    player = player_of()
    plan = read_choice(answer(tags=[number(player, "simulation")]), player)
    _, path = home(plan)
    assert (plan.tags, path.source, path.conditions) == (("simulation",), "composed", ["Any of the tags Simulation"])
    assert path.taste == "Likes a slow pace" and path.grounds == ["Charlie", "Alpha"]


@pytest.mark.parametrize("given", [{}, None, [], {"walk": "fly"}, WORDS, "peer"])
def test_an_answer_that_is_no_path_means_co_play(given):
    plan = read_choice(given, player_of())
    assert plan == Plan() and not plan.chosen
    assert home(plan)[1].source == "default"


def test_numbers_that_are_not_in_the_lists_are_dropped():
    player = player_of()
    plan = read_choice(answer(games=[2, 9, 2], tags=[1, 1, 0, -1, 999, True, "2"], aspects=[99]), player)
    assert plan.grounds == ("20",)
    assert plan.tags == (player.special_concepts()[0]["concept"],) and plan.aspects == ()


def test_tags_that_many_games_have_are_shown_but_make_no_condition():
    player = player_of()
    special = {concept["concept"] for concept in player.special_concepts()}
    assert special == {"relaxing", "simulation"} and len(player.concepts) > len(special)
    text = describe_player(player)
    assert "1. Relaxing" in text and "多くのゲームが持つタグ: Action、" in text
    assert set(offered(player)[0]) == special


@pytest.mark.parametrize(
    ("played_with_it", "games_with_it", "stands_out"), [(4, 100, True), (2, 100, True), (1, 10, False), (4, 110, False)]
)
def test_only_a_player_with_a_tag_that_stands_out_is_read_by_the_shares(played_with_it, games_with_it, stands_out):
    """Half of the four played games have to have the tag, and few of the 1,000 games."""
    player = with_tag(player_of(), played_with_it, games_with_it)
    assert len(player.games) == 4 and player.has_standout_tag() == stands_out
    asked = []
    choose_plan(lambda messages, schema: asked.append([message["content"] for message in messages]) or {}, player)
    (prompt, text), = asked
    assert [words in prompt for words in STANDOUT_WORDS.values()] == [stands_out] * len(STANDOUT_WORDS)
    if games_with_it <= 100:  # else the tag is generic and shown without numbers
        own = f"ゲームの{played_with_it * 25}%" if stands_out else f"{played_with_it}本"
        assert f"1. Simulation（遊んだ{own}、全ゲームの{games_with_it / 10:.0f}%）" in text


def test_a_player_with_few_games_has_no_tag_that_stands_out():
    player = with_tag(player_of(hidden=["70"]), 3, 1)
    assert len(player.games) == 3 and not player.has_standout_tag()


def test_a_studio_condition_leaves_out_the_tags_and_says_nothing_on_the_studio_walk():
    player = player_of()
    plan = read_choice(answer(same_studio=True, tags=[1, 2]), player)
    assert plan.same_studio and plan.tags == ()
    plan = read_choice(answer("studio", same_studio=True, tags=[1]), player)
    assert not plan.same_studio and plan.tags


def test_a_player_with_few_games_gets_no_conditions():
    player = player_of(hidden=["70"])
    assert len(player.games) == 3
    asked = []
    choose_plan(lambda messages, schema: asked.append((messages, schema)) or {}, player)
    (messages, schema), = asked
    assert not {"tags", "same_studio", "aspects"} & set(schema["properties"])
    assert "same_studio" not in messages[0]["content"]
    assert not read_choice(answer(tags=[1], same_studio=True, aspects=[1]), player).conditions


def test_the_schema_only_allows_what_is_on_the_lists():
    schema = choice_schema(2, 3, 0, True)["properties"]
    assert schema["games"]["items"]["enum"] == [1, 2]
    assert schema["tags"]["items"]["enum"] == [1, 2, 3] and "aspects" not in schema
    assert schema["walk"]["enum"] == ["peer", "tag", "studio", "review"]
    assert not {"games", "tags", "same_studio"} & set(choice_schema(1, 0, 0, False)["properties"])


def test_the_only_game_is_what_the_taste_was_read_from():
    player = player_of(hidden=["10", "20", "30"])
    assert read_choice({"walk": "peer", "taste_ja": "", "taste_en": " "}, player).grounds == ("70",)
    assert home(read_choice({"walk": "peer", "taste_en": " "}, player), hidden=["10", "20", "30"])[1].taste is None


def test_the_llm_is_shown_the_visible_games_only_and_no_id():
    text = describe_player(player_of(hidden=["30"]))
    assert "Alpha（100時間）" in text and "全部で3本" in text
    assert "Charlie" not in text and "RPG" not in text and "u1" not in text


def test_co_play_when_the_llm_cannot_be_reached():
    def unreachable(messages, schema):
        raise TimeoutError

    assert choose_plan(unreachable, player_of()) == Plan()


def test_the_choice_is_kept_for_a_while_unless_it_failed():
    answers, now = [{}, answer(), answer("tag")], [0.0]
    chooser = PathChooser(lambda messages, schema: answers.pop(0), seconds=10, clock=lambda: now[0])
    player = player_of()
    assert not chooser(player).chosen
    assert chooser(player).walk == "peer" and chooser(player).walk == "peer" and len(answers) == 1
    now[0] = 11.0
    assert chooser(player).walk == "tag"
    answers.append(answer("studio"))
    assert chooser(player_of(hidden=["70"])).walk == "studio"  # other visible games, another choice


def test_one_player_is_asked_about_once_and_nobody_waits_for_another():
    asked, slow_started, let_go = [], threading.Event(), threading.Event()

    def complete(messages, schema):
        asked.append(messages[1]["content"])
        if "Golf" in messages[1]["content"]:  # the player with every game takes long
            slow_started.set()
            assert let_go.wait(5)
        return answer()

    chooser, plans = PathChooser(complete), []
    slow = [threading.Thread(target=lambda: plans.append(chooser(player_of()))) for _ in range(2)]
    slow[0].start()
    assert slow_started.wait(5)
    slow[1].start()
    assert chooser(player_of(hidden=["70"])).chosen  # answered while the other is still being asked
    let_go.set()
    for thread in slow:
        thread.join(5)
    assert len(plans) == 2 and plans[0] == plans[1] and len(asked) == 2


def test_an_error_while_choosing_leaves_nobody_waiting():
    def broken(messages, schema):
        raise RuntimeError

    chooser = PathChooser(broken)
    with pytest.raises(RuntimeError):
        chooser(player_of())
    assert not chooser.kept


# ---- along the path ----


@pytest.mark.parametrize("walk", ["peer", "tag", "studio", "review"])
@pytest.mark.parametrize("lang", ["ja", "en"])
def test_every_walk_recommends_unplayed_games_with_a_reason(walk, lang):
    recommendations, path = home(Plan(walk=walk, chosen=True), limit=len(GAMES), lang=lang)
    appids = [item.appid for item in recommendations]
    assert len(set(appids)) == len(appids) == len(GAMES) - len(PLAYED) and not PLAYED & set(appids)
    assert 0 < path.on_path <= len(appids)
    for item in recommendations[: path.on_path]:
        assert item.evidence[0].path == walk and item.explanation and item.contributions == {walk: item.score}
        assert sum(e.share for e in item.evidence) <= 1 + 1e-9
    scores = [item.score for item in recommendations]
    assert scores == sorted(scores, reverse=True) and scores[0] == 1
    assert all(item.evidence[0].path == "popular" for item in recommendations if item.score == 0)


def test_the_walk_ranks_as_the_same_path_of_the_weighted_recommender():
    from app.api.static_recommend import recommend_games

    for walk in ("peer", "tag", "studio"):
        ours, path = home(Plan(walk=walk, chosen=True), limit=len(GAMES))
        theirs = recommend_games(FakeGraphReader(), "u1", path.on_path, "en", weights={walk: 1.0})
        assert [item.appid for item in ours[: path.on_path]] == [item.appid for item in theirs]
        assert [item.explanation for item in ours[: path.on_path]] == [item.explanation for item in theirs]


def test_games_on_the_path_meet_the_conditions_and_the_walk_fills_the_rest():
    plan = Plan(tags=("shooter",), chosen=True)
    recommendations, path = home(plan, limit=len(GAMES))
    on, off = recommendations[: path.on_path], recommendations[path.on_path :]
    walk = [item.appid for item in home(Plan(chosen=True), limit=len(GAMES))[0] if item.score > 0]
    assert on and all("shooter" in concepts_of(item.appid) for item in on)
    assert [item.appid for item in on] == [appid for appid in walk if "shooter" in concepts_of(appid)]
    assert all(item.explanation.endswith(". Tags you like: Shooter") for item in on)
    assert not any("Tags you like" in item.explanation for item in off)
    assert [item.appid for item in off if item.score > 0] == [appid for appid in walk if "shooter" not in concepts_of(appid)]


def test_conditions_only_reach_the_best_games_of_the_walk(monkeypatch):
    plan, walk = Plan(tags=("shooter",), chosen=True), [item.appid for item in home(Plan(chosen=True), limit=7)[0]]
    meets = ["shooter" in concepts_of(appid) for appid in walk]
    reach = max(i for i, meet in enumerate(meets) if meet)  # the last one that meets it is just out of reach
    monkeypatch.setattr(home_paths, "CONDITION_REACH", reach)
    recommendations, path = home(plan, limit=7)
    first = [appid for appid in walk[:reach] if "shooter" in concepts_of(appid)]
    assert path.on_path == len(first) == sum(meets) - 1
    assert [item.appid for item in recommendations] == first + [appid for appid in walk if appid not in first]


@pytest.mark.parametrize("walk", ["peer", "tag", "studio", "review"])
@pytest.mark.parametrize("lang", ["ja", "en"])
def test_the_explanation_counts_what_is_in_the_list(walk, lang):
    recommendations, path = home(Plan(walk=walk, tags=("action",), chosen=True), limit=len(GAMES), lang=lang)
    popular = sum(item.evidence[0].path == "popular" for item in recommendations)
    assert 0 < path.on_path < len(recommendations) - popular
    first, last = (f"{path.on_path}本を先に", f"最後の{popular}本は") if lang == "ja" else (f"the {path.on_path} that", f"The last {popular} are")
    assert ("「アクション」" if lang == "ja" else "Action") in path.explanation and first in path.explanation and last in path.explanation
    short = home(Plan(walk=walk, tags=("action",), chosen=True), limit=1, lang=lang)[1].explanation
    assert "残り" not in short and "rest" not in short and last.split()[0] not in short


def test_the_explanation_says_when_no_game_meets_the_conditions(monkeypatch):
    monkeypatch.setattr(home_paths, "CONDITION_REACH", 1)
    walk = home(Plan(chosen=True), limit=3)[0]
    missing = next(c for c in ("puzzle", "shooter", "relaxing") if c not in concepts_of(walk[0].appid))
    recommendations, path = home(Plan(tags=(missing,), chosen=True), limit=3)
    assert path.on_path == 0 and path.explanation.startswith("None of the top 1 ")
    assert [item.appid for item in recommendations] == [item.appid for item in walk]


def test_names_are_shown_without_html_codes():
    class Coded(FakeGraphReader):
        def played_games(self, *args):
            return [{**game, "name": f"{game['name']} &amp; Co"} for game in super().played_games(*args)]

    plan = Plan(walk="review", grounds=("10",), chosen=True)
    recommendations, path = home(plan, reader=Coded(reviews=REVIEWS))
    assert path.grounds == ["Alpha & Co"] and "Alpha & Co" in str(recommendations)
    assert "&amp;" not in path.model_dump_json() + str(recommendations) + describe_player(player_of(reader=Coded()))


def test_any_tag_of_the_group_is_enough():
    recommendations, path = home(Plan(tags=("shooter", "puzzle"), chosen=True), limit=len(GAMES))
    found = [concepts_of(item.appid) & {"shooter", "puzzle"} for item in recommendations[: path.on_path]]
    assert all(found) and set().union(*found) == {"shooter", "puzzle"}


def test_a_studio_condition_keeps_games_of_known_studios():
    recommendations, path = home(Plan(same_studio=True, chosen=True), limit=len(GAMES), lang="ja")
    reader = FakeGraphReader()
    known = {edge[0] for appid in PLAYED for edge in reader.studio_edges(appid)}
    on = recommendations[: path.on_path]
    assert on and all(known & {edge[0] for edge in reader.studio_edges(item.appid)} for item in on)
    assert all("と同じ" in item.explanation and item.evidence[-1].path == "studio" for item in on)


def test_a_review_condition_keeps_games_praised_for_it():
    plan = read_choice(answer(aspects=[1]), player_of())
    assert plan.aspects == ("gameplay",)  # p1 praises Alpha for it
    recommendations, path = home(plan, limit=len(GAMES))
    assert {item.appid for item in recommendations[: path.on_path]} == {"40", "50"}
    assert all(item.explanation.endswith(". Reviews praise its gameplay") for item in recommendations[: path.on_path])


def test_the_review_walk_names_what_the_games_are_both_praised_for():
    recommendations, path = home(Plan(walk="review", chosen=True))
    # Five games are praised: two for their story, three for their gameplay. 60 and 50 are praised for two things.
    story, gameplay = math.log(5 / 2) / math.sqrt(2), math.log(5 / 3)
    expected = [("60", 1.0), ("40", gameplay / story), ("50", gameplay / math.sqrt(2) / story)]
    assert [item.appid for item in recommendations[: path.on_path]] == [appid for appid, _ in expected]
    assert [item.score for item in recommendations[: path.on_path]] == pytest.approx([score for _, score in expected])
    assert recommendations[0].explanation == "Reviews praise its story, as they do for Charlie"
    assert recommendations[1].evidence[0].model_dump(exclude_none=True) == {
        "path": "review", "seed_appid": "10", "seed_name": "Alpha", "bridge_id": "gameplay", "bridge_name": "gameplay",
        "count": 1, "share": 1.0,
    }


def test_the_players_own_reviews_do_not_count():
    praised = {(row["appid"], row["aspect"]) for row in player_of(reader=FakeGraphReader()).praise}
    assert praised == {("10", "gameplay"), ("60", "story"), ("60", "content_volume")}  # not multiplayer, characters


@pytest.mark.parametrize("walk", ["peer", "tag", "studio", "review"])
def test_a_hidden_game_is_treated_as_if_it_had_not_been_played(walk):
    """The evaluation hides a game: nothing may differ from a graph without that PLAYED edge."""
    reader = fake()
    without = fake(plays=[play for play in reader.plays if play[:2] != ("u1", "20")])
    plan = Plan(walk=walk, tags=("action", "shooter"), chosen=True)
    hidden, deleted = home(plan, len(GAMES), hidden=["20"], reader=reader), home(plan, len(GAMES), reader=without)
    assert hidden == deleted and "20" in [item.appid for item in hidden[0]]
    assert describe_player(player_of(hidden=["20"])) == describe_player(player_of(reader=without))


def test_the_order_of_the_rows_does_not_matter():
    for walk in home_paths.WALKS:
        plan = Plan(walk=walk, tags=("action",), chosen=True)
        assert home(plan, len(GAMES)) == home(plan, len(GAMES), reader=fake(shuffle_seed=3))


def test_without_visible_games_the_list_is_the_popular_games_and_there_is_no_path():
    def never(player):
        raise AssertionError("the LLM is not asked")

    recommendations, path = recommend_home(FakeGraphReader(), never, "u1", 3, "en", frozenset(PLAYED))
    assert path is None and len(recommendations) == 3
    assert all(item.evidence[0].path == "popular" for item in recommendations)


# ---- the endpoint ----


def test_the_endpoint_returns_the_path_and_keeps_the_weighted_method():
    from app.api.main import app

    client = make_client(FakeGraphReader(), path=answer(tags=[1]))
    try:
        body = client.post("/recommend", json={"player_id": "u1", "limit": 5, "lang": "ja"}).json()
        assert body["path"]["source"] == "composed" and body["path"]["taste"] == "のんびり遊ぶのが好き"
        assert body["path"]["grounds"] == ["Charlie", "Alpha"] and "」のタグを持つ" in body["path"]["explanation"]
        assert body["path"]["steps"][0] == "遊んだゲーム" and "PLAYED" in body["path"]["pattern"]
        weighted = client.post("/recommend", json={"player_id": "u1", "limit": 5, "method": "weighted"}).json()
        assert weighted["path"] is None and len(weighted["recommendations"]) == 5
        anonymous = client.post("/recommend", json={"player_id": None, "limit": 3}).json()
        assert anonymous["path"] is None
        json.dumps(body)
    finally:
        app.dependency_overrides.clear()

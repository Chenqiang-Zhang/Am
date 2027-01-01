"""The static recommender (POST /recommend): games for a player's history, without a conversation.

1. read_player.py: what the graph knows about the player.
2. choose_path.py: the LLM picks the path of the graph to search along.
3. search_games.py: the games along the path, in order.
4. explain_games.py and screen_view.py: each game's reason and card, and the path in words.

Nothing is weighted against anything else and nothing is trained. A player without history gets popular games.
"""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import Any

from app.api.graph_queries import RecommendGraphReader
from app.api.schemas import GraphPath, Lang, Recommendation
from app.api.static_recommend.choose_path import DEFAULT_WALK, PathChooser, Plan
from app.api.static_recommend.explain_games import POPULAR_EXPLANATION, ReasonWriter
from app.api.static_recommend.read_player import Player, read_player
from app.api.static_recommend.screen_view import build_recommendation, describe_path, plain
from app.api.static_recommend.search_games import follow, walk_rows
from utils.llm import DEFAULT_LLM_MODEL, complete_json

# The LLM that picks the path. Past the timeout the path is co-play.
PATH_MODEL = os.environ.get("STATIC_PATH_MODEL") or DEFAULT_LLM_MODEL
PATH_TIMEOUT = float(os.environ.get("STATIC_PATH_TIMEOUT", "45"))
PATH_MAX_TOKENS = 512  # an answer takes about 200


def _path_complete(messages: list[dict], schema: dict) -> dict:
    return complete_json(messages, schema, model=PATH_MODEL, timeout=PATH_TIMEOUT, max_tokens=PATH_MAX_TOKENS)


@cache
def get_path_chooser() -> PathChooser:
    return PathChooser(_path_complete)


def popular_recommendations(reader: RecommendGraphReader, limit: int, lang: Lang) -> list[Recommendation]:
    recommendations = []
    for game in reader.popular_games(limit):
        recommendations.append(
            build_recommendation(game, float(game["played_count"]), [], POPULAR_EXPLANATION[lang])
        )
    return recommendations


def choose_and_walk(
    reader: RecommendGraphReader, choose: Callable[[Player], Plan], player: Player
) -> tuple[Plan, dict[str, dict[str, Any]]]:
    """The player's path and the rows of its walk. The default walk is read while the LLM is thinking: it is what the
    LLM nearly always picks, and both take seconds."""
    if not player.games:
        return Plan(), {}
    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(walk_rows, reader, player, DEFAULT_WALK)
        plan = choose(player)
        return plan, ahead.result() if plan.walk == DEFAULT_WALK else walk_rows(reader, player, plan.walk)


def recommend_static(
    reader: RecommendGraphReader,
    choose: Callable[[Player], Plan],
    player_id: str,
    limit: int,
    lang: Lang,
    hidden_appids: frozenset[str] = frozenset(),
) -> tuple[list[Recommendation], GraphPath | None]:
    """The recommendations and the path they were searched along; (popular games, None) without visible games."""
    player = read_player(reader, player_id, hidden_appids)
    plan, rows = choose_and_walk(reader, choose, player)
    found, conditions = follow(reader, player, plan, limit, rows)
    games = {game["appid"]: game for game in reader.games_by_appids([item.appid for item in found])}
    writer = ReasonWriter(player, plan, rows, conditions, lang)
    recommendations = []
    for item in found:
        reasons, explanation, evidence = writer.write(item)
        contributions = {plan.walk: item.score} if item.source != "popular" else {}
        recommendations.append(
            build_recommendation(
                games[item.appid], item.score, reasons, explanation, evidence=evidence, contributions=contributions
            )
        )
    recommendations = [plain(item) for item in recommendations]
    if not player.games:
        return recommendations, None
    return recommendations, plain(describe_path(player, plan, found, len(rows), lang))

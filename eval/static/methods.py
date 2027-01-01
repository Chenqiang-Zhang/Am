from collections import defaultdict
from typing import Callable

import numpy as np

from app.api.graph_queries import get_recommend_graph
from app.api.static_recommend.engine import get_path_chooser, recommend_static

PlayRecord = tuple[str, str, float]
RankGames = Callable[[str, int, set[str]], list[str]]


def group_appids_by_player(play_records: list[PlayRecord]) -> dict[str, set[str]]:
    appids_by_player: dict[str, set[str]] = defaultdict(set)
    for player_id, appid, _ in play_records:
        appids_by_player[player_id].add(appid)
    return appids_by_player


def rank_by_popularity(play_records: list[PlayRecord]) -> RankGames:
    appids_by_player = group_appids_by_player(play_records)
    player_counts: dict[str, int] = defaultdict(int)
    for _, appid, _ in play_records:
        player_counts[appid] += 1

    def rank(player_id: str, top_k: int, hidden_appids: set[str]) -> list[str]:
        own_appids = appids_by_player[player_id]
        visible_appids = own_appids - hidden_appids
        counts_without_player: dict[str, int] = {}
        for appid, count in player_counts.items():
            if appid in own_appids:
                count -= 1
            counts_without_player[appid] = count
        appids_by_popularity = sorted(
            counts_without_player, key=lambda appid: counts_without_player[appid], reverse=True
        )
        return [appid for appid in appids_by_popularity if appid not in visible_appids][:top_k]

    return rank


def rank_by_item_knn(play_records: list[PlayRecord]) -> RankGames:
    appids_by_player = group_appids_by_player(play_records)
    player_ids = sorted(appids_by_player)
    appids = sorted({appid for _, appid, _ in play_records})
    player_row = {player_id: row for row, player_id in enumerate(player_ids)}
    appid_column = {appid: column for column, appid in enumerate(appids)}

    played_matrix = np.zeros((len(player_ids), len(appids)), dtype=np.float32)
    for player_id, appid, _ in play_records:
        played_matrix[player_row[player_id], appid_column[appid]] = 1.0
    co_play_counts = played_matrix.T @ played_matrix
    play_counts = np.diag(co_play_counts).copy()

    def rank(player_id: str, top_k: int, hidden_appids: set[str]) -> list[str]:
        own_vector = played_matrix[player_row[player_id]]
        visible_appids = appids_by_player[player_id] - hidden_appids
        visible_columns = [appid_column[appid] for appid in visible_appids]
        norms = np.sqrt(play_counts - own_vector)
        rows = co_play_counts[visible_columns] - np.outer(own_vector[visible_columns], own_vector)
        similarity = rows / np.maximum(np.outer(norms[visible_columns], norms), 1e-9)
        scores = similarity.sum(axis=0)
        scores[visible_columns] = -np.inf
        return [appids[column] for column in np.argsort(-scores)[:top_k]]

    return rank


def rank_by_graph() -> RankGames:
    def rank(player_id: str, top_k: int, hidden_appids: set[str]) -> list[str]:
        recommendations, _ = recommend_static(
            get_recommend_graph(), get_path_chooser(), player_id, top_k, "ja", frozenset(hidden_appids)
        )
        return [recommendation.appid for recommendation in recommendations]

    return rank

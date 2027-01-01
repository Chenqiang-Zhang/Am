from app.api.static_recommend.choose_path import WALKS, Plan
from app.api.static_recommend.engine import recommend_static
from app.api.static_recommend.read_player import read_player
from app.api.static_recommend.search_games import walk_rows


def rows_of_walks(reader, player_id, hidden=()):
    player = read_player(reader, player_id, frozenset(hidden))
    rows = {}
    for walk in WALKS:
        rows[walk] = {}
        if player.games:
            rows[walk] = walk_rows(reader, player, walk)
    return rows


def recommend_along(walk, reader, player_id, limit, lang, hidden=()):
    recommendations, _ = recommend_static(
        reader, lambda player: Plan(walk=walk, chosen=True), player_id, limit, lang, frozenset(hidden)
    )
    return recommendations

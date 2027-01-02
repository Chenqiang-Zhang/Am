from utils.graph_reader import TAG_MAX_RANK, GraphReader

POPULAR_GAMES = 100
MIN_PLAYERS_PER_GAME = 5


def load_play_records(reader: GraphReader) -> list[tuple[str, str, float]]:
    rows = reader.query(
        "MATCH (p:Player)-[pl:PLAYED]->(g:Game) RETURN p.player_id AS player_id, g.appid AS appid, pl.hours AS hours"
    )
    return [(row["player_id"], row["appid"], row["hours"]) for row in rows]


def load_tag_ids_by_game(reader: GraphReader) -> dict[str, set[str]]:
    rows = reader.query(
        "MATCH (g:Game) RETURN g.appid AS appid, "
        "[(g)-[ht:HAS_TAG]->(t:Tag) WHERE ht.rank IS NULL OR ht.rank <= $max_rank | t.tag_id] AS tags",
        max_rank=TAG_MAX_RANK,
    )
    return {row["appid"]: set(row["tags"]) for row in rows}

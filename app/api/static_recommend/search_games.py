"""The games along the path: the walk's queries, the conditions on them, and the order.

Every game the player has not played is scored along the walk, each played game counting the same and every
count leaving the player out:

- peer:    Σ_s co(s, g) / sqrt(deg(s) · deg(g))             co(s, g): other players who played both
- tag:     Σ_c pref(c) · ln(N / df(c)) / sqrt(#tags of g)   a genre and a user tag with the same name are one tag;
                                                            feature tags are left out
- studio:  Σ_s role / ln(2 + titles of the studio)          each game once; developer 1.0, publisher 0.5
- review:  the tag formula on the aspects reviews praise

The conditions pick among the CONDITION_REACH best games of the walk: those that meet them come first, the others
follow in the walk's order, then popular games fill the list.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from app.api.graph_queries import Praise, RecommendGraphReader, tag_term
from app.api.schemas import GraphWalk
from app.api.static_recommend.choose_path import Plan
from app.api.static_recommend.read_player import Player

EVIDENCE_PER_PATH = 3
STUDIO_ROLE_WEIGHTS = {"developer": 1.0, "publisher": 0.5}
# Conditions pick among this many of the walk's best games. On 1,000 validation players, the three strongest tags
# that are not generic changed 2.4 of the first ten games of co-play at the same hit rate (0.282, 0.284 without);
# without a limit they changed 3.0 and the hit rate fell to 0.270.
CONDITION_REACH = 20


def ordered_sum(values: Iterable[float]) -> float:
    """Add from left to right. From Python 3.12 on, sum() of floats compensates rounding and can differ in the
    last bit from 3.11 (the API image), so totals are added in a plain loop to be the same on every version."""
    total = 0.0
    for value in values:
        total += value
    return total


def walk_rows(reader: RecommendGraphReader, player: Player, walk: GraphWalk) -> dict[str, dict[str, Any]]:
    """appid -> row of every game the walk leads to: its score and the strongest path instances behind it."""
    played = player.appids
    if walk == "peer":
        rows: list[Any] = reader.co_play_scores(player.player_id, played, played, EVIDENCE_PER_PATH)
    elif walk == "tag":
        rows = reader.tag_concept_scores(player.concepts, played, EVIDENCE_PER_PATH)
    elif walk == "studio":
        rows = reader.studio_scores(
            played, played, STUDIO_ROLE_WEIGHTS["developer"], STUDIO_ROLE_WEIGHTS["publisher"], EVIDENCE_PER_PATH
        )
    else:
        rows = praise_scores(player)
    return {row["appid"]: dict(row) for row in rows if row["score"] > 0}


def praise_scores(player: Player) -> list[dict[str, Any]]:
    """score(g) = Σ_{a praised in g} n(a) · ln(P / df(a)) / sqrt(number of aspects praised in g), with n(a) the
    player's games praised for a, df(a) the games praised for a and P the games praised for anything: the formula
    of the tag path."""
    own = set(player.appids)
    by_game: dict[str, dict[str, Praise]] = {}
    for row in player.praise:
        by_game.setdefault(row["appid"], {})[row["aspect"]] = row
    frequency: dict[str, int] = {}
    for praised in by_game.values():
        for aspect in praised:
            frequency[aspect] = frequency.get(aspect, 0) + 1
    names = {game["appid"]: game["name"] for game in player.games}
    seeds_by_aspect: dict[str, list[str]] = {}
    for appid in player.appids:
        for aspect in by_game.get(appid, {}):
            seeds_by_aspect.setdefault(aspect, []).append(appid)
    weights = {a: len(seeds) * math.log(len(by_game) / frequency[a]) for a, seeds in seeds_by_aspect.items()}
    rows = []
    for appid, praised in by_game.items():
        if appid in own:
            continue
        shared = sorted((a for a in praised if weights.get(a, 0) > 0), key=lambda a: (-weights[a], a))
        if not shared:
            continue
        terms = {aspect: tag_term(weights[aspect], len(praised)) for aspect in shared}
        points = [
            {
                "aspect": aspect,
                "name": praised[aspect]["name"],
                "name_ja": praised[aspect]["name_ja"],
                "reviews": praised[aspect]["reviews"],
                "seed_appid": seeds_by_aspect[aspect][0],
                "seed_name": names[seeds_by_aspect[aspect][0]],
                "term": terms[aspect],
            }
            for aspect in shared
        ]
        rows.append({"appid": appid, "score": ordered_sum(terms.values()), "points": points})
    return sorted(rows, key=lambda row: (-row["score"], row["appid"]))


@dataclass(frozen=True)
class Condition:
    """What one condition of a path let through: appid -> the path instances that show the game meets it."""

    kind: GraphWalk
    rows: dict[str, dict[str, Any]]


def condition_rows(reader: RecommendGraphReader, player: Player, plan: Plan) -> list[Condition]:
    conditions = []
    if plan.tags:
        group = [concept for concept in player.concepts if concept["concept"] in plan.tags]
        rows = reader.tag_concept_scores(group, player.appids, EVIDENCE_PER_PATH)
        conditions.append(Condition("tag", {row["appid"]: dict(row) for row in rows}))
    if plan.same_studio:
        conditions.append(Condition("studio", walk_rows(reader, player, "studio")))
    if plan.aspects:
        rows_by_game = {}
        for row in player.praise:
            if row["aspect"] in plan.aspects:
                rows_by_game.setdefault(row["appid"], {"points": []})["points"].append(row)
        conditions.append(Condition("review", rows_by_game))
    return conditions


@dataclass(frozen=True)
class Found:
    appid: str
    score: float  # relative to the best game of the walk; 0 for a game popularity filled in
    source: str  # "path", "walk" (does not meet the conditions, or is beyond their reach) or "popular"
    players: int = 0  # of a game popularity filled in


def follow(
    reader: RecommendGraphReader, player: Player, plan: Plan, limit: int, rows: dict[str, dict[str, Any]]
) -> tuple[list[Found], list[Condition]]:
    """The games along the path, best first, filled up to the limit, and the conditions. `rows`: the walk's."""
    conditions = condition_rows(reader, player, plan)
    best = max((row["score"] for row in rows.values()), default=0.0)
    ranked = sorted(rows, key=lambda appid: (-round(rows[appid]["score"] / best, 12), appid))
    within = ranked[:CONDITION_REACH] if conditions else ranked
    on_path = [appid for appid in within if all(appid in condition.rows for condition in conditions)][:limit]
    found = [Found(appid, rows[appid]["score"] / best, "path") for appid in on_path]
    taken = set(on_path)
    rest = [appid for appid in ranked if appid not in taken][: limit - len(found)]
    found += [Found(appid, rows[appid]["score"] / best, "walk") for appid in rest]
    if len(found) < limit:
        taken |= set(rest)
        popular = [row for row in reader.game_popularity(player.player_id, player.appids) if row["appid"] not in taken]
        popular.sort(key=lambda row: (-row["players"], row["appid"]))
        found += [Found(row["appid"], 0.0, "popular", row["players"]) for row in popular[: limit - len(found)]]
    return found, conditions

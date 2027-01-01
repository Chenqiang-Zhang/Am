"""Read-only graph templates of the conversational recommender (GraphRetriever).

Conditions: A game passes only if it has every included attribute, none of the excluded ones, a known
price within max_price and above min_price, and is not an anchor, a shown game or a rejected game.
Relations to the anchors, among the games that meet the conditions:
  - same_developer: anchor -DEVELOPED_BY-> studio <-DEVELOPED_BY- game. Only games sharing a developer pass.
  - co_played: players who played an anchor for at least CO_PLAY_MIN_HOURS, and the other games they played,
    ranked by lift with a pseudo-count so that neither popular games nor tiny ones dominate.
Similarity to the anchors (relation "similar"), among the same games: Each tag group and developer a game
shares with an anchor adds its IDF over all games, so a rare shared tag or a shared developer counts more
than a common one. Feature-only tag groups (Steam services such as anti-cheat, Workshop or achievements) do
not count: they say nothing about what a game is like, rare ones would score high, and the questions
leave them out too.

Tier mode (GraphRetriever(tier=True)): the state's tentative keys, read from free text and possibly wrong, do not
filter. Only the games meeting the most tentative keys any game meets are returned (filling one list with near misses
if they are fewer), so the questioner's pool is what the hard filter would give whenever some game meets them all. A
shared developer counts as one more key when the same_developer relation is tentative.

Tags count only through HAS_TAG edges with no rank (genres and features) or a rank within TAG_MAX_RANK (user
tags), the same edges GAME_COLUMNS shows and the questioner asks about.
"""

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

from utils.graph_reader import TAG_MAX_RANK, GraphReader

from app.api.dialogue_recommend.conversation_state import Candidate, ChatEvidence, ChatState, attribute_kind, attribute_value, rank_candidates, tag_key

# A user tag at rank 1 counts 1.0 and one at rank TAG_MAX_RANK counts 0.1; genres and features have no rank.
UNRANKED_TAG_STRENGTH = 0.5
# Popularity only orders games that match the conditions equally well: log(1 + players) scaled to [0, 1)
# and weighted below one rank step of one tag.
POPULARITY_WEIGHT = 0.05
# same_developer: each developer shared with an anchor counts as much as one rank-1 tag.
STUDIO_STRENGTH = 1.0
# co_played: an anchor's fans are players with at least this many hours on it.
CO_PLAY_MIN_HOURS = 2.0
# Lift = (co / fans) / ((players + CO_PLAY_PRIOR) / all players). The pseudo-count keeps games played by a few
# fans only from topping the list. Chosen by reading the lists for Portal 2, Counter-Strike: GO and Terraria:
# plain lift put games with 5 players first, co-play count put Garry's Mod first.
CO_PLAY_PRIOR = 50
# Co-play counts depend only on the anchors, not on the rest of the state, so a
# retriever keeps the last few and later turns of a dialogue skip the aggregation.
CO_PLAY_CACHE_SIZE = 16
# Tier mode: when fewer games than this meet the most tentative keys, near misses fill up to it (one list).
SOFT_FILL = 10


@dataclass(frozen=True)
class Vocabulary:
    """The IDs the graph has, to validate a state and to expand a tag group to its Tag.tag_ids."""

    tag_ids_by_key: dict[str, list[str]]
    studio_keys: set[str]
    appids: set[str]

    @property
    def attribute_keys(self) -> set[str]:
        return set(self.tag_ids_by_key) | self.studio_keys


def load_vocabulary(reader: GraphReader) -> Vocabulary:
    tag_ids_by_key: dict[str, list[str]] = {}
    for row in reader.query("MATCH (t:Tag) RETURN t.tag_id AS tag_id ORDER BY tag_id"):
        tag_ids_by_key.setdefault(tag_key(row["tag_id"]), []).append(row["tag_id"])
    studios = reader.query("MATCH (s:Studio) WHERE s.studio_id <> '' RETURN s.studio_id AS studio_id")
    games = reader.query("MATCH (g:Game) RETURN g.appid AS appid")
    return Vocabulary(
        tag_ids_by_key=tag_ids_by_key,
        studio_keys={"studio:" + row["studio_id"] for row in studios},
        appids={row["appid"] for row in games},
    )


def tag_strength(rank: int | None) -> float:
    if rank is None:
        return UNRANKED_TAG_STRENGTH
    return 1.0 - 0.9 * (min(max(rank, 1), TAG_MAX_RANK) - 1) / (TAG_MAX_RANK - 1)


CONDITIONS_MATCH = """
MATCH (g:Game)
WHERE NOT g.appid IN $unavailable
  AND ($max_price IS NULL OR (g.price IS NOT NULL AND g.price <= $max_price))
  AND ($min_price IS NULL OR (g.price IS NOT NULL AND g.price > $min_price))
  AND all(ids IN $include_tags WHERE EXISTS {
        MATCH (g)-[ht:HAS_TAG]->(t:Tag) WHERE t.tag_id IN ids AND (ht.rank IS NULL OR ht.rank <= $max_rank) })
  AND none(ids IN $exclude_tags WHERE EXISTS {
        MATCH (g)-[ht:HAS_TAG]->(t:Tag) WHERE t.tag_id IN ids AND (ht.rank IS NULL OR ht.rank <= $max_rank) })
  AND all(s IN $include_studios WHERE EXISTS { MATCH (g)-[:DEVELOPED_BY]->(:Studio {studio_id: s}) })
  AND none(s IN $exclude_studios WHERE EXISTS { MATCH (g)-[:DEVELOPED_BY]->(:Studio {studio_id: s}) })
"""
CONDITIONS_RETURN = """
WITH g, COUNT { (g)<-[:PLAYED]-(:Player) } AS players
RETURN g.appid AS appid, players,
       [(g)-[ht:HAS_TAG]->(t:Tag)
        WHERE t.tag_id IN $wanted_tag_ids AND (ht.rank IS NULL OR ht.rank <= $max_rank)
        | {tag_id: t.tag_id, rank: ht.rank}] AS matched
"""
CONDITIONS_QUERY = CONDITIONS_MATCH + CONDITIONS_RETURN

# same_developer: the conditions plus a developer shared with an anchor. Empty studio_ids are not a developer.
SAME_STUDIO_QUERY = CONDITIONS_MATCH + """
  AND EXISTS { MATCH (g)-[:DEVELOPED_BY]->(s:Studio)<-[:DEVELOPED_BY]-(a:Game)
               WHERE a.appid IN $anchors AND s.studio_id <> '' }
""" + CONDITIONS_RETURN.rstrip() + """,
       [(g)-[:DEVELOPED_BY]->(s:Studio)<-[:DEVELOPED_BY]-(a:Game)
        WHERE a.appid IN $anchors AND s.studio_id <> '' | {studio_id: s.studio_id, anchor: a.appid}] AS studios
"""

# co_played: for each anchor, its fans and how many of them played each other game. Run next to CONDITIONS_QUERY,
# which supplies the filter and each game's players.
CO_PLAY_QUERY = """
MATCH (a:Game)<-[e:PLAYED]-(p:Player)
WHERE a.appid IN $anchors AND e.hours >= $min_hours
WITH a, collect(p) AS fans
UNWIND fans AS p
MATCH (p)-[:PLAYED]->(c:Game)
WHERE NOT c.appid IN $anchors
RETURN a.appid AS anchor, size(fans) AS fans, c.appid AS appid, count(p) AS co
"""
PLAYERS_QUERY = """
MATCH (p:Player)
WHERE EXISTS { (p)-[:PLAYED]->(:Game) }
RETURN count(p) AS n
"""
# Tier mode: the conditions on the firm keys only, with each game's tentative studios and the developers it shares with the
# anchors, which are required only when the same_developer relation is firm. Without the firm filter it returns
# most of the games, so players are not counted here but taken from GAME_PLAYERS_QUERY once per retriever:
# the same numbers CONDITIONS_RETURN counts.
TENTATIVE_QUERY = CONDITIONS_MATCH + """
  AND (NOT $require_shared_studio OR EXISTS { MATCH (g)-[:DEVELOPED_BY]->(s:Studio)<-[:DEVELOPED_BY]-(a:Game)
                                              WHERE a.appid IN $anchors AND s.studio_id <> '' })
RETURN g.appid AS appid,
       [(g)-[ht:HAS_TAG]->(t:Tag)
        WHERE t.tag_id IN $wanted_tag_ids AND (ht.rank IS NULL OR ht.rank <= $max_rank)
        | {tag_id: t.tag_id, rank: ht.rank}] AS matched,
       [(g)-[:DEVELOPED_BY]->(s:Studio) WHERE s.studio_id IN $soft_studios | s.studio_id] AS soft_studios,
       [(g)-[:DEVELOPED_BY]->(s:Studio)<-[:DEVELOPED_BY]-(a:Game)
        WHERE a.appid IN $anchors AND s.studio_id <> '' | {studio_id: s.studio_id, anchor: a.appid}] AS studios
"""

GAME_PLAYERS_QUERY = "MATCH (g:Game) RETURN g.appid AS appid, COUNT { (g)<-[:PLAYED]-(:Player) } AS players"


def condition_parameters(state: ChatState, vocabulary: Vocabulary) -> dict:
    def tag_groups(keys: list[str]) -> list[list[str]]:
        return [[tag_id for tag in state.tags_of(key) for tag_id in vocabulary.tag_ids_by_key[tag]]
                for key in keys if attribute_kind(key) == "tag"]

    def studios(keys: list[str]) -> list[str]:
        return [attribute_value(key) for key in keys if attribute_kind(key) == "studio"]

    include_tags = tag_groups(state.include)
    return {
        "unavailable": state.unavailable_appids(),
        "max_price": state.max_price,
        "min_price": state.min_price,
        "include_tags": include_tags,
        "exclude_tags": tag_groups(state.exclude),
        "include_studios": studios(state.include),
        "exclude_studios": studios(state.exclude),
        "wanted_tag_ids": [tag_id for ids in include_tags for tag_id in ids],
        "max_rank": TAG_MAX_RANK,
    }


def condition_score(row: dict, popularity_scale: float) -> tuple[float, list[ChatEvidence]]:
    """Each included tag adds its strongest edge on the game; popularity breaks near-ties."""
    best: dict[str, ChatEvidence] = {}
    for match in row["matched"]:
        key = tag_key(match["tag_id"])
        strength = tag_strength(match["rank"])
        if key not in best or strength > best[key].share:
            best[key] = ChatEvidence(path="tag", bridge_id=match["tag_id"], share=strength)
    evidence = sorted(best.values(), key=lambda item: (-item.share, item.bridge_id or ""))
    popularity = POPULARITY_WEIGHT * math.log1p(row["players"]) / popularity_scale
    return sum(item.share for item in evidence) + popularity, evidence


def one_edge_per_cover(rows: list[dict], state: ChatState) -> list[dict]:
    """The rows with only the strongest matched tag of each wanted cover (conversation_state.Cover), so that the cover counts
    as one condition: a game with FPS and First-Person is not twice as much "3D" as one with Third Person."""
    covers = [set(cover.keys) - set(state.include) for cover in state.covers if cover.id in state.include]
    if not covers:
        return rows
    slim = []
    for row in rows:
        matched = row["matched"]
        for keys in covers:
            mine = [match for match in matched if tag_key(match["tag_id"]) in keys]
            best = max(mine, key=lambda match: (tag_strength(match["rank"]), match["tag_id"]), default=None)
            matched = [match for match in matched if match not in mine or match is best]
        slim.append({**row, "matched": matched})
    return slim


def popularity_scale(max_players: int) -> float:
    return math.log1p(max(max_players, 1))


def score_matching_rows(rows: list[dict], max_players: int) -> list[Candidate]:
    scale = popularity_scale(max_players)
    candidates = []
    for row in rows:
        score, evidence = condition_score(row, scale)
        candidates.append(Candidate(appid=row["appid"], score=score, evidence=evidence))
    return rank_candidates(candidates)


def score_studio_rows(rows: list[dict], max_players: int) -> list[Candidate]:
    """The conditions' score plus STUDIO_STRENGTH for each developer the game shares with an anchor."""
    scale = popularity_scale(max_players)
    candidates = []
    for row in rows:
        score, evidence = condition_score(row, scale)
        anchors_by_studio: dict[str, str] = {}
        for link in sorted(row["studios"], key=lambda link: (link["studio_id"], link["anchor"])):
            anchors_by_studio.setdefault(link["studio_id"], link["anchor"])
        studios = [
            ChatEvidence(path="studio", bridge_id=studio_id, anchor_appid=anchor, share=STUDIO_STRENGTH)
            for studio_id, anchor in anchors_by_studio.items()
        ]
        candidates.append(Candidate(
            appid=row["appid"], score=score + STUDIO_STRENGTH * len(studios), evidence=studios + evidence,
        ))
    return rank_candidates(candidates)


def co_play_lift(co: int, fans: int, players: int, all_players: int) -> float:
    return (co / fans) / ((players + CO_PLAY_PRIOR) / max(all_players, 1))


def score_co_play_rows(rows: list[dict], co_rows: list[dict], max_players: int, all_players: int) -> list[Candidate]:
    """Games that meet the conditions and that an anchor's fans played: The conditions' score plus the log of the best anchor's lift.

    A lift of e (about 2.7) adds as much as one rank-1 tag. Games no fan played do not pass.
    """
    scale = popularity_scale(max_players)
    matching_rows = {row["appid"]: row for row in rows}
    links: dict[str, list[ChatEvidence]] = {}
    lifts: dict[str, float] = {}
    for co_row in co_rows:
        row = matching_rows.get(co_row["appid"])
        if row is None or co_row["co"] <= 0:
            continue
        lift = co_play_lift(co_row["co"], co_row["fans"], row["players"], all_players)
        links.setdefault(row["appid"], []).append(ChatEvidence(
            path="co_play", anchor_appid=co_row["anchor"], count=co_row["co"], share=co_row["co"] / co_row["fans"],
        ))
        lifts[row["appid"]] = max(lift, lifts.get(row["appid"], 0.0))
    candidates = []
    for appid, evidence in links.items():
        score, tags = condition_score(matching_rows[appid], scale)
        evidence.sort(key=lambda item: (-(item.count or 0), item.anchor_appid or ""))
        candidates.append(Candidate(appid=appid, score=score + math.log(lifts[appid]), evidence=evidence + tags))
    return rank_candidates(candidates)


@dataclass(frozen=True)
class GameAttributes:
    """One game's attributes as the questioner sees them: tag groups through counting edges, developers, price."""

    tag_keys: frozenset[str]
    studio_keys: frozenset[str]
    price: float | None
    players: int


GAME_ATTRIBUTES_QUERY = """
MATCH (g:Game)
RETURN g.appid AS appid, g.price AS price, COUNT { (g)<-[:PLAYED]-(:Player) } AS players,
       [(g)-[ht:HAS_TAG]->(t:Tag) WHERE ht.rank IS NULL OR ht.rank <= $max_rank | t.tag_id] AS tag_ids,
       [(g)-[:DEVELOPED_BY]->(s:Studio) WHERE s.studio_id <> '' | s.studio_id] AS studio_ids
"""


def load_game_attributes(reader: GraphReader) -> dict[str, GameAttributes]:
    return {
        row["appid"]: GameAttributes(
            tag_keys=frozenset(tag_key(tag_id) for tag_id in row["tag_ids"]),
            studio_keys=frozenset("studio:" + studio_id for studio_id in row["studio_ids"]),
            price=row["price"],
            players=row["players"],
        )
        for row in reader.query(GAME_ATTRIBUTES_QUERY, max_rank=TAG_MAX_RANK)
    }


@dataclass(frozen=True)
class AnchorProfile:
    """What similarity compares: each game's counted tag groups and developers, and their IDF over all games."""

    keys_by_appid: dict[str, frozenset[str]]
    idf: dict[str, float]


def feature_only_keys(vocabulary: Vocabulary) -> frozenset[str]:
    """Tag groups that exist only as Steam features (no genre, no user tag), which no question asks about."""
    return frozenset(key for key, tag_ids in vocabulary.tag_ids_by_key.items()
                     if all(tag_id.startswith("feature:") for tag_id in tag_ids))


def anchor_profile(attributes: dict[str, GameAttributes], left_out: frozenset[str] = frozenset()) -> AnchorProfile:
    keys_by_appid = {appid: (game.tag_keys - left_out) | game.studio_keys for appid, game in attributes.items()}
    document_frequency: dict[str, int] = {}
    for keys in keys_by_appid.values():
        for key in keys:
            document_frequency[key] = document_frequency.get(key, 0) + 1
    games = max(len(keys_by_appid), 1)
    return AnchorProfile(keys_by_appid, {key: math.log(games / df) for key, df in document_frequency.items()})


def score_similar_rows(rows: list[dict], profile: AnchorProfile, anchors: list[str],
                       max_players: int) -> list[Candidate]:
    """The conditions' score plus, for each anchor, the IDF of every tag group and developer the game shares with it."""
    scale = popularity_scale(max_players)
    anchor_keys = [(anchor, profile.keys_by_appid.get(anchor, frozenset())) for anchor in anchors]
    candidates = []
    for row in rows:
        score, evidence = condition_score(row, scale)
        keys = profile.keys_by_appid.get(row["appid"], frozenset())
        shared = []
        for anchor, wanted in anchor_keys:
            for key in sorted(keys & wanted):
                path = "studio" if attribute_kind(key) == "studio" else "anchor_tag"
                shared.append(ChatEvidence(path=path, bridge_id=attribute_value(key) if path == "studio" else key,
                                           anchor_appid=anchor, share=profile.idf[key]))
        shared.sort(key=lambda item: (-item.share, item.bridge_id or "", item.anchor_appid or ""))
        candidates.append(Candidate(appid=row["appid"], score=score + sum(item.share for item in shared),
                                    evidence=shared + evidence))
    return rank_candidates(candidates)


def soft_met(row: dict, state: ChatState) -> int:
    """How many tentative keys the game has, plus one for a shared developer if that relation is tentative."""
    tags = {tag_key(match["tag_id"]) for match in row["matched"]}
    studios = {"studio:" + studio for studio in row["soft_studios"]}
    met = sum(key in studios or any(tag in tags for tag in state.tags_of(key)) for key in state.tentative)
    if state.tentative_relation and state.relation == "same_developer" and row["studios"]:
        met += 1
    return met


class GraphRetriever:
    """Validates the state against the graph, then searches by the conditions and, with an anchor, by its relation. With `tier`, the state's tentative keys and
    relation rank instead of filter (see the module's notes)."""

    def __init__(self, reader: GraphReader, vocabulary: Vocabulary | None = None,
                 tier: bool = False) -> None:
        self.reader = reader
        self.tier = tier
        self.vocabulary = vocabulary or load_vocabulary(reader)
        self.max_players = reader.query(
            "MATCH (g:Game) RETURN coalesce(max(COUNT { (g)<-[:PLAYED]-(:Player) }), 0) AS n"
        )[0]["n"]
        self._co_play_cache: OrderedDict[tuple[str, ...], tuple[list[dict], int]] = OrderedDict()
        self._co_play_lock = threading.Lock()
        self._profile_box: dict = {}  # "profile": AnchorProfile, "players": {appid: players}
        self._profile_lock = threading.Lock()

    def players(self) -> dict[str, int]:
        """Each game's players (tier mode), loaded on first use."""
        with self._profile_lock:
            if "players" not in self._profile_box:
                self._profile_box["players"] = {row["appid"]: row["players"]
                                                for row in self.reader.query(GAME_PLAYERS_QUERY)}
            return self._profile_box["players"]

    def profile(self) -> AnchorProfile:
        """The tag groups similarity compares (feature-only ones left out), developers and IDF, loaded on first use."""
        with self._profile_lock:
            if "profile" not in self._profile_box:
                self._profile_box["profile"] = anchor_profile(
                    load_game_attributes(self.reader), feature_only_keys(self.vocabulary))
            return self._profile_box["profile"]

    def co_play(self, anchors: list[str]) -> tuple[list[dict], int]:
        """CO_PLAY_QUERY's rows for these anchors and the number of players."""
        key = tuple(sorted(anchors))
        with self._co_play_lock:
            if key in self._co_play_cache:
                self._co_play_cache.move_to_end(key)
                return self._co_play_cache[key]
        co_rows = self.reader.query(CO_PLAY_QUERY, anchors=list(key), min_hours=CO_PLAY_MIN_HOURS)
        all_players = self.reader.query(PLAYERS_QUERY)[0]["n"]
        with self._co_play_lock:
            self._co_play_cache[key] = (co_rows, all_players)
            while len(self._co_play_cache) > CO_PLAY_CACHE_SIZE:
                self._co_play_cache.popitem(last=False)
        return co_rows, all_players

    def retrieve(self, state: ChatState, k: int) -> list[Candidate]:
        state = state.restricted_to(self.vocabulary.attribute_keys, self.vocabulary.appids)
        if self.tier and (state.tentative or state.tentative_relation):
            return self.retrieve_soft(state, k)
        params = condition_parameters(state, self.vocabulary)
        if state.anchors and state.relation == "same_developer":
            rows = one_edge_per_cover(self.reader.query(SAME_STUDIO_QUERY, **params, anchors=state.anchors), state)
            return score_studio_rows(rows, self.max_players)[:k]
        if state.anchors and state.relation == "co_played":
            rows = one_edge_per_cover(self.reader.query(CONDITIONS_QUERY, **params), state)
            co_rows, all_players = self.co_play(state.anchors)
            return score_co_play_rows(rows, co_rows, self.max_players, all_players)[:k]
        rows = one_edge_per_cover(self.reader.query(CONDITIONS_QUERY, **params), state)
        if state.anchors:  # relation "similar"
            return score_similar_rows(rows, self.profile(), state.anchors, self.max_players)[:k]
        return score_matching_rows(rows, self.max_players)[:k]

    def retrieve_soft(self, state: ChatState, k: int) -> list[Candidate]:
        firm = state.model_copy(update={"include": state.firm, "tentative": []})
        params = condition_parameters(firm, self.vocabulary)
        wanted = condition_parameters(state, self.vocabulary)["wanted_tag_ids"]
        soft_studios = [attribute_value(key) for key in state.tentative if attribute_kind(key) == "studio"]
        same_developer = bool(state.anchors) and state.relation == "same_developer"
        rows = self.reader.query(
            TENTATIVE_QUERY, **{**params, "wanted_tag_ids": wanted}, soft_studios=soft_studios, anchors=state.anchors,
            require_shared_studio=same_developer and not state.tentative_relation,
        )
        players = self.players()
        rows = one_edge_per_cover([{**row, "players": players.get(row["appid"], 0)} for row in rows], state)
        if same_developer:
            ranked = score_studio_rows(rows, self.max_players)
        elif state.anchors and state.relation == "co_played":
            co_rows, all_players = self.co_play(state.anchors)
            ranked = score_co_play_rows(rows, co_rows, self.max_players, all_players)
        elif state.anchors:
            ranked = score_similar_rows(rows, self.profile(), state.anchors, self.max_players)
        else:
            ranked = score_matching_rows(rows, self.max_players)
        by_appid = {row["appid"]: row for row in rows}
        # Only the games that meet the most tentative keys any game meets, as the hard filter would
        # give when that is all of them, then near misses (fewest keys missed first) only to fill one list. Scores
        # stay those of the hard path, since the questioner weights the pool by them; so the filled part may
        # score above the tier it follows.
        met = {c.appid: soft_met(by_appid[c.appid], state) for c in ranked}
        best = max(met.values(), default=0)
        top = [c for c in ranked if met[c.appid] == best]
        if len(top) >= min(k, SOFT_FILL):
            return top[:k]
        rest = sorted((c for c in ranked if met[c.appid] < best), key=lambda c: -met[c.appid])
        return (top + rest)[:min(k, SOFT_FILL)]

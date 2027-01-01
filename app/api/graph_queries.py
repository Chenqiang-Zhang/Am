"""The graph queries of the API: games, players and reviews for the screen, and the walks of the static recommender.
The dialogue's search has its own (dialogue_recommend/search_games.py)."""

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import cache
from typing import Any, TypedDict

from utils.graph_reader import TAG_MAX_RANK, GraphReader

# co_play_scores counts this many seeds per statement, in fields packed into integers of WORD_BITS
# bits (Cypher integers are signed 64-bit). One plain count per pair took 6 to 13 times as long.
SEED_BATCH = 64
WORD_BITS = 63


class TagLabel(TypedDict):
    name: str
    rank: int | None


class GameRow(TypedDict):
    appid: str
    name: str
    price: float | None
    tags: list[TagLabel]
    review_count: int
    recommend_rate: float | None
    played_count: int


class PlayedGame(TypedDict):
    appid: str
    name: str
    hours: float
    hours_2w: float


class TagHolder(TypedDict):
    appid: str
    name: str


class TagConcept(TypedDict):
    concept: str
    weight: float
    seed_appid: str
    seed_name: str
    name: str
    tag_ids: list[str]
    holders: list[TagHolder]  # the seeds with the concept, by appid
    document_frequency: int
    games: int  # N, the number of games of the graph (the same in every row)


class PlayedStudio(TypedDict):
    studio_id: str
    studio: str
    appids: list[str]  # the given games it developed or published
    titles: int  # all its games in the graph


class Praise(TypedDict):
    """An aspect that recommending reviews of a game mention."""

    appid: str
    aspect: str
    name: str
    name_ja: str | None
    reviews: int


GAME_COLUMNS = f"""
g.appid AS appid, g.name AS name, g.price AS price,
[(g)-[ht:HAS_TAG]->(t:Tag) WHERE ht.rank IS NULL OR ht.rank <= {TAG_MAX_RANK}
 | {{name: t.name, rank: ht.rank}}] AS tags,
size([(g)<-[:ABOUT]-(r:Review) | r]) AS review_count,
size([(g)<-[:ABOUT]-(r:Review) WHERE r.recommended | r]) AS positive_count,
COUNT {{ (g)<-[:PLAYED]-() }} AS played_count
"""


def with_recommend_rate(row: dict[str, Any]) -> dict[str, Any]:
    positive = row.pop("positive_count")
    row["recommend_rate"] = None
    if row["review_count"]:
        row["recommend_rate"] = positive / row["review_count"]
    return row


CO_PLAY_CONTEXT = (
    "MATCH (me:Player {player_id: $player_id}) "
    "UNWIND $appids AS appid MATCH (seed:Game {appid: appid}) "
    "WITH me, collect({appid: appid, name: seed.name, degree: COUNT { (seed)<-[:PLAYED]-() }, "
    "mine: EXISTS { (me)-[:PLAYED]->(seed) }}) AS seeds "
    "RETURN seeds, [(me)-[:PLAYED]->(own:Game) WHERE NOT own.appid IN $played_appids | own.appid] AS own_unseen"
)


def co_play_count_statement(words: int) -> str:
    """Each seed row carries `units`: 1 << shift in the word of its field. Summed per other player and
    then per game, the field of seed s holds co(s, g)."""
    played = ", ".join(f"sum(seed_row.units[{k}]) AS played{k}" for k in range(words))
    counts = ", ".join(f"sum(played{k}) AS counts{k}" for k in range(words))
    columns = ", ".join(f"collect(counts{k}) AS word{k}" for k in range(words))
    return (
        "MATCH (me:Player {player_id: $player_id}) "
        "UNWIND $seeds AS seed_row "
        "MATCH (seed:Game {appid: seed_row.appid})<-[:PLAYED]-(peer) "
        "WHERE peer <> me "
        f"WITH peer, {played} "
        "MATCH (peer)-[:PLAYED]->(g) "
        f"WITH g, {counts} "
        "WHERE NOT g.appid IN $played_appids "
        f"RETURN collect(g.appid) AS appids, collect(COUNT {{ (g)<-[:PLAYED]-() }}) AS degrees, {columns}"
    )


def pack_fields(widths: list[int]) -> tuple[list[tuple[int, int]], int]:
    """Place fields of the given bit widths in words of WORD_BITS bits, widest first, each in the first
    word with room. Returns (word, shift) per field and the number of words."""
    free: list[int] = []
    places: dict[int, tuple[int, int]] = {}
    for index in sorted(range(len(widths)), key=lambda index: (-widths[index], index)):
        word = next((word for word, bits in enumerate(free) if bits >= widths[index]), len(free))
        if word == len(free):
            free.append(WORD_BITS)
        places[index] = (word, WORD_BITS - free[word])
        free[word] -= widths[index]
    return [places[index] for index in range(len(widths))], len(free)


def co_play_row(
    appid: str, game_players: int, counts: Iterable[tuple[dict[str, Any], int]], evidence_limit: int
) -> dict[str, Any] | None:
    """One game from (seed, co(s, g)) pairs; a seed holds appid, name and players. The terms are added one by one in the
    order (-term, seed appid) (Python's sum() compensates rounding since 3.12)."""
    links = []
    for seed, co_players in counts:
        if co_players and seed["appid"] != appid:
            term = co_players / math.sqrt(float(seed["players"]) * game_players)
            links.append({"appid": seed["appid"], "name": seed["name"], "co_players": co_players, "term": term})
    if not links:
        return None
    links.sort(key=lambda link: (-link["term"], link["appid"]))
    score = 0.0
    for link in links:
        score += link["term"]
    return {"appid": appid, "score": score, "seeds": links[:evidence_limit]}


TAG_CONCEPTS = (
    "MATCH (game:Game) WITH count(game) AS total "
    "UNWIND $seed_appids AS seed_appid "
    "MATCH (seed:Game {appid: seed_appid})-[seed_tag:HAS_TAG]->(t:Tag) "
    "WHERE NOT t:Feature AND (seed_tag.rank IS NULL OR seed_tag.rank <= $max_rank) "
    "WITH DISTINCT total, seed, split(t.tag_id, ':')[1] AS concept "
    "ORDER BY seed.appid ASC "
    "WITH total, concept, count(seed) AS preference, head(collect(seed)) AS via, "
    "collect({appid: seed.appid, name: seed.name}) AS holders "
    "MATCH (tag:Tag) WHERE NOT tag:Feature AND split(tag.tag_id, ':')[1] = concept "
    "WITH total, concept, preference, via, holders, tag ORDER BY tag.tag_id ASC "
    "WITH total, concept, preference, via, holders, collect(tag) AS tags "
    "UNWIND tags AS tag "
    "MATCH (tag)<-[owner_tag:HAS_TAG]-(owner:Game) "
    "WHERE owner_tag.rank IS NULL OR owner_tag.rank <= $max_rank "
    "WITH total, concept, preference, via, holders, tags, count(DISTINCT owner) AS document_frequency "
    "WITH total, concept, via, holders, tags, document_frequency, "
    "preference * log(toFloat(total) / document_frequency) AS weight "
    "WHERE weight > 0 "
    "WITH total, concept, via, holders, tags, document_frequency, weight "
    "ORDER BY weight DESC, concept ASC LIMIT $concept_limit "
    "RETURN concept, weight, via.appid AS seed_appid, via.name AS seed_name, head(tags).name AS name, "
    "[tag IN tags | tag.tag_id] AS tag_ids, holders, document_frequency, "
    "total AS games"
)
# $tag_ids holds the tag_ids of each concept of the table; `matched` are indices into it.
TAG_CANDIDATES = (
    "UNWIND range(0, size($tag_ids) - 1) AS index "
    "UNWIND $tag_ids[index] AS tag_id "
    "MATCH (tag:Tag {tag_id: tag_id})<-[game_tag:HAS_TAG]-(g:Game) "
    "WHERE (game_tag.rank IS NULL OR game_tag.rank <= $max_rank) AND NOT g.appid IN $played_appids "
    "WITH g, collect(DISTINCT index) AS matched "
    "WITH g, matched, size(reduce(seen = [], key IN "
    "[(g)-[own:HAS_TAG]->(own_tag:Tag) WHERE NOT own_tag:Feature "
    "AND (own.rank IS NULL OR own.rank <= $max_rank) | split(own_tag.tag_id, ':')[1]] "
    "| CASE WHEN key IN seen THEN seen ELSE seen + key END)) AS concept_count "
    "RETURN collect(g.appid) AS appids, collect(matched) AS matched, collect(concept_count) AS concept_counts"
)


def tag_term(weight: float, concept_count: int) -> float:
    """A matched concept's term in the score of a game with concept_count concepts."""
    return weight / math.sqrt(float(concept_count))


def tag_row(appid: str, concept_count: int, concepts: list[TagConcept], evidence_limit: int) -> dict[str, Any]:
    """One game from the rows of the concept table that it matched. The terms are added one by one in the order
    (-term, concept)."""
    matches = []
    for concept in concepts:
        matches.append({
            "concept": concept["concept"],
            "name": concept["name"],
            "seed_appid": concept["seed_appid"],
            "seed_name": concept["seed_name"],
            "term": tag_term(concept["weight"], concept_count),
        })
    matches.sort(key=lambda match: (-match["term"], match["concept"]))
    score = 0.0
    for match in matches:
        score += match["term"]
    return {
        "appid": appid,
        "score": score,
        "concept_count": concept_count,
        "matches": matches[:evidence_limit],
        "matched": [match["concept"] for match in matches],
    }


GAME_POPULARITY = (
    "OPTIONAL MATCH (me:Player {player_id: $player_id}) "
    "WITH coalesce([(me)-[:PLAYED]->(own:Game) WHERE NOT own.appid IN $played_appids | own], []) AS own_unseen "
    "MATCH (g:Game) WHERE NOT g.appid IN $played_appids "
    "RETURN collect(g.appid) AS appids, "
    "collect(COUNT { (g)<-[:PLAYED]-() } - CASE WHEN g IN own_unseen THEN 1 ELSE 0 END) AS players"
)


class RecommendGraphReader(GraphReader):
    def popular_games(self, limit: int) -> list[GameRow]:
        rows = self.query(
            f"MATCH (g:Game) RETURN {GAME_COLUMNS} "
            "ORDER BY played_count DESC, review_count DESC, appid ASC LIMIT $limit",
            limit=limit,
        )
        return [with_recommend_rate(row) for row in rows]

    def top_reviews(self, appid: str, limit: int) -> list[dict[str, Any]]:
        return self.query(
            "MATCH (g:Game {appid: $appid})<-[:ABOUT]-(r:Review) "
            "WHERE r.text IS NOT NULL AND size(r.text) > 10 "
            "OPTIONAL MATCH (r)<-[:WROTE]-(:Player)-[pl:PLAYED]->(g) "
            "RETURN r.text AS text, r.text_ja AS text_ja, r.recommended AS recommended, r.votes_up AS votes_up, "
            "toString(r.created_at) AS created_at, pl.hours AS hours "
            "ORDER BY coalesce(r.votes_up, 0) DESC, r.review_id ASC LIMIT $limit",  # null would come first
            appid=appid,
            limit=limit,
        )

    def sample_players(self, limit: int) -> list[dict[str, Any]]:
        return self.query(
            "MATCH (p:Player)-[pl:PLAYED]->(:Game) "
            "WITH p, count(pl) AS played_count WHERE played_count >= 3 "
            "RETURN p.player_id AS player_id, played_count "
            "ORDER BY player_id LIMIT $limit",
            limit=limit,
        )

    def played_games(self, player_id: str, hide_appids: list[str]) -> list[PlayedGame]:
        return self.query(
            "MATCH (:Player {player_id: $player_id})-[pl:PLAYED]->(g:Game) "
            "WHERE NOT g.appid IN $hide "
            "RETURN g.appid AS appid, g.name AS name, pl.hours AS hours, "
            "coalesce(pl.hours_2w, 0) AS hours_2w ORDER BY hours DESC, appid ASC",
            player_id=player_id,
            hide=hide_appids,
        )

    # Static recommendation paths. Each method scores every game the player has not visibly played
    # and returns the path instances behind the score, strongest first. PLAYED edges only start at
    # Player nodes, so COUNT { (g)<-[:PLAYED]-() } reads the degree store; the player's own edge is
    # subtracted so that a hidden game looks exactly as if its edge had been deleted.

    def co_play_scores(
        self, player_id: str, seed_appids: list[str], played_appids: list[str], evidence_limit: int
    ) -> list[dict[str, Any]]:
        """score(g) = Σ_s co(s, g) / sqrt(deg(s) · deg(g)), all counts without the player.

        One statement reads the seeds' names and degrees and the player's own games; then one statement
        per SEED_BATCH seeds expands every other player once, carrying co(s, g) of each seed in a field
        of bit_length(deg(s)) bits of packed integers. co(s, g) <= deg(s) < 2^width because PLAYED has
        no parallel edges, so no field carries into the next. The counts of all batches are merged
        before the terms are added up in the order (-term, seed appid), so the result is the same for any
        batch size. A seed is never paired with itself.

        The graph must not be written during a call: the field widths come from the degrees the first
        statement read, and a seed that gains players in between could overflow its field."""
        if not seed_appids:
            return []
        context = self.query(
            CO_PLAY_CONTEXT, player_id=player_id, played_appids=played_appids, appids=seed_appids
        )
        if not context:
            return []
        known = {row["appid"]: row for row in context[0]["seeds"]}
        seeds = []
        for appid in seed_appids:
            if appid in known:
                players = known[appid]["degree"]
                if known[appid]["mine"]:
                    players -= 1
                seeds.append({"appid": appid, "name": known[appid]["name"], "players": players})

        counts: dict[str, list[int]] = defaultdict(lambda: [0] * len(seeds))  # game -> co(s, g) of each seed
        degrees: dict[str, int] = {}
        for start in range(0, len(seeds), SEED_BATCH):
            batch = [seed["appid"] for seed in seeds[start : start + SEED_BATCH]]
            widths = [max(1, known[appid]["degree"].bit_length()) for appid in batch]
            for appid, degree, batch_counts in self.count_co_players(player_id, batch, widths, played_appids):
                degrees[appid] = degree
                counts[appid][start : start + len(batch)] = batch_counts

        own_unseen = set(context[0]["own_unseen"])
        rows = []
        for appid, co_players in counts.items():
            game_players = degrees[appid]
            if appid in own_unseen:
                game_players -= 1
            row = co_play_row(appid, game_players, zip(seeds, co_players), evidence_limit)
            if row is not None:
                rows.append(row)
        return sorted(rows, key=lambda row: (-row["score"], row["appid"]))

    def count_co_players(
        self, player_id: str, seed_appids: list[str], widths: list[int], played_appids: list[str]
    ) -> Iterator[tuple[str, int, list[int]]]:
        """(candidate, its degree, co(s, g) for each seed) for one batch of seeds and field widths."""
        places, words = pack_fields(widths)
        seed_rows = [
            {"appid": appid, "units": [1 << shift if k == word else 0 for k in range(words)]}
            for appid, (word, shift) in zip(seed_appids, places)
        ]
        columns = self.query(
            co_play_count_statement(words), player_id=player_id, seeds=seed_rows, played_appids=played_appids
        )[0]
        fields = [(word, shift, (1 << width) - 1) for (word, shift), width in zip(places, widths)]
        packed = zip(*(columns[f"word{k}"] for k in range(words)))
        for appid, degree, values in zip(columns["appids"], columns["degrees"], packed):
            yield appid, degree, [(values[word] >> shift) & mask for word, shift, mask in fields]

    def tag_concepts(self, seed_appids: list[str], limit: int) -> list[TagConcept]:
        """The tags of the seeds with the largest weight(c) = (number of seeds with c) · ln(N / df(c)).

        A genre and a user tag with the same name are one concept (the part of tag_id after the colon); Feature tags
        are left out. Each row has the seeds that have it, by appid as a string, the first of them as the seed, the
        name of its tag with the smallest tag_id, the tag_ids of all its tags, df(c) and the number of games N."""
        return self.query(TAG_CONCEPTS, seed_appids=seed_appids, max_rank=TAG_MAX_RANK, concept_limit=limit)

    def tag_concept_scores(
        self, concepts: list[TagConcept], played_appids: list[str], evidence_limit: int
    ) -> list[dict[str, Any]]:
        """score(g) = Σ_{c of g} weight(c) / sqrt(number of concepts of g), over the given rows of tag_concepts().
        The statement returns, as one columnar row, the concepts each game matched and its number of concepts."""
        if not concepts:
            return []
        columns = self.query(
            TAG_CANDIDATES,
            tag_ids=[concept["tag_ids"] for concept in concepts],
            played_appids=played_appids,
            max_rank=TAG_MAX_RANK,
        )[0]
        rows = []
        for appid, matched, concept_count in zip(columns["appids"], columns["matched"], columns["concept_counts"]):
            rows.append(tag_row(appid, concept_count, [concepts[index] for index in matched], evidence_limit))
        return sorted(rows, key=lambda row: (-row["score"], row["appid"]))

    def studio_scores(
        self,
        seed_appids: list[str],
        played_appids: list[str],
        developer_weight: float,
        publisher_weight: float,
        evidence_limit: int,
    ) -> list[dict[str, Any]]:
        """A game's role for a studio is developer if it has DEVELOPED_BY to it, else publisher.
        Each seed counts once per candidate, through its strongest shared studio:
        (developer_weight if both are developer else publisher_weight) / ln(2 + titles)."""
        return self.query(
            "UNWIND $seed_appids AS seed_appid "
            "MATCH (seed:Game {appid: seed_appid})-[seed_link:DEVELOPED_BY|PUBLISHED_BY]->(studio:Studio) "
            "WITH seed, studio, collect(type(seed_link)) AS seed_relations "
            "MATCH (studio)<-[:DEVELOPED_BY|PUBLISHED_BY]-(title:Game) "
            "WITH seed, studio, seed_relations, count(DISTINCT title) AS titles "
            "MATCH (studio)<-[game_link:DEVELOPED_BY|PUBLISHED_BY]-(g:Game) WHERE NOT g.appid IN $played_appids "
            "WITH seed, studio, seed_relations, titles, g, collect(type(game_link)) AS game_relations "
            "WITH g, seed, studio, titles, "
            "CASE WHEN 'DEVELOPED_BY' IN seed_relations THEN 'developer' ELSE 'publisher' END AS seed_role, "
            "CASE WHEN 'DEVELOPED_BY' IN game_relations THEN 'developer' ELSE 'publisher' END AS game_role "
            "WITH g, seed, studio, titles, seed_role, game_role, "
            "CASE WHEN seed_role = 'developer' AND game_role = 'developer' "
            "THEN $developer_weight ELSE $publisher_weight END / log(2 + titles) AS term "
            "ORDER BY term DESC, studio.studio_id ASC "
            "WITH g, seed, head(collect({studio_id: studio.studio_id, studio: studio.name, "
            "seed_role: seed_role, game_role: game_role, titles: titles, term: term})) AS link "
            "WITH g, seed, link ORDER BY link.term DESC, seed.appid ASC "
            "WITH g, sum(link.term) AS score, "
            "collect(link {.*, seed_appid: seed.appid, seed_name: seed.name})"
            "[..$evidence_limit] AS links "
            "RETURN g.appid AS appid, score, links ORDER BY score DESC, appid ASC",
            seed_appids=seed_appids,
            played_appids=played_appids,
            developer_weight=developer_weight,
            publisher_weight=publisher_weight,
            evidence_limit=evidence_limit,
        )

    def game_popularity(self, player_id: str, played_appids: list[str]) -> list[dict[str, Any]]:
        """Players of every game the player has not visibly played, not counting the player, by
        (-players, appid). The player's own games are read once; the counts come as one columnar row."""
        columns = self.query(GAME_POPULARITY, player_id=player_id, played_appids=played_appids)[0]
        rows = [
            {"appid": appid, "players": players}
            for appid, players in zip(columns["appids"], columns["players"])
        ]
        return sorted(rows, key=lambda row: (-row["players"], row["appid"]))

    def studios_of(self, appids: list[str]) -> list[PlayedStudio]:
        """The studios of the given games, by (-games of the list, studio_id)."""
        return self.query(
            "MATCH (g:Game)-[:DEVELOPED_BY|PUBLISHED_BY]->(s:Studio) WHERE g.appid IN $appids "
            "WITH s, g ORDER BY g.appid "
            "WITH s, collect(DISTINCT g.appid) AS appids "
            "MATCH (s)<-[:DEVELOPED_BY|PUBLISHED_BY]-(title:Game) "
            "RETURN s.studio_id AS studio_id, s.name AS studio, appids, count(DISTINCT title) AS titles "
            "ORDER BY size(appids) DESC, studio_id ASC",
            appids=appids,
        )

    def most_players(self, appids: list[str]) -> int:
        """The number of players of the given game that the most players have played."""
        rows = self.query(
            "MATCH (g:Game) WHERE g.appid IN $appids RETURN max(COUNT { (g)<-[:PLAYED]-() }) AS players", appids=appids
        )
        return rows[0]["players"] or 0

    def praise(self, player_id: str) -> list[Praise]:
        """Every (game, aspect) that a recommending review mentions, with the number of those reviews. The
        player's own reviews are left out, so that a hidden game does not show through them."""
        return self.query(
            "MATCH (a:Aspect)<-[:MENTIONS]-(r:Review)-[:ABOUT]->(g:Game) "
            "WHERE r.recommended AND NOT EXISTS { (:Player {player_id: $player_id})-[:WROTE]->(r) } "
            "RETURN g.appid AS appid, a.aspect_id AS aspect, a.name AS name, a.name_ja AS name_ja, "
            "count(DISTINCT r) AS reviews ORDER BY appid ASC, aspect ASC",
            player_id=player_id,
        )

    def games_by_appids(self, appids: list[str]) -> list[GameRow]:
        rows = self.query(
            f"UNWIND $appids AS wanted MATCH (g:Game {{appid: wanted}}) RETURN {GAME_COLUMNS}",
            appids=appids,
        )
        position = {appid: index for index, appid in enumerate(appids)}
        return sorted((with_recommend_rate(row) for row in rows), key=lambda row: position[row["appid"]])


@cache
def get_recommend_graph() -> RecommendGraphReader:
    return RecommendGraphReader()

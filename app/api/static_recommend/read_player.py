"""What the graph knows about a player: the games played, and the tags, studios and praised points they share."""

from collections.abc import Iterable
from dataclasses import dataclass

from app.api.graph_queries import PlayedGame, PlayedStudio, Praise, RecommendGraphReader, TagConcept

TAG_PREFERENCE_LIMIT = 30
SHOWN_TAGS = 15  # the tags the LLM is shown
# Tags that at least GENERIC_TAG_GAMES of every GENERIC_TAG_GRAPH_GAMES games have (Multiplayer, Singleplayer,
# Action, ...) say little in a reason. The cut was set on the UCSD graph, which has 9,192 games, so there it
# stays at 1,000 games; other graphs cut at the same share of their games (a 100-game graph at 11).
GENERIC_TAG_GAMES = 1000
GENERIC_TAG_GRAPH_GAMES = 9192
# With fewer games a path takes no conditions: three games do not show a taste yet. On the validation players
# with one to three visible games, co-play narrowed to their three strongest tags put the hidden game among the
# first ten half as often as co-play alone.
MIN_GAMES_FOR_CONDITIONS = 4
# A tag that is not generic stands out when at least this share of the player's games have it. The LLM goes by the
# longest-played games and passed over such a tag for one player in four, so it is asked to weigh the shares; but
# only for these players, as asking it for everyone did the others no good.
STANDOUT_SHARE = 0.5


def generic_tags(concepts: Iterable[TagConcept]) -> set[str]:
    """The concepts of the tag table that at least GENERIC_TAG_GAMES of every GENERIC_TAG_GRAPH_GAMES games
    have: df(c) · GENERIC_TAG_GRAPH_GAMES >= GENERIC_TAG_GAMES · N, compared as integers. Every row of the
    table carries N, the number of games of the graph, as `games`."""
    generic = set()
    for concept in concepts:
        if concept["document_frequency"] * GENERIC_TAG_GRAPH_GAMES >= GENERIC_TAG_GAMES * concept["games"]:
            generic.add(concept["concept"])
    return generic


@dataclass(frozen=True)
class Player:
    """What the graph knows about a player without the hidden games."""

    player_id: str
    games: list[PlayedGame]  # by (-hours, appid)
    concepts: list[TagConcept]  # the tags that tell this player's games from others, strongest first
    studios: list[PlayedStudio]
    praise: list[Praise]  # of every game, without the player's own reviews
    co_players: int = 0  # other players of the best-known of the games

    @property
    def appids(self) -> list[str]:
        return [game["appid"] for game in self.games]

    def special_concepts(self) -> list[TagConcept]:
        """The tags that are not generic: a game that has one of them differs from most games."""
        generic = generic_tags(self.concepts)
        return [concept for concept in self.concepts if concept["concept"] not in generic]

    def has_standout_tag(self) -> bool:
        """Whether some tag is what most of this player's games have and few others do."""
        return len(self.games) >= MIN_GAMES_FOR_CONDITIONS and any(
            len(concept["holders"]) >= STANDOUT_SHARE * len(self.games)
            for concept in self.special_concepts()[:SHOWN_TAGS]
        )

    def praised_points(self) -> list[tuple[Praise, int]]:
        """The aspects the player's games are praised for, with the number of those games."""
        own, first, counts = set(self.appids), {}, {}
        for row in self.praise:
            if row["appid"] in own:
                first.setdefault(row["aspect"], row)
                counts[row["aspect"]] = counts.get(row["aspect"], 0) + 1
        return [(first[aspect], counts[aspect]) for aspect in sorted(counts, key=lambda key: (-counts[key], key))]


def read_player(reader: RecommendGraphReader, player_id: str, hidden_appids: frozenset[str] = frozenset()) -> Player:
    games = sorted(
        reader.played_games(player_id, sorted(hidden_appids)), key=lambda game: (-game["hours"], game["appid"])
    )
    if not games:
        return Player(player_id, [], [], [], [])
    appids = [game["appid"] for game in games]
    concepts = sorted(reader.tag_concepts(appids, TAG_PREFERENCE_LIMIT), key=lambda row: (-row["weight"], row["concept"]))
    studios = sorted(
        reader.studios_of(appids), key=lambda row: (-len(row["appids"]), row["studio_id"])
    )
    co_players = reader.most_players(appids) - 1  # the player is one of them
    return Player(player_id, games, concepts, studios, reader.praise(player_id), co_players)

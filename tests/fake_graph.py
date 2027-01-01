"""A tiny synthetic Steam graph and an in-memory stand-in for GraphReader.

Each FakeGraphReader method answers what the Cypher of the same name in app/api/graph_queries.py
answers, written again in plain Python, so the recommenders can be tested without Neo4j.
tests/utils/test_cypher_integration.py loads the same graph into a real Neo4j and checks that the
Cypher agrees with these implementations.
"""

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from data.steps.extract_aspects import SEED_ASPECTS
from data.data_files import write_jsonl
from data.node_ids import make_studio, make_tag
from utils.graph_reader import TAG_MAX_RANK

# (kind, name, rank). rank is only set for user tags, as in data/steps/collect.py.
GAMES: list[dict[str, Any]] = [
    {
        "appid": "10",
        "name": "Alpha",
        "price": 9.99,
        "tags": [("genre", "Action", None), ("usertag", "Action", 1), ("usertag", "Shooter", 2), ("feature", "Single-player", None)],
        "studios": [("Valve", "developer"), ("Valve", "publisher")],
    },
    {
        "appid": "20",
        "name": "Bravo",
        "price": 4.99,
        "tags": [
            ("genre", "Action", None),
            ("genre", "Indie", None),
            ("usertag", "Indie", 1),
            ("usertag", "Puzzle", 2),
            ("feature", "Co-op", None),
        ],
        "studios": [("Indie Co", "developer"), ("Big Pub", "publisher")],
    },
    {
        "appid": "30",
        "name": "Charlie",
        "price": 19.99,
        "tags": [
            ("genre", "RPG", None),
            ("usertag", "RPG", 1),
            ("usertag", "Open World", 2),
            ("usertag", "Action", 11),
            ("feature", "Single-player", None),
        ],
        "studios": [("RPG House", "developer"), ("Big Pub", "publisher")],
    },
    {
        "appid": "40",
        "name": "Delta",
        "price": 0.0,
        "tags": [("usertag", "Puzzle", 1), ("usertag", "Indie", 2), ("genre", "Indie", None)],
        "studios": [("Indie Co", "developer"), ("Indie Co", "publisher")],
    },
    {
        "appid": "50",
        "name": "Echo",
        "price": 0.0,
        "tags": [
            ("genre", "Action", None),
            ("genre", "Free To Play", None),  # Steam's genre spelling; the user tag is "Free to Play"
            ("usertag", "Shooter", 1),
            ("usertag", "Multiplayer", 2),
            ("feature", "Online PvP", None),
        ],
        "studios": [("Valve", "developer"), ("Valve", "publisher")],
    },
    {
        "appid": "60",
        "name": "Foxtrot",
        "price": 29.99,
        "tags": [
            ("genre", "RPG", None),
            ("usertag", "Open World", 1),
            ("usertag", "RPG", 2),
            ("usertag", "Action", 3),
            ("usertag", "Free to Play", 4),
        ],
        "studios": [("RPG House", "developer"), ("RPG House", "publisher")],
    },
    {
        "appid": "70",
        "name": "Golf",
        "price": 14.99,
        "tags": [("genre", "Simulation", None), ("usertag", "Simulation", 1), ("usertag", "Relaxing", 2)],
        "studios": [("Sim Studio", "developer"), ("Big Pub", "publisher")],
    },
    {
        "appid": "80",
        "name": "Hotel",
        "price": 24.99,
        "tags": [("genre", "Strategy", None), ("usertag", "Strategy", 1), ("feature", "Single-player", None)],
        "studios": [("Strat Inc", "developer"), ("Strat Inc", "publisher")],
    },
    {
        "appid": "90",
        "name": "India",
        "price": 2.99,
        "tags": [
            ("genre", "Action", None),
            ("genre", "Indie", None),
            ("genre", "RPG", None),
            ("genre", "Strategy", None),
            ("usertag", "Action", 1),
            ("usertag", "Indie", 2),
            ("usertag", "RPG", 3),
            ("usertag", "Strategy", 4),
            ("usertag", "Puzzle", 5),
            ("usertag", "Shooter", 6),
            ("usertag", "Open World", 7),
            ("usertag", "Relaxing", 8),
            ("usertag", "Simulation", 9),
            ("usertag", "Multiplayer", 10),
            ("usertag", "Casual", 11),
        ],
        "studios": [("Tiny Dev", "developer"), ("Big Pub", "publisher")],
    },
    {
        "appid": "100",
        "name": "Juliet",
        "price": 0.99,
        "tags": [("genre", "Casual", None)],
        "studios": [("Tiny Dev", "developer")],
    },
    {
        "appid": "110",
        "name": "Kilo",
        "price": 39.99,
        "tags": [("genre", "Action", None), ("usertag", "Action", 1)],
        "studios": [("Big Pub", "developer"), ("Big Pub", "publisher")],
    },
    {
        "appid": "120",
        "name": "Lima",
        "price": None,
        "tags": [("feature", "Single-player", None)],
        "studios": [("Lima Dev", "developer")],
    },
    {
        "appid": "130",
        "name": "Mike",
        "price": 7.99,
        "tags": [("genre", "Indie", None), ("usertag", "Puzzle", 1), ("usertag", "Indie", 2)],
        "studios": [("Indie Co", "developer"), ("Big Pub", "publisher")],
    },
    # Only p8 and p9 played these, so p8 has many games.
    {"appid": "140", "name": "November", "price": 4.99, "tags": [], "studios": []},
    {"appid": "150", "name": "Oscar", "price": 4.99, "tags": [], "studios": []},
    {"appid": "160", "name": "Papa", "price": 4.99, "tags": [], "studios": []},
    {"appid": "170", "name": "Quebec", "price": 4.99, "tags": [], "studios": []},
    {"appid": "180", "name": "Romeo", "price": 4.99, "tags": [], "studios": []},
    {"appid": "190", "name": "Sierra", "price": 4.99, "tags": [], "studios": []},
    {"appid": "200", "name": "Tango", "price": 4.99, "tags": [], "studios": []},
    {"appid": "210", "name": "Uniform", "price": 4.99, "tags": [], "studios": []},
    {"appid": "220", "name": "Victor", "price": 4.99, "tags": [], "studios": []},
]

# (player_id, appid, hours, hours_2w)
PLAYS: list[tuple[str, str, float, float]] = [
    ("u1", "10", 100.0, 2.0),
    ("u1", "20", 20.0, 0.0),
    ("u1", "30", 5.0, 0.0),
    ("u1", "70", 0.5, 0.5),
    ("p1", "10", 50.0, 0.0),
    ("p1", "50", 30.0, 0.0),
    ("p1", "20", 10.0, 0.0),
    ("p2", "10", 5.0, 0.0),
    ("p2", "50", 2.0, 0.0),
    ("p2", "60", 40.0, 0.0),
    ("p2", "30", 12.0, 0.0),
    ("p3", "20", 3.0, 0.0),
    ("p3", "40", 8.0, 0.0),
    ("p3", "90", 1.0, 0.0),
    ("p3", "130", 2.0, 0.0),
    ("p4", "30", 60.0, 0.0),
    ("p4", "60", 25.0, 0.0),
    ("p4", "80", 4.0, 0.0),
    ("p5", "10", 1.0, 0.0),
    ("p5", "30", 2.0, 0.0),
    ("p5", "110", 3.0, 0.0),
    ("p6", "70", 10.0, 0.0),
    ("p6", "80", 2.0, 0.0),
    ("p6", "90", 5.0, 0.0),
    ("p6", "110", 1.0, 0.0),
    ("p7", "40", 4.0, 0.0),
    ("solo", "50", 9.0, 0.0),
    # p8: twelve games.
    ("p8", "140", 90.0, 0.0),
    ("p8", "150", 80.0, 0.0),
    ("p8", "160", 70.0, 0.0),
    ("p8", "170", 60.0, 0.0),
    ("p8", "180", 50.0, 0.0),
    ("p8", "190", 40.0, 0.0),
    ("p8", "200", 30.0, 0.0),
    ("p8", "210", 20.0, 0.0),
    ("p8", "220", 15.0, 0.0),
    ("p8", "80", 6.0, 0.0),
    ("p8", "90", 2.0, 0.0),
    ("p8", "130", 2.0, 0.0),
    ("p9", "140", 3.0, 0.0),
    ("p9", "150", 1.0, 0.0),
]

# (review_id, player_id, appid, text, recommended, votes_up, created_at, aspects)
REVIEWS: list[tuple[str, str, str, str, bool, int, str, list[str]]] = [
    ("r1", "u1", "10", "Great shooter to play with friends, very fun", True, 10, "2015-01-01", ["gameplay", "multiplayer"]),
    ("r2", "p1", "10", "A classic that still holds up today", True, 5, "2015-02-01", ["gameplay"]),
    ("r3", "p2", "60", "Huge open world and a long story", True, 3, "2015-03-01", ["story", "content_volume"]),
    ("r4", "p4", "30", "Too buggy at launch but it improved", False, 1, "2015-04-01", ["stability"]),
    ("r5", "u1", "30", "Loved the characters in this RPG", True, 2, "2015-05-01", ["characters"]),
]

PLAYER_IDS = sorted({player_id for player_id, _, _, _ in PLAYS})


def tag_id(kind: str, name: str) -> str:
    return make_tag(kind, name, None)["tag_id"]


def studio_id(name: str) -> str:
    return make_studio(name, "developer")["studio_id"]


def write_loader_input(directory: Path) -> None:
    """Write the fixture as the JSONL files data.steps.load.load_graph reads."""
    write_jsonl(
        directory / "games.jsonl",
        (
            {
                "appid": game["appid"],
                "name": game["name"],
                "release_date": None,
                "price": game["price"],
                "tags": [make_tag(kind, name, rank) for kind, name, rank in game["tags"]],
                "studios": [make_studio(name, role) for name, role in game["studios"]],
            }
            for game in GAMES
        ),
    )
    write_jsonl(
        directory / "played.jsonl",
        (
            {"player_id": player_id, "appid": appid, "hours": hours, "hours_2w": hours_2w}
            for player_id, appid, hours, hours_2w in PLAYS
        ),
    )
    write_jsonl(
        directory / "reviews.jsonl",
        (
            {
                "review_id": review_id,
                "appid": appid,
                "player_id": player_id,
                "text": text,
                "text_ja": None,
                "recommended": recommended,
                "votes_up": votes_up,
                "created_at": created_at,
            }
            for review_id, player_id, appid, text, recommended, votes_up, created_at, _ in REVIEWS
        ),
    )
    write_jsonl(
        directory / "mentions.jsonl",
        ({"review_id": review[0], "aspects": review[7]} for review in REVIEWS),
    )


class FakeGraphReader:
    """In-memory GraphReader. `shuffle_seed` shuffles the rows of every answer, the way a database
    may return equally ranked rows in any order; the recommenders must not depend on that order."""

    def __init__(self, plays=None, shuffle_seed: int | None = None, reviews=()) -> None:
        self.games = {game["appid"]: game for game in GAMES}
        self.plays = list(PLAYS if plays is None else plays)
        self.reviews = [*REVIEWS, *reviews]  # the added ones are only read by praise()
        self.random = random.Random(shuffle_seed) if shuffle_seed is not None else None
        self.calls: list[str] = []
        self.hours = {(player_id, appid): hours for player_id, appid, hours, _ in self.plays}
        self.hours_2w = {(player_id, appid): hours_2w for player_id, appid, _, hours_2w in self.plays}
        self.players_by_game: dict[str, set[str]] = defaultdict(set)
        self.games_by_player: dict[str, set[str]] = defaultdict(set)
        for player_id, appid, _, _ in self.plays:
            self.players_by_game[appid].add(player_id)
            self.games_by_player[player_id].add(appid)

    def close(self) -> None:
        pass

    def answer(self, rows: list[Any]) -> list[Any]:
        if self.random is not None:
            rows = list(rows)
            self.random.shuffle(rows)
        return rows

    # ---- graph helpers -------------------------------------------------------------------------

    def tag_edges(self, appid: str) -> list[tuple[str, str, str, int | None]]:
        """(tag_id, kind, name, rank) for every HAS_TAG edge of the game."""
        return [(tag_id(kind, name), kind, name, rank) for kind, name, rank in self.games[appid]["tags"]]

    def studio_edges(self, appid: str) -> list[tuple[str, str, str]]:
        """(studio_id, name, role) for every DEVELOPED_BY / PUBLISHED_BY edge of the game."""
        return [(studio_id(name), name, role) for name, role in self.games[appid]["studios"]]

    def game_row(self, appid: str) -> dict[str, Any]:
        game = self.games[appid]
        reviews = [review for review in REVIEWS if review[2] == appid]
        positive = sum(1 for review in reviews if review[4])
        return {
            "appid": appid,
            "name": game["name"],
            "price": game["price"],
            "tags": [
                {"name": name, "rank": rank}
                for _, _, name, rank in self.tag_edges(appid)
                if rank is None or rank <= TAG_MAX_RANK
            ],
            "review_count": len(reviews),
            "recommend_rate": positive / len(reviews) if reviews else None,
            "played_count": len(self.players_by_game[appid]),
        }

    # ---- simple queries ----------------------------------------------------------

    def popular_games(self, limit: int) -> list[dict[str, Any]]:
        self.calls.append("popular_games")
        rows = [self.game_row(appid) for appid in self.games]
        rows.sort(key=lambda row: (-row["played_count"], -row["review_count"], row["appid"]))
        return self.answer(rows[:limit])

    def played_games(self, player_id: str, hide_appids: list[str]) -> list[dict[str, Any]]:
        self.calls.append("played_games")
        rows = [
            {
                "appid": appid,
                "name": self.games[appid]["name"],
                "hours": self.hours[(player_id, appid)],
                "hours_2w": self.hours_2w[(player_id, appid)],
            }
            for appid in self.games_by_player.get(player_id, set())
            if appid not in hide_appids
        ]
        rows.sort(key=lambda row: (-row["hours"], row["appid"]))
        return self.answer(rows)

    # ---- static recommendation paths, written from the formulas -----------------------------------

    def others(self, player_id: str, appid: str) -> set[str]:
        return self.players_by_game[appid] - {player_id}

    def co_play_scores(self, player_id, seed_appids, played_appids, evidence_limit):
        self.calls.append("co_play_scores")
        if not self.games_by_player.get(player_id):  # the Cypher starts from the player's node
            return self.answer([])
        rows = []
        for appid in self.games:
            if appid in played_appids:
                continue
            instances = []
            for seed in seed_appids:
                co_players = len(self.others(player_id, seed) & self.others(player_id, appid))
                if not co_players or seed == appid:  # the Cypher never pairs a seed with itself
                    continue
                seed_players = len(self.others(player_id, seed))
                game_players = len(self.others(player_id, appid))
                instances.append(
                    {
                        "appid": seed,
                        "name": self.games[seed]["name"],
                        "co_players": co_players,
                        "term": co_players / math.sqrt(seed_players * game_players),
                    }
                )
            if instances:
                instances.sort(key=lambda item: (-item["term"], item["appid"]))
                score = 0.0
                for item in instances:  # one by one in this order, as the Cypher adds them
                    score += item["term"]
                rows.append(
                    {
                        "appid": appid,
                        "score": score,
                        "seeds": instances[:evidence_limit],
                    }
                )
        rows.sort(key=lambda row: (-row["score"], row["appid"]))
        return self.answer(rows)

    def concepts(self, appid: str) -> set[str]:
        """Merged tag names of a game: no Feature tags, only edges used for matching."""
        return {
            current_tag_id.split(":", 1)[1]
            for current_tag_id, kind, _, rank in self.tag_edges(appid)
            if kind != "feature" and (rank is None or rank <= TAG_MAX_RANK)
        }

    def concept_label(self, concept: str) -> str:
        """Name of the concept's tag with the smallest tag_id (the genre when there is one)."""
        candidates = sorted(
            (current_tag_id, name)
            for appid in self.games
            for current_tag_id, kind, name, _ in self.tag_edges(appid)
            if kind != "feature" and current_tag_id.split(":", 1)[1] == concept
        )
        return candidates[0][1]

    def concept_table(self, seed_appids, concept_limit):
        """The concept_limit concepts of the seeds with the largest weight(c) > 0, by (-weight, concept)."""
        holders: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for seed in sorted(seed_appids):  # the Cypher's order
            if seed in self.games:
                for concept in self.concepts(seed):
                    holders[concept].append({"appid": seed, "name": self.games[seed]["name"]})
        rows = []
        for concept, held in holders.items():
            document_frequency = sum(1 for appid in self.games if concept in self.concepts(appid))
            weight = len(held) * math.log(len(self.games) / document_frequency)
            if weight > 0:
                name = self.concept_label(concept)
                tag_ids = {
                    current_tag_id
                    for appid in self.games
                    for current_tag_id, kind, _, _ in self.tag_edges(appid)
                    if kind != "feature" and current_tag_id.split(":", 1)[1] == concept
                }
                rows.append(
                    {
                        "concept": concept,
                        "weight": weight,
                        "seed_appid": held[0]["appid"],
                        "seed_name": held[0]["name"],
                        "name": name,
                        "tag_ids": sorted(tag_ids),
                        "holders": held,
                        "document_frequency": document_frequency,
                        "games": len(self.games),
                    }
                )
        rows.sort(key=lambda row: (-row["weight"], row["concept"]))
        return rows[:concept_limit]

    def tag_concepts(self, seed_appids, concept_limit):
        self.calls.append("tag_concepts")
        return self.answer(self.concept_table(seed_appids, concept_limit))

    def tag_concept_scores(self, concepts, played_appids, evidence_limit):
        self.calls.append("tag_concept_scores")
        rows = []
        for appid in self.games:
            if appid in played_appids:
                continue
            own = self.concepts(appid)
            instances = [
                {
                    "concept": concept["concept"],
                    "name": concept["name"],
                    "seed_appid": concept["seed_appid"],
                    "seed_name": concept["seed_name"],
                    "term": concept["weight"] / math.sqrt(len(own)),
                }
                for concept in concepts
                if concept["concept"] in own
            ]
            if instances:
                instances.sort(key=lambda item: (-item["term"], item["concept"]))
                score = 0.0
                for item in instances:  # one by one in this order, as the Cypher adds them
                    score += item["term"]
                rows.append(
                    {
                        "appid": appid,
                        "score": score,
                        "concept_count": len(own),
                        "matches": instances[:evidence_limit],
                        "matched": [item["concept"] for item in instances],
                    }
                )
        rows.sort(key=lambda row: (-row["score"], row["appid"]))
        return self.answer(rows)

    def studio_roles(self, appid: str) -> dict[str, str]:
        """studio_id -> "developer" if the game has DEVELOPED_BY to it, else "publisher"."""
        roles: dict[str, str] = {}
        for current_studio_id, _, role in self.studio_edges(appid):
            if roles.get(current_studio_id) != "developer":
                roles[current_studio_id] = role
        return roles

    def studio_scores(self, seed_appids, played_appids, developer_weight, publisher_weight, evidence_limit):
        self.calls.append("studio_scores")
        names = {sid: name for appid in self.games for sid, name, _ in self.studio_edges(appid)}
        titles: dict[str, set[str]] = defaultdict(set)
        for appid in self.games:
            for current_studio_id in self.studio_roles(appid):
                titles[current_studio_id].add(appid)
        rows = []
        for appid in self.games:
            if appid in played_appids:
                continue
            game_roles = self.studio_roles(appid)
            links = []
            for seed in seed_appids:
                seed_roles = self.studio_roles(seed)
                options = []
                for current_studio_id in set(seed_roles) & set(game_roles):
                    both_developed = seed_roles[current_studio_id] == game_roles[current_studio_id] == "developer"
                    role_weight = developer_weight if both_developed else publisher_weight
                    term = role_weight / math.log(2 + len(titles[current_studio_id]))
                    options.append((-term, current_studio_id))
                if options:
                    negative_term, best = min(options)
                    links.append(
                        {
                            "studio_id": best,
                            "studio": names[best],
                            "seed_role": seed_roles[best],
                            "game_role": game_roles[best],
                            "titles": len(titles[best]),
                            "term": -negative_term,
                            "seed_appid": seed,
                            "seed_name": self.games[seed]["name"],
                        }
                    )
            if links:
                links.sort(key=lambda link: (-link["term"], link["seed_appid"]))
                rows.append(
                    {
                        "appid": appid,
                        "score": sum(link["term"] for link in links),
                        "links": links[:evidence_limit],
                    }
                )
        rows.sort(key=lambda row: (-row["score"], row["appid"]))
        return self.answer(rows)

    def game_popularity(self, player_id, played_appids):
        self.calls.append("game_popularity")
        rows = [
            {"appid": appid, "players": len(self.others(player_id, appid))}
            for appid in self.games
            if appid not in played_appids
        ]
        rows.sort(key=lambda row: (-row["players"], row["appid"]))
        return self.answer(rows)

    def studios_of(self, appids):
        self.calls.append("studios_of")
        rows = {}
        for appid in sorted(appids):
            for current_id, name, _ in self.studio_edges(appid):
                row = rows.setdefault(current_id, {"studio_id": current_id, "studio": name, "appids": []})
                if appid not in row["appids"]:
                    row["appids"].append(appid)
        for current_id, row in rows.items():
            row["titles"] = sum(any(edge[0] == current_id for edge in self.studio_edges(appid)) for appid in self.games)
        return self.answer(sorted(rows.values(), key=lambda row: (-len(row["appids"]), row["studio_id"])))

    def most_players(self, appids):
        self.calls.append("most_players")
        return max((len(self.players_by_game[appid]) for appid in appids), default=0)

    def praise(self, player_id):
        self.calls.append("praise")
        reviews = defaultdict(int)
        for _, author, appid, _, recommended, _, _, aspects in self.reviews:
            if recommended and author != player_id:
                for aspect in aspects:
                    reviews[appid, aspect] += 1
        return self.answer(
            [
                {"appid": appid, "aspect": aspect, "name": aspect, "name_ja": SEED_ASPECTS[aspect], "reviews": count}
                for (appid, aspect), count in sorted(reviews.items())
            ]
        )

    def games_by_appids(self, appids):
        self.calls.append("games_by_appids")
        return [self.game_row(appid) for appid in appids if appid in self.games]

    # ---- reviews and players ---------------------------------------------------------------------

    def top_reviews(self, appid: str, limit: int) -> list[dict[str, Any]]:
        self.calls.append("top_reviews")
        rows = [
            {
                "text": text,
                "text_ja": None,
                "recommended": recommended,
                "votes_up": votes_up,
                "created_at": created_at,
                "hours": self.hours.get((player_id, appid)),
                "review_id": review_id,
            }
            for review_id, player_id, review_appid, text, recommended, votes_up, created_at, _ in REVIEWS
            if review_appid == appid and len(text) > 10
        ]
        rows.sort(key=lambda row: (-row["votes_up"], row["review_id"]))
        for row in rows:
            row.pop("review_id")
        return rows[:limit]

    def sample_players(self, limit: int) -> list[dict[str, Any]]:
        self.calls.append("sample_players")
        rows = [
            {"player_id": player_id, "played_count": len(appids)}
            for player_id, appids in sorted(self.games_by_player.items())
            if len(appids) >= 3
        ]
        return rows[:limit]

    def all_play_records(self) -> list[tuple[str, str, float]]:
        return [(player_id, appid, hours) for player_id, appid, hours, _ in self.plays]

    def tag_ids_by_game(self) -> dict[str, set[str]]:
        return {
            appid: {edge[0] for edge in self.tag_edges(appid) if edge[3] is None or edge[3] <= TAG_MAX_RANK}
            for appid in self.games
        }

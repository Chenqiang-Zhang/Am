"""What the dialogue screen shows for a turn: names, graph evidence, condition checks and game facts.

The shapes follow app/web/src/types/dialogue.ts. Both the dialogue API (dialogue.py) and the replay of recorded
evaluation dialogues (app/web/scripts/build_dialogue_mock.py) build their turns here, so the screen reads one
format.
"""

import html
import json
from pathlib import Path

from utils.graph_reader import GraphReader

from .chat_questioner import QuestionCatalog, _weights
from .chat_state import Candidate, ChatState, attribute_kind, attribute_value, tag_key
from .models import Lang
from .presenters import build_image_url, build_store_url

TAG_NAMES_JA = Path(__file__).resolve().parents[2] / "eval" / "crs" / "tag_names_ja.json"
TOP_TAG_RANK = 5
ALTERNATIVES = 3  # runner-up questions shown next to the one asked


class Names:
    """Display names of games, tag groups and studios, loaded once from the graph."""

    def __init__(self, reader: GraphReader, tag_names_ja: Path = TAG_NAMES_JA) -> None:
        # UCSD's names keep HTML entities ("Painkiller Hell &amp; Damnation"): shown unescaped
        self.games = {row["appid"]: {**row, "name": html.unescape(row["name"]) if row["name"] else row["name"]}
                      for row in reader.query("MATCH (g:Game) RETURN g.appid AS appid, g.name AS name, g.price AS price")}
        self.tags: dict[str, str] = {}
        self.tag_by_id: dict[str, str] = {}
        for row in reader.query("MATCH (t:Tag) RETURN t.tag_id AS tag_id, t.name AS name ORDER BY tag_id"):
            # a group's label is its user tag's name when it has one, as players know the tag by that name
            row = {**row, "name": html.unescape(row["name"] or "")}
            self.tag_by_id[row["tag_id"]] = row["name"]
            key = tag_key(row["tag_id"])
            if key not in self.tags or row["tag_id"].startswith("usertag:"):
                self.tags[key] = row["name"]
        self.studios = {row["studio_id"]: html.unescape(row["name"] or "") for row in reader.query(
            "MATCH (s:Studio) WHERE s.studio_id <> '' RETURN s.studio_id AS studio_id, s.name AS name")}
        # Japanese names of the tag groups the evaluation's openings use (translated, then fixed by hand)
        self.tags_ja: dict[str, str] = {}
        if tag_names_ja.exists():
            self.tags_ja = {key: names["ja"] for key, names in json.loads(tag_names_ja.read_text("utf-8")).items()
                            if names.get("ja")}

    def game(self, appid: str) -> dict:
        row = self.games.get(appid, {})
        return {"appid": appid, "name": row.get("name") or appid}

    def tag(self, key: str, lang: Lang = "en") -> str:
        if lang == "ja" and key in self.tags_ja:
            return self.tags_ja[key]
        return self.tags.get(key, attribute_value(key))

    def attribute(self, key: str, lang: Lang = "en") -> dict:
        kind = attribute_kind(key)
        value = attribute_value(key)
        if kind == "price":
            label = f"${float(value):g}"
        elif kind == "studio":
            label = self.studios.get(value, value)
        else:
            label = self.tag(key, lang)
        return {"key": key, "kind": kind, "label": label}

    def evidence(self, item: dict, lang: Lang = "en") -> dict:
        path = item["path"]
        bridge = item.get("bridge_id")
        if path == "tag":
            label = self.tag(tag_key(bridge), lang) if lang == "ja" and bridge else self.tag_by_id.get(bridge, bridge)
        elif path == "anchor_tag":
            label = self.tag(bridge, lang) if bridge else ""
        elif path == "studio":
            label = self.studios.get(bridge, bridge)
        else:
            label = ""
        result = {"path": path, "label": label, "share": round(item.get("share") or 0.0, 4)}
        if item.get("anchor_appid"):
            result["anchor"] = self.game(item["anchor_appid"])
        if item.get("count") is not None:
            result["count"] = item["count"]
        return result


GAME_INFO_QUERY = """
UNWIND $appids AS id
MATCH (g:Game {appid: id})
CALL {
  WITH g
  OPTIONAL MATCH (g)<-[p:PLAYED]-(:Player)
  RETURN count(p) AS players, percentileCont(p.hours, 0.5) AS median_hours
}
CALL {
  WITH g
  OPTIONAL MATCH (r:Review)-[:ABOUT]->(g)
  RETURN count(r.recommended) AS rated, sum(CASE WHEN r.recommended THEN 1 ELSE 0 END) AS positive,
         count(CASE WHEN r.text IS NOT NULL AND size(r.text) > 10 THEN 1 END) AS readable
}
RETURN g.appid AS appid, g.release_date AS released, players, median_hours, rated, positive, readable,
       [(g)-[:DEVELOPED_BY]->(s:Studio) WHERE s.studio_id <> '' | s.name] AS developers,
       [(g)-[ht:HAS_TAG]->(t:Tag) WHERE ht.rank IS NOT NULL AND ht.rank <= $top_rank | {rank: ht.rank, name: t.name}]
         AS top_tags
"""


def game_info(reader: GraphReader, appids: list[str]) -> dict[str, dict]:
    """What a card shows about a game besides the evidence: developers, year, play and review numbers, top tags."""
    if not appids:
        return {}
    info = {}
    for row in reader.query(GAME_INFO_QUERY, appids=sorted(set(appids)), top_rank=TOP_TAG_RANK):
        info[row["appid"]] = {
            "developers": sorted(set(row["developers"])),
            "year": int(row["released"][:4]) if row["released"] else None,
            "players": row["players"],
            "median_hours": round(row["median_hours"], 1) if row["median_hours"] is not None else None,
            "reviews": row["rated"],
            "positive": round(row["positive"] / row["rated"], 3) if row["rated"] else None,
            # what GET /games/{appid}/reviews can show: it leaves out texts of 10 characters or fewer
            "readable_reviews": row["readable"],
            "top_tags": [tag["name"] for tag in sorted(row["top_tags"], key=lambda tag: tag["rank"])],
        }
    return info


def checks(appid: str, state: ChatState, price: float | None, catalog: QuestionCatalog, names: Names,
           lang: Lang = "en") -> list[dict]:
    """Each condition of the state, and whether this game meets it (by the questioner's catalog). A tentative
    condition (read from free text) can be unmet: G-tier then shows the games that meet most of them."""
    result = [{"kind": "include", "attribute": names.attribute(key, lang), "ok": catalog.meets(appid, key, state),
               "tentative": key in state.tentative}
              for key in state.include]
    result += [{"kind": "exclude", "attribute": names.attribute(key, lang), "ok": not catalog.has(appid, key),
                "tentative": False}
               for key in state.exclude]
    low, high = state.min_price, state.max_price
    if low is not None or high is not None:
        ok = price is not None and (high is None or price <= high) and (low is None or price > low)
        result.append({"kind": "budget", "min": low, "max": high, "ok": ok})
    return result


def state_view(state: ChatState, names: Names, lang: Lang = "en") -> dict:
    return {
        "include": [names.attribute(key, lang) for key in state.include],
        "exclude": [names.attribute(key, lang) for key in state.exclude],
        "anchors": [names.game(appid) for appid in state.anchors],
        "relation": state.relation,
        "max_price": state.max_price,
        "min_price": state.min_price,
        "tentative": list(state.tentative),
        "tentative_relation": state.tentative_relation,
    }


def candidate_view(candidate: Candidate, state: ChatState, catalog: QuestionCatalog, names: Names,
                   info: dict[str, dict], lang: Lang = "en", is_target: bool = False) -> dict:
    game = names.games.get(candidate.appid, {})
    return {
        "appid": candidate.appid,
        "name": game.get("name") or candidate.appid,
        "image_url": build_image_url(candidate.appid),
        "store_url": build_store_url(candidate.appid),
        "price": game.get("price"),
        "score": round(candidate.score, 4),
        "is_target": is_target,
        "evidence": [names.evidence(item.model_dump(), lang) for item in candidate.evidence],
        "checks": checks(candidate.appid, state, game.get("price"), catalog, names, lang),
        "info": info.get(candidate.appid),
    }


def question_why(question: str, pool: list[Candidate], entropy: dict[str, float], catalog: QuestionCatalog,
                 names: Names, lang: Lang = "en") -> dict:
    """Why this question: how the pool splits on it (weighted by the retrieval scores), and the runner-ups."""
    weights = _weights(pool) if pool else []
    has = [catalog.has(candidate.appid, question) for candidate in pool]
    return {
        "pool": len(pool),
        "yes": sum(has),
        "no": len(pool) - sum(has),
        "share": round(sum(w for w, h in zip(weights, has) if h), 4),
        "entropy": round(entropy.get(question, 0.0), 4),
        "alternatives": [
            {"attribute": names.attribute(key, lang), "entropy": round(value, 4)}
            for key, value in entropy.items() if key != question
        ][:ALTERNATIVES],
    }

"""The B layer's simulated user says its opening in Japanese (B_PLAN.md).

The opening is the same as in E1, two tags and, in an anchor layer, a game and its relation, but written as
one sentence from fixed templates and the Japanese tag names in tag_names_ja.json. Titles stay as in the graph
(English), cleaned of marks. Which template a dialogue uses is decided by hash, so a seed changes it.
"""

import hashlib
import json
import re
from pathlib import Path

from app.api.chat_state import Relation

TAG_NAMES_PATH = Path("eval/crs/tag_names_ja.json")

TEMPLATES: dict[str | None, tuple[str, ...]] = {
    None: (
        "{a}で{b}のゲームを探してる",
        "{a}と{b}が入ってるゲームがやりたい",
        "{a}系で、{b}なやつある？",
        "{b}の{a}ゲームを教えて",
    ),
    "similar": (
        "{game}に似てて、{a}で{b}のゲーム",
        "{game}みたいな感じの、{a}と{b}のやつ",
        "{game}が好きだった。{a}で{b}なのを探してる",
    ),
    "same_developer": (
        "{game}の開発元が作った、{a}で{b}のゲーム",
        "{game}と同じ会社の作品で、{a}と{b}のやつ",
        "{game}を作ったスタジオのほかのゲームで、{a}系の{b}",
    ),
    "co_played": (
        "{game}をやってる人がよく遊んでる、{a}で{b}のゲーム",
        "{game}のプレイヤーに人気の、{a}と{b}のやつ",
        "{game}好きの人がほかにやってる、{a}な{b}ゲーム",
    ),
}


def load_tag_names(path: Path = TAG_NAMES_PATH) -> dict[str, str]:
    return {key: entry["ja"] for key, entry in json.loads(path.read_text(encoding="utf-8")).items()}


def clean_title(title: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[™®©]", "", title.replace("&amp;", "&"))).strip()


def choose(options: tuple[str, ...], key: str) -> str:
    return options[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(options)]


def opening_text(player_id: str, seed: int, tags: list[str], tag_names: dict[str, str],
                 title: str | None = None, relation: Relation | None = None) -> str:
    """One Japanese sentence stating two tags and, if given, a game and its relation."""
    a, b = (tag_names[key] for key in tags[:2])
    template = choose(TEMPLATES[relation if title else None], f"b-open:{seed}:{player_id}")
    return template.format(a=a, b=b, game=clean_title(title or ""))

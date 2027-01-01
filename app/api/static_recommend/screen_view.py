"""What the screen shows for a static recommendation: a game's card, and the path its games were searched along."""

import html
from typing import Any

from pydantic import BaseModel

from app.api.graph_queries import GameRow, TagLabel
from app.api.schemas import Evidence, EvidencePath, GraphPath, GraphWalk, Lang, Reason, Recommendation
from app.api.static_recommend.choose_path import Plan
from app.api.static_recommend.explain_games import aspect_label
from app.api.static_recommend.read_player import Player
from app.api.static_recommend.search_games import CONDITION_REACH, Found
from app.api.steam_urls import build_image_url, build_store_url

DISPLAY_TAG_LIMIT = 6

STEPS: dict[Lang, dict[GraphWalk, list[str]]] = {
    "ja": {
        "peer": ["遊んだゲーム", "同じゲームを遊んだ人", "その人たちが遊ぶゲーム"],
        "tag": ["遊んだゲーム", "そのタグ", "同じタグを持つゲーム"],
        "studio": ["遊んだゲーム", "作った・売った会社", "同じ会社のゲーム"],
        "review": ["遊んだゲーム", "レビューでほめられている点", "同じ点がほめられているゲーム"],
    },
    "en": {
        "peer": ["Games you played", "Others who played them", "What they play"],
        "tag": ["Games you played", "Their tags", "Games with the same tags"],
        "studio": ["Games you played", "Their developers and publishers", "Other games of theirs"],
        "review": ["Games you played", "What reviews praise", "Games praised for the same"],
    },
}
PATTERNS: dict[GraphWalk, str] = {
    "peer": "(me:Player)-[:PLAYED]->(:Game)<-[:PLAYED]-(:Player)-[:PLAYED]->(g:Game)",
    "tag": "(me:Player)-[:PLAYED]->(:Game)-[:HAS_TAG]->(:Tag)<-[:HAS_TAG]-(g:Game)",
    "studio": "(me:Player)-[:PLAYED]->(:Game)-[:DEVELOPED_BY|PUBLISHED_BY]->(:Studio)<-[:DEVELOPED_BY|PUBLISHED_BY]-(g:Game)",
    "review": "(me:Player)-[:PLAYED]->(:Game)<-[:ABOUT]-(:Review)-[:MENTIONS]->(:Aspect)<-[:MENTIONS]-(:Review)-[:ABOUT]->(g:Game)",
}


# language -> walk -> the games it leads to, and what its score orders them by
WALK_WORDS: dict[Lang, dict[GraphWalk, tuple[str, str]]] = {
    "ja": {
        "peer": ("同じゲームを遊んだ人たちが遊ぶゲーム", "遊んだ人の重なりが大きい順"),
        "tag": ("遊んだゲームと同じタグを持つゲーム", "タグの近い順"),
        "studio": ("遊んだゲームと同じ会社のゲーム", "つながりの強い順"),
        "review": ("遊んだゲームと同じ点がほめられているゲーム", "ほめられている点の近い順"),
    },
    "en": {
        "peer": ("games played by people who played the same games", "how much their players overlap"),
        "tag": ("games that share tags with the ones you played", "how close their tags are"),
        "studio": ("games from the studios of the ones you played", "how strong the link is"),
        "review": ("games praised for the same points as the ones you played", "how close those points are"),
    },
}


def describe_path(player: Player, plan: Plan, found: list[Found], reached: int, lang: Lang) -> GraphPath:
    """`reached`: how many games the walk leads to."""
    japanese = lang == "ja"
    conditions, wanted, patterns = [], [], [PATTERNS[plan.walk]]
    if plan.tags:
        names = {c["concept"]: c["name"] for c in player.concepts}
        labels = [names[tag] for tag in plan.tags]
        conditions.append(f"タグ: {'、'.join(labels)} のどれか" if japanese else f"Any of the tags {', '.join(labels)}")
        wanted.append(f"{'か'.join(f'「{label}」' for label in labels)}のタグを持つ" if japanese else f"are tagged {' or '.join(labels)}")
        patterns.append(f"(g)-[:HAS_TAG]->(:Tag {' | '.join(plan.tags)})")
    if plan.same_studio:
        conditions.append("遊んだゲームと同じ会社" if japanese else "From a studio you have played")
        wanted.append("遊んだゲームと同じ会社の" if japanese else "come from a studio you have played")
        patterns.append("(g)-[:DEVELOPED_BY|PUBLISHED_BY]->(:Studio)<-[:DEVELOPED_BY|PUBLISHED_BY]-(:Game)<-[:PLAYED]-(me)")
    if plan.aspects:
        points = {row["aspect"]: aspect_label(row, lang) for row, _ in player.praised_points()}
        labels = [points[aspect] for aspect in plan.aspects]
        conditions.append(f"レビューで{'か'.join(labels)}がほめられている" if japanese else f"Praised for {' or '.join(labels)}")
        wanted.append(f"レビューで{'か'.join(labels)}がほめられている" if japanese else f"are praised for {' or '.join(labels)}")
        patterns.append(f"(g)<-[:ABOUT]-(:Review)-[:MENTIONS]->(:Aspect {' | '.join(plan.aspects)})")
    names_of = {game["appid"]: game["name"] for game in player.games}
    return GraphPath(
        walk=plan.walk,
        source="default" if not plan.chosen else "composed" if plan.conditions else "candidate",
        grounds=[names_of[appid] for appid in plan.grounds],
        taste=plan.taste.get(lang),
        steps=STEPS[lang][plan.walk],
        conditions=conditions,
        explanation=explain_path(plan, wanted, found, reached, lang),
        pattern=", ".join(patterns),
        on_path=sum(item.source == "path" for item in found),
    )


def explain_path(plan: Plan, wanted: list[str], found: list[Found], reached: int, lang: Lang) -> str:
    """What was done to get this list, from the list itself."""
    count = {source: sum(item.source == source for item in found) for source in ("path", "walk", "popular")}
    games, order = WALK_WORDS[lang][plan.walk]
    best = min(reached, CONDITION_REACH)
    if lang == "ja":
        if not reached:
            text = f"{games}が見つからなかったので、人気のゲームを並べています。"
        elif not wanted:
            text = f"{games}を、{order}に並べています。"
        elif not count["path"]:
            text = f"{games}の上位{best}本には、{'、'.join(wanted)}ものがなかったので、{order}に並べています。"
        else:
            text = f"{games}の上位{best}本から、{'、'.join(wanted)}{count['path']}本を先に並べています。"
            text += f"残りは{order}です。" if count["walk"] else ""
        return text + (f"最後の{count['popular']}本は、足りない分を人気のゲームで補ったものです。" if reached and count["popular"] else "")
    if not reached:
        text = f"There were no {games}, so these are popular games."
    elif not wanted:
        text = f"These are {games}, ordered by {order}."
    elif not count["path"]:
        text = f"None of the top {best} {games} {' and '.join(wanted)}, so they are ordered by {order}."
    else:
        text = f"From the top {best} {games}, the {count['path']} that {' and '.join(wanted)} come first."
        text += f" The rest are ordered by {order}." if count["walk"] else ""
    return text + (f" The last {count['popular']} are popular games that fill the list." if reached and count["popular"] else "")


def display_tag_labels(tags: list[TagLabel]) -> list[str]:
    ordered = sorted(tags, key=lambda tag: (tag["rank"] is not None, tag["rank"] or 0, tag["name"]))
    labels = [tag["name"] for tag in ordered]
    return list(dict.fromkeys(labels))[:DISPLAY_TAG_LIMIT]


def build_recommendation(
    game: GameRow,
    score: float,
    reasons: list[Reason],
    explanation: str,
    evidence: list[Evidence] | None = None,
    contributions: dict[EvidencePath, float] | None = None,
) -> Recommendation:
    return Recommendation(
        appid=game["appid"],
        name=game["name"],
        image_url=build_image_url(game["appid"]),
        store_url=build_store_url(game["appid"]),
        price=game["price"],
        tags=display_tag_labels(game["tags"]),
        review_count=game["review_count"],
        recommend_rate=game["recommend_rate"],
        score=score,
        reasons=reasons,
        explanation=explanation,
        evidence=evidence,
        contributions=contributions,
    )


def plain(value: Any) -> Any:
    """The answer with "&amp;" as "&": the names of some games and studios are stored with HTML codes."""
    if isinstance(value, str):
        return html.unescape(value)
    if isinstance(value, list):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, BaseModel):
        return type(value).model_validate(plain(value.model_dump()))
    return value

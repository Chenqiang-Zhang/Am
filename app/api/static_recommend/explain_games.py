"""Why a game is recommended: the path instances behind its score, and a sentence that states nothing but them."""

from collections.abc import Collection, Mapping
from typing import Any

from app.api.graph_queries import TagConcept, tag_term
from app.api.schemas import Evidence, GraphWalk, Lang, Reason
from app.api.static_recommend.choose_path import Plan
from app.api.static_recommend.read_player import Player, generic_tags
from app.api.static_recommend.search_games import EVIDENCE_PER_PATH, Condition, Found

# Totals that agree to this many decimals are ties, ordered by appid.
SCORE_DECIMALS = 12

POPULAR_EXPLANATION: dict[Lang, str] = {"ja": "遊んだプレイヤーが多いゲーム", "en": "Played by many players"}

STUDIO_EXPLANATIONS: dict[Lang, dict[tuple[str | None, str | None], str]] = {
    "en": {
        ("developer", "developer"): "Developed by {studio}, the developer of {seed}",
        ("publisher", "publisher"): "Published by {studio}, the publisher of {seed}",
        ("developer", "publisher"): "Published by {studio}, the developer of {seed}",
        ("publisher", "developer"): "Developed by {studio}, the publisher of {seed}",
    },
    "ja": {
        ("developer", "developer"): "『{seed}』の開発元 {studio} が開発したゲーム",
        ("publisher", "publisher"): "『{seed}』の販売元 {studio} が販売したゲーム",
        ("developer", "publisher"): "『{seed}』の開発元 {studio} が販売したゲーム",
        ("publisher", "developer"): "『{seed}』の販売元 {studio} が開発したゲーム",
    },
}


def tag_anchor(row: Mapping[str, Any], concepts: Mapping[str, TagConcept], generic: Collection[str] = ()) -> str:
    """The played game a tag reason is about: the one with the largest part of the game's tag score. Each matched
    concept's term is split equally among the played games that have it. Only games that have one of the listed
    instances (the row's matches) outside `generic` are candidates, so that the reason can state a tag that is not
    generic; when none has one, every game with a matched concept is. Ties (totals that agree to SCORE_DECIMALS
    decimals) go to the smaller appid as a string ("102700" before "20")."""
    totals: dict[str, float] = {}
    for concept in row["matched"]:
        holders = concepts[concept]["holders"]
        part = tag_term(concepts[concept]["weight"], row["concept_count"]) / len(holders)
        for holder in holders:
            totals[holder["appid"]] = totals.get(holder["appid"], 0.0) + part
    specific = set()
    for match in row["matches"]:
        if match["concept"] not in generic:
            for holder in concepts[match["concept"]]["holders"]:
                specific.add(holder["appid"])
    candidates = [appid for appid in totals if appid in specific]
    if not candidates:
        candidates = list(totals)
    return min(candidates, key=lambda appid: (-round(totals[appid], SCORE_DECIMALS), appid))


def build_evidence(walk: GraphWalk, row: Mapping[str, Any], concepts: Mapping[str, TagConcept], anchor: str | None) -> list[Evidence]:
    """The path instances behind one game's score. A tag instance names the anchor seed (tag_anchor) if the anchor has
    the tag, else the first seed that has it."""
    if walk == "peer":
        return peer_evidence(row)
    if walk == "studio":
        return studio_evidence(row)
    return [with_anchor(item, concepts, anchor) for item in tag_evidence(row)]


def with_anchor(item: Evidence, concepts: Mapping[str, TagConcept], anchor: str | None) -> Evidence:
    """A tag instance with the anchor as its seed if the anchor has the tag."""
    for holder in concepts[item.bridge_id]["holders"]:
        if holder["appid"] == anchor:
            return item.model_copy(update={"seed_appid": holder["appid"], "seed_name": holder["name"]})
    return item


def peer_evidence(row: Mapping[str, Any]) -> list[Evidence]:
    return [
        Evidence(
            path="peer",
            seed_appid=seed["appid"],
            seed_name=seed["name"],
            count=seed["co_players"],
            share=seed["term"] / row["score"],
        )
        for seed in row["seeds"]
    ]


def tag_evidence(row: Mapping[str, Any]) -> list[Evidence]:
    return [
        Evidence(
            path="tag",
            seed_appid=match["seed_appid"],
            seed_name=match["seed_name"],
            bridge_id=match["concept"],
            bridge_name=match["name"],
            share=match["term"] / row["score"],
        )
        for match in row["matches"]
    ]


def studio_evidence(row: Mapping[str, Any]) -> list[Evidence]:
    return [
        Evidence(
            path="studio",
            seed_appid=link["seed_appid"],
            seed_name=link["seed_name"],
            bridge_id=link["studio_id"],
            bridge_name=link["studio"],
            count=link["titles"],
            seed_role=link["seed_role"],
            candidate_role=link["game_role"],
            share=link["term"] / row["score"],
        )
        for link in row["links"]
    ]


def describe_evidence(
    evidence: list[Evidence], lang: Lang, anchor: str | None = None, generic: Collection[str] = ()
) -> tuple[list[Reason], str]:
    """Reason chips and sentence written from the evidence of one path. Tags are stated with one seed:
    the anchor (tag_anchor) if a tag instance names it, else the seed of the first tag instance. Of that
    seed's instances, tags in `generic` are left out unless all of them are generic (other tags the seed
    shares with the game but that are not among the instances do not count). Studios are stated with
    their role for both games. Player counts have thousands separators."""
    if not evidence:
        return [], POPULAR_EXPLANATION[lang]
    first = evidence[0]
    japanese = lang == "ja"
    if first.path == "peer":
        explanation = (
            f"『{first.seed_name}』を遊んだ他のプレイヤーのうち {first.count:,}人が、このゲームも遊んでいます"
            if japanese
            else f"{other_players(first.count)} who played {first.seed_name} also played this game"
        )
        return [Reason(kind="game", label=first.seed_name)], explanation
    if first.path == "tag":
        tags_by_seed: dict[str | None, list[Evidence]] = {}
        for item in evidence:
            tags_by_seed.setdefault(item.seed_appid, []).append(item)
        stated = tags_by_seed.get(anchor) or tags_by_seed[first.seed_appid]
        stated = [item for item in stated if item.bridge_id not in generic] or stated
        seed, tags = stated[0].seed_name, [item.bridge_name for item in stated]
        explanation = (
            f"『{seed}』と共通するタグ: {'、'.join(tags)}" if japanese else f"Shares {', '.join(tags)} with {seed}"
        )
        return [Reason(kind="game", label=seed)] + [Reason(kind="tag", label=tag) for tag in tags], explanation
    if first.path == "studio":
        template = STUDIO_EXPLANATIONS[lang][(first.seed_role, first.candidate_role)]
        explanation = template.format(studio=first.bridge_name, seed=first.seed_name)
        return [Reason(kind="game", label=first.seed_name), Reason(kind="studio", label=first.bridge_name)], explanation
    if japanese:
        explanation = f"他のプレイヤー {first.count:,}人が遊んでいるゲーム" if first.count else "まだ他のプレイヤーが遊んでいないゲーム"
    else:
        explanation = f"Played by {other_players(first.count)}" if first.count else "No other player has played this game yet"
    return [], explanation


def other_players(count: int | None) -> str:
    return "1 other player" if count == 1 else f"{count:,} other players"


class ReasonWriter:
    """Reasons that state nothing but path instances: the walk's, then those of the conditions."""

    def __init__(self, player: Player, plan: Plan, rows: dict, conditions: list[Condition], lang: Lang) -> None:
        self.plan, self.rows, self.conditions, self.lang = plan, rows, conditions, lang
        self.concepts = {concept["concept"]: concept for concept in player.concepts}
        self.generic = generic_tags(player.concepts)

    def write(self, item: Found) -> tuple[list[Reason], str, list[Evidence]]:
        if item.source == "popular":
            evidence = [Evidence(path="popular", count=item.players)]
            return *describe_evidence(evidence, self.lang), evidence
        reasons, text, evidence = self.walk_reason(item)
        if item.source == "path":
            for condition in self.conditions:
                more_reasons, more_text, more_evidence = self.condition_reason(condition, item.appid)
                reasons += [reason for reason in more_reasons if reason not in reasons]
                text += more_text
                evidence += more_evidence
        return reasons, text, evidence

    def walk_reason(self, item: Found) -> tuple[list[Reason], str, list[Evidence]]:
        row = self.rows[item.appid]
        if self.plan.walk == "review":
            points = row["points"][:EVIDENCE_PER_PATH]
            evidence = [self.praise_evidence(point, point["term"] / row["score"]) for point in points]
            seed = points[0]["seed_name"]
            labels = [e.bridge_name for e in evidence if e.seed_name == seed]
            text = (
                f"『{seed}』と同じく、レビューで{'・'.join(labels)}がほめられています"
                if self.lang == "ja"
                else f"Reviews praise its {' and '.join(labels)}, as they do for {seed}"
            )
            return [Reason(kind="game", label=seed)] + [Reason(kind="aspect", label=x) for x in labels], text, evidence
        anchor = None
        if self.plan.walk == "tag":
            anchor = tag_anchor(row, self.concepts, self.generic)
        evidence = build_evidence(self.plan.walk, row, self.concepts, anchor)
        reasons, text = describe_evidence(evidence, self.lang, anchor, self.generic)
        return reasons, text, evidence

    def condition_reason(self, condition: Condition, appid: str) -> tuple[list[Reason], str, list[Evidence]]:
        """The instances that show the game meets the condition. They carry no share of the score."""
        row, japanese = condition.rows[appid], self.lang == "ja"
        if condition.kind == "tag":
            labels = [m["name"] for m in row["matches"]]
            evidence = [
                Evidence(path="tag", seed_appid=m["seed_appid"], seed_name=m["seed_name"], bridge_id=m["concept"], bridge_name=x)
                for m, x in zip(row["matches"], labels)
            ]
            text = f"。好みに合うタグ: {'、'.join(labels)}" if japanese else f". Tags you like: {', '.join(labels)}"
            return [Reason(kind="tag", label=label) for label in labels], text, evidence
        if condition.kind == "studio":
            link = row["links"][0]
            evidence = [
                Evidence(
                    path="studio", seed_appid=link["seed_appid"], seed_name=link["seed_name"], bridge_id=link["studio_id"],
                    bridge_name=link["studio"], count=link["titles"], seed_role=link["seed_role"], candidate_role=link["game_role"],
                )
            ]
            text = (
                f"。『{link['seed_name']}』と同じ {link['studio']} のゲームです"
                if japanese
                else f". From {link['studio']}, like {link['seed_name']}"
            )
            return [Reason(kind="studio", label=link["studio"])], text, evidence
        evidence = [self.praise_evidence(point, 0.0) for point in row["points"]]
        labels = [item.bridge_name for item in evidence]
        text = (
            f"。レビューで{'・'.join(labels)}がほめられています" if japanese else f". Reviews praise its {' and '.join(labels)}"
        )
        return [Reason(kind="aspect", label=label) for label in labels], text, evidence

    def praise_evidence(self, point: dict[str, Any], share: float) -> Evidence:
        return Evidence(
            path="review", seed_appid=point.get("seed_appid"), seed_name=point.get("seed_name"),
            bridge_id=point["aspect"], bridge_name=aspect_label(point, self.lang), count=point["reviews"], share=share,
        )


def aspect_label(row: Any, lang: Lang) -> str:
    if lang == "ja" and row["name_ja"]:
        return row["name_ja"]
    return row["name"].replace("_", " ") or row["aspect"]

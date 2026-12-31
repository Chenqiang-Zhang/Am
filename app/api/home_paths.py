"""Home recommendations along one path of the graph, which the LLM picks for each player.

The LLM sees what the graph knows about the player (games, tags, studios, praised points) and answers with a
path: a walk from the player's games to new ones,

- peer:   game <-PLAYED- other players -PLAYED-> game
- tag:    game -HAS_TAG-> tag <-HAS_TAG- game
- studio: game -DEVELOPED_BY|PUBLISHED_BY-> studio <- game
- review: game <- recommending review -MENTIONS-> aspect <-MENTIONS- recommending review -> game

and, if it wants to, conditions for the games to put first: at least one tag of a group that stands for the
player's taste, a studio the player knows, a point reviews praise. A walk alone is one of the prepared candidate
paths; a walk with conditions is a path the LLM made up. It only ever picks from numbered lists, and the program
turns the answer into the fixed, parameterised, read-only queries of GraphReader, so no Cypher of the LLM is run.

Nothing is weighted against anything else and nothing is trained. Within the path games are ranked by the walk's
own score, the formulas of static_recommend.py with every played game counting the same. The conditions pick among
the CONDITION_REACH best games of the walk: those that meet them come first, the others follow in the walk's order,
then popularity. Without an answer of the LLM the walk is co-play.

The LLM also names the played games that show the player's taste and puts the taste in words. What was done with it
is told by the program, not by the LLM, which now and then claimed a selection nobody had made.
"""

import html
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel

from utils.graph_reader import GraphReader, PlayedGame, PlayedStudio, Praise, SeedGame, TagConcept, tag_term

from .models import Evidence, HomePath, HomeWalk, Lang, Reason, Recommendation
from .presenters import build_recommendation, pick_language
from .static_recommend import (
    EVIDENCE_PER_PATH,
    STUDIO_ROLE_WEIGHTS,
    TAG_PREFERENCE_LIMIT,
    PathScores,
    RankedGame,
    Seed,
    build_evidence,
    describe_evidence,
    generic_tags,
    ordered_sum,
    tag_anchor,
)

Complete = Callable[[list[dict], dict], dict]  # messages, JSON schema -> the parsed answer ({} if it is no JSON)

WALKS: tuple[HomeWalk, ...] = ("peer", "tag", "studio", "review")
DEFAULT_WALK: HomeWalk = "peer"
# What the LLM is shown of a player.
SHOWN_GAMES = 15
SHOWN_RECENT = 5
SHOWN_TAGS = 15
SHOWN_STUDIOS = 5
SHOWN_ASPECTS = 6
MAX_GROUNDS = 3
MAX_TAGS = 3
MAX_ASPECTS = 2
# Conditions pick among this many of the walk's best games. On 1,000 validation players, the three strongest tags
# that are not generic changed 2.4 of the first ten games of co-play at the same hit rate (0.282, 0.284 without);
# without a limit they changed 3.0 and the hit rate fell to 0.270.
CONDITION_REACH = 20
# With fewer games a path takes no conditions: three games do not show a taste yet. On the validation players
# with one to three visible games, co-play narrowed to their three strongest tags put the hidden game among the
# first ten half as often as co-play alone.
MIN_GAMES_FOR_CONDITIONS = 4
# A tag that is not generic stands out when at least this share of the player's games have it. The LLM goes by the
# longest-played games and passed over such a tag for one player in four, so it is asked to weigh the shares; but
# only for these players, as asking it for everyone did the others no good.
STANDOUT_SHARE = 0.5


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

    @property
    def seeds(self) -> list[SeedGame]:
        return [SeedGame(appid=game["appid"], weight=1.0) for game in self.games]

    def special_concepts(self) -> list[TagConcept]:
        """The tags that are not generic: a game that has one of them differs from most games."""
        generic = generic_tags({"tag_concepts": {concept["concept"]: concept for concept in self.concepts}})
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


@dataclass(frozen=True)
class Plan:
    """A path: a walk and the conditions on the games it leads to."""

    walk: HomeWalk = DEFAULT_WALK
    tags: tuple[str, ...] = ()  # concepts; a game needs one of them
    same_studio: bool = False
    aspects: tuple[str, ...] = ()  # a game needs one of them praised
    grounds: tuple[str, ...] = ()  # the played games that show the taste
    taste: dict[str, str] = field(default_factory=dict)  # language -> the LLM's words
    chosen: bool = False  # by the LLM

    @property
    def conditions(self) -> bool:
        return bool(self.tags or self.same_studio or self.aspects)


def read_player(reader: GraphReader, player_id: str, hidden_appids: frozenset[str] = frozenset()) -> Player:
    games = sorted(
        reader.played_games(player_id, sorted(hidden_appids)), key=lambda game: (-game["hours"], game["appid"])
    )
    if not games:
        return Player(player_id, [], [], [], [])
    seeds = [SeedGame(appid=game["appid"], weight=1.0) for game in games]
    concepts = sorted(reader.tag_concepts(seeds, TAG_PREFERENCE_LIMIT), key=lambda row: (-row["weight"], row["concept"]))
    studios = sorted(
        reader.studios_of([game["appid"] for game in games]), key=lambda row: (-len(row["appids"]), row["studio_id"])
    )
    co_players = reader.most_players([game["appid"] for game in games]) - 1  # the player is one of them
    return Player(player_id, games, concepts, studios, reader.praise(player_id), co_players)


# ---- the LLM's choice --------------------------------------------------------------------------

PATH_PROMPT = """\
あなたはゲーム推薦の案内役です。このプレイヤーの遊んだゲームから出発して、知識グラフをどの経路でたどっておすすめを探すかを決めます。次の順に決めてください。

## 1. 好みの出ているゲームを選ぶ（games）
遊んだゲームのうち、この人の好みがいちばんよく出ているものの番号を3つまで。長く遊んだものや、似たものをいくつも遊んでいるところを見る。

## 2. 好みを読む（taste_ja, taste_en）
1のゲームとタグから、この人の好みを30字以内の短い1文で言う。{shares}taste_ja は「〜が好き」で終える。「マルチプレイのアクションが好き」のようなだれにでも当てはまる言い方で終わらせず、ほかの人との違いが分かるように言う。{sentence}下に書いてあることだけから言い、得意かどうかのような分からないことは言わない。{english}

## 3. 経路を選ぶ（walk）
- peer: 同じゲームを遊んだほかの人が、ほかに遊んでいるゲーム。同じゲームを遊んだ人が50人以上いれば、これがいちばん当たる。
- studio: 遊んだゲームと同じ会社のゲーム。同じゲームを遊んだ人が少なく、1つの会社のゲームを続けて遊んでいる人に。
- tag: 遊んだゲームと同じタグを持つゲーム。同じゲームを遊んだ人が少なく、タグが1つの好みにそろっている人に。
- review: 遊んだゲームと同じ点がレビューでほめられているゲーム。同じゲームを遊んだ人が少なく、ほめられている点がはっきりしている人に。
{conditions}"""

CONDITIONS_PROMPT = """\

## 4. 条件を足して、この人の経路に仕上げる
経路で見つかったゲームのうち、条件に合うものを先に並べます。
- same_studio: 遊んだゲームと同じ会社のもの。1つの会社だけで遊んだゲームの半分以上になり、その会社に遊んでいないゲームが5本以上あるときだけ true。
- tags: 2で言った好みを表すタグの番号を2〜3個（そのどれかを持つもの）。{first}same_studio が true なら []。
- aspects: ほめられている点の番号。その点を何より大事にしている人だけ1つか2つ。ふつうは []。
"""

# What the prompts add for a player with a tag that stands out.
STANDOUT_WORDS = {
    "shares": "長く遊んだ数本だけで決めず、タグの割合も見る。遊んだゲームの半分近くにあり、全ゲームではずっと少ないタグは、この人のいちばんの特徴なので、必ず好みに入れる。",
    "sentence": "タグの名前を並べるだけにせず、どんなゲームが好きなのかが分かる文にする。",
    "english": "taste_en は taste_ja と同じ内容の英語の文で、「Likes」で始める。",
    "first": "いちばんの特徴のタグがあれば、まずそれを入れる。",
}


def path_prompt(conditions: bool, standout: bool = False) -> str:
    words = STANDOUT_WORDS if standout else dict.fromkeys(STANDOUT_WORDS, "")
    return PATH_PROMPT.format(conditions=CONDITIONS_PROMPT.format(**words) if conditions else "", **words)


def choice_schema(games: int, tags: int, aspects: int, studio: bool) -> dict:
    """The answer's fields; what there is nothing to choose from is left out."""
    text = {"type": "string"}
    properties: dict[str, dict] = {"games": numbers_schema(games, MAX_GROUNDS)} if games > 1 else {}
    properties |= {"taste_ja": text, "taste_en": text, "walk": {"type": "string", "enum": list(WALKS)}}
    if studio:
        properties["same_studio"] = {"type": "boolean"}
    if tags:
        properties["tags"] = numbers_schema(tags, MAX_TAGS)
    if aspects:
        properties["aspects"] = numbers_schema(aspects, MAX_ASPECTS)
    return {"type": "object", "properties": properties, "required": list(properties)}


def numbers_schema(count: int, most: int) -> dict:
    return {"type": "array", "items": {"type": "integer", "enum": list(range(1, count + 1))}, "maxItems": most}


def describe_player(player: Player) -> str:
    """The player as the LLM sees them. The player's id is not shown."""
    count = len(player.games)
    lines = [f"## 同じゲームを遊んだほかの人\n- いちばん多いゲームで{player.co_players:,}人"]
    lines.append(f"## 遊んだゲーム（全部で{count}本、時間の長い順）")
    lines += [f"{n}. {game['name']}（{game['hours']:.0f}時間）" for n, game in enumerate(player.games[:SHOWN_GAMES], 1)]
    recent = sorted((g for g in player.games if g["hours_2w"] > 0), key=lambda g: (-g["hours_2w"], g["appid"]))
    if recent:
        lines.append("## この2週間に遊んだゲーム")
        lines += [f"- {game['name']}（{game['hours_2w']:.0f}時間）" for game in recent[:SHOWN_RECENT]]
    lines.append("## タグ（この人らしさが強い順）")
    special, standout = player.special_concepts()[:SHOWN_TAGS], player.has_standout_tag()
    for number, concept in enumerate(special, 1):
        own = f"ゲームの{100 * len(concept['holders']) / count:.0f}%" if standout else f"{len(concept['holders'])}本"
        share = 100 * concept["document_frequency"] / concept["games"]
        lines.append(f"{number}. {concept['name']}（遊んだ{own}、全ゲームの{share:.0f}%）")
    common = [concept["name"] for concept in player.concepts if concept not in player.special_concepts()]
    if common:
        lines.append(f"- ほかに、多くのゲームが持つタグ: {'、'.join(common)}")
    repeated = [studio for studio in player.studios if len(studio["appids"]) > 1][:SHOWN_STUDIOS]
    lines.append("## 2本以上遊んだ会社")
    lines += [
        f"- {studio['studio']}（遊んだ{count}本のうち{len(studio['appids'])}本、遊んでいないのがあと{studio['titles'] - len(studio['appids'])}本）"
        for studio in repeated
    ] or ["- なし"]
    lines.append("## 遊んだゲームのレビューでほめられている点")
    lines += [
        f"{number}. {row['name_ja'] or row['name']}（{games}本）"
        for number, (row, games) in enumerate(player.praised_points()[:SHOWN_ASPECTS], 1)
    ] or ["- なし"]
    return html.unescape("\n".join(lines))


def offered(player: Player) -> tuple[list[str], list[str]]:
    """The concepts and the aspects the LLM may make conditions of, in the order they are numbered. Tags that a large
    part of all games have are not among them: they let nearly every game through."""
    if len(player.games) < MIN_GAMES_FOR_CONDITIONS:
        return [], []
    concepts = [concept["concept"] for concept in player.special_concepts()[:SHOWN_TAGS]]
    return concepts, [row["aspect"] for row, _ in player.praised_points()[:SHOWN_ASPECTS]]


def choose_plan(complete: Complete, player: Player) -> Plan:
    """The path the LLM picks for the player; co-play when it cannot be asked or its answer is no path."""
    concepts, points = offered(player)
    conditions = len(player.games) >= MIN_GAMES_FOR_CONDITIONS
    messages = [
        {"role": "system", "content": path_prompt(conditions, player.has_standout_tag())},
        {"role": "user", "content": describe_player(player)},
    ]
    try:
        schema = choice_schema(min(len(player.games), SHOWN_GAMES), len(concepts), len(points), conditions)
        return read_choice(complete(messages, schema), player)
    except OSError:  # Ollama is not reachable or took too long
        return Plan()


def read_choice(answer: Any, player: Player) -> Plan:
    """The LLM's answer as a path. Numbers that are not in the lists are dropped. A studio condition says nothing on
    the studio walk, and leaves too little for tags to choose from."""
    if not isinstance(answer, dict) or answer.get("walk") not in WALKS:
        return Plan()
    walk = answer["walk"]
    if not {"peer": True, "tag": player.concepts, "studio": player.studios, "review": player.praised_points()}[walk]:
        return Plan()
    concepts, points = offered(player)
    shown = player.appids[:SHOWN_GAMES]
    same_studio = len(player.games) >= MIN_GAMES_FOR_CONDITIONS and answer.get("same_studio") is True and walk != "studio"
    return Plan(
        walk=walk,
        tags=() if same_studio else picked(answer.get("tags"), concepts, MAX_TAGS),
        same_studio=same_studio,
        aspects=picked(answer.get("aspects"), points, MAX_ASPECTS),
        grounds=picked(answer.get("games"), shown, MAX_GROUNDS) or (tuple(shown) if len(shown) == 1 else ()),
        taste=both_languages(answer, "taste"),
        chosen=True,
    )


def picked(numbers: Any, values: list[str], most: int) -> tuple[str, ...]:
    if not isinstance(numbers, list):
        return ()
    chosen = [values[n - 1] for n in numbers if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(values)]
    return tuple(dict.fromkeys(chosen))[:most]


def both_languages(answer: dict, key: str) -> dict[str, str]:
    texts = {lang: answer.get(f"{key}_{lang}") for lang in ("ja", "en")}
    return {lang: text.strip() for lang, text in texts.items() if isinstance(text, str) and text.strip()}


class PathChooser:
    """choose_plan, with each player's path kept for a while: asking takes seconds, and the page asks again when the
    language changes. Two requests for one player ask once, and nobody waits for another player's path. A failed
    choice is not kept."""

    def __init__(self, complete: Complete, seconds: float = 3600, clock: Callable[[], float] = time.monotonic) -> None:
        self.complete, self.seconds, self.clock = complete, seconds, clock
        self.kept: dict[tuple, tuple[float, Future]] = {}
        self.lock = threading.Lock()

    def __call__(self, player: Player) -> Plan:
        key = (player.player_id, *player.appids)
        with self.lock:
            now = self.clock()
            self.kept = {k: value for k, value in self.kept.items() if now - value[0] <= self.seconds}
            asked = key in self.kept
            _, choice = self.kept.setdefault(key, (now, Future()))
        if asked:
            return choice.result()
        plan = Plan()
        try:
            plan = choose_plan(self.complete, player)
        finally:  # whoever waits gets an answer, whatever happened
            if not plan.chosen:
                with self.lock:
                    self.kept.pop(key, None)
            choice.set_result(plan)
        return plan


# ---- along the path ----------------------------------------------------------------------------


def walk_rows(reader: GraphReader, player: Player, walk: HomeWalk) -> dict[str, dict[str, Any]]:
    """appid -> row of every game the walk leads to: its score and the strongest path instances behind it."""
    seeds, played = player.seeds, player.appids
    if walk == "peer":
        rows: list[Any] = reader.co_play_scores(player.player_id, seeds, played, EVIDENCE_PER_PATH)
    elif walk == "tag":
        rows = reader.tag_concept_scores(seeds, played, TAG_PREFERENCE_LIMIT, EVIDENCE_PER_PATH, player.concepts)
    elif walk == "studio":
        rows = reader.studio_scores(
            seeds, played, STUDIO_ROLE_WEIGHTS["developer"], STUDIO_ROLE_WEIGHTS["publisher"], EVIDENCE_PER_PATH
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

    kind: HomeWalk
    rows: dict[str, dict[str, Any]]


def condition_rows(reader: GraphReader, player: Player, plan: Plan) -> list[Condition]:
    conditions = []
    if plan.tags:
        group = [concept for concept in player.concepts if concept["concept"] in plan.tags]
        rows = reader.tag_concept_scores(
            player.seeds, player.appids, TAG_PREFERENCE_LIMIT, EVIDENCE_PER_PATH, group
        )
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
    reader: GraphReader, player: Player, plan: Plan, limit: int, rows: dict[str, dict[str, Any]]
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


def choose_and_walk(
    reader: GraphReader, choose: Callable[[Player], Plan], player: Player
) -> tuple[Plan, dict[str, dict[str, Any]]]:
    """The player's path and the rows of its walk. The default walk is read while the LLM is thinking: it is what the
    LLM nearly always picks, and both take seconds."""
    if not player.games:
        return Plan(), {}
    with ThreadPoolExecutor(1) as pool:
        ahead = pool.submit(walk_rows, reader, player, DEFAULT_WALK)
        plan = choose(player)
        return plan, ahead.result() if plan.walk == DEFAULT_WALK else walk_rows(reader, player, plan.walk)


def recommend_home(
    reader: GraphReader,
    choose: Callable[[Player], Plan],
    player_id: str,
    limit: int,
    lang: Lang,
    hidden_appids: frozenset[str] = frozenset(),
) -> tuple[list[Recommendation], HomePath | None]:
    """The recommendations and the path they were searched along; (popular games, None) without visible games."""
    player = read_player(reader, player_id, hidden_appids)
    plan, rows = choose_and_walk(reader, choose, player)
    found, conditions = follow(reader, player, plan, limit, rows)
    games = {game["appid"]: game for game in reader.games_by_appids([item.appid for item in found])}
    writer = ReasonWriter(player, plan, rows, conditions, lang)
    recommendations = []
    for item in found:
        reasons, explanation, evidence = writer.write(item)
        contributions = {plan.walk: item.score} if item.source != "popular" else {}
        recommendations.append(
            build_recommendation(
                games[item.appid], lang, item.score, reasons, explanation, evidence=evidence, contributions=contributions
            )
        )
    recommendations = [plain(item) for item in recommendations]
    if not player.games:
        return recommendations, None
    return recommendations, plain(describe_path(player, plan, found, len(rows), lang))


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


# ---- in words ----------------------------------------------------------------------------------


class ReasonWriter:
    """Reasons that state nothing but path instances: the walk's, then those of the conditions."""

    def __init__(self, player: Player, plan: Plan, rows: dict, conditions: list[Condition], lang: Lang) -> None:
        self.plan, self.rows, self.conditions, self.lang = plan, rows, conditions, lang
        self.scores = PathScores(
            player_id=player.player_id,
            seeds=[Seed(appid=g["appid"], name=g["name"], hours=g["hours"], weight=1.0) for g in player.games],
            paths={plan.walk: rows},
            tag_concepts={concept["concept"]: concept for concept in player.concepts},
        )
        self.generic = generic_tags(self.scores)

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
        ranked = RankedGame(
            appid=item.appid, score=item.score, contributions={self.plan.walk: item.score}, backfill=False
        )
        anchor = tag_anchor(self.scores, ranked, self.generic)
        evidence = build_evidence(self.scores, ranked, self.lang, anchor)
        reasons, text = describe_evidence(evidence, self.lang, anchor, self.generic)
        return reasons, text, evidence

    def condition_reason(self, condition: Condition, appid: str) -> tuple[list[Reason], str, list[Evidence]]:
        """The instances that show the game meets the condition. They carry no share of the score."""
        row, japanese = condition.rows[appid], self.lang == "ja"
        if condition.kind == "tag":
            labels = [pick_language(m["name"], m["name_ja"], self.lang) or m["name"] for m in row["matches"]]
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
    return pick_language(row["name"].replace("_", " "), row["name_ja"], lang) or row["aspect"]


STEPS: dict[Lang, dict[HomeWalk, list[str]]] = {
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
PATTERNS: dict[HomeWalk, str] = {
    "peer": "(me:Player)-[:PLAYED]->(:Game)<-[:PLAYED]-(:Player)-[:PLAYED]->(g:Game)",
    "tag": "(me:Player)-[:PLAYED]->(:Game)-[:HAS_TAG]->(:Tag)<-[:HAS_TAG]-(g:Game)",
    "studio": "(me:Player)-[:PLAYED]->(:Game)-[:DEVELOPED_BY|PUBLISHED_BY]->(:Studio)<-[:DEVELOPED_BY|PUBLISHED_BY]-(g:Game)",
    "review": "(me:Player)-[:PLAYED]->(:Game)<-[:ABOUT]-(:Review)-[:MENTIONS]->(:Aspect)<-[:MENTIONS]-(:Review)-[:ABOUT]->(g:Game)",
}


# language -> walk -> the games it leads to, and what its score orders them by
WALK_WORDS: dict[Lang, dict[HomeWalk, tuple[str, str]]] = {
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


def describe_path(player: Player, plan: Plan, found: list[Found], reached: int, lang: Lang) -> HomePath:
    """`reached`: how many games the walk leads to."""
    japanese = lang == "ja"
    conditions, wanted, patterns = [], [], [PATTERNS[plan.walk]]
    if plan.tags:
        names = {c["concept"]: pick_language(c["name"], c["name_ja"], lang) or c["name"] for c in player.concepts}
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
    return HomePath(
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

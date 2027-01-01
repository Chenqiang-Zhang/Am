"""The LLM picks the path of the graph that a player's recommendations are searched along.

It sees what the graph knows about the player (games, tags, studios, praised points) and answers with a walk from the
player's games to new ones,

- peer:   game <-PLAYED- other players -PLAYED-> game
- tag:    game -HAS_TAG-> tag <-HAS_TAG- game
- studio: game -DEVELOPED_BY|PUBLISHED_BY-> studio <- game
- review: game <- recommending review -MENTIONS-> aspect <-MENTIONS- recommending review -> game

and, if it wants to, conditions for the games to put first: at least one tag of a group that stands for the
player's taste, a studio the player knows, a point reviews praise. It only ever picks from numbered lists, and
search_games.py turns the answer into fixed, parameterised, read-only queries, so no Cypher of the LLM is run. Without
an answer of the LLM the walk is co-play. The LLM also names the played games that show the taste and puts it in words.
"""

import html
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from app.api.schemas import GraphWalk
from app.api.static_recommend.read_player import MIN_GAMES_FOR_CONDITIONS, SHOWN_TAGS, Player

Complete = Callable[[list[dict], dict], dict]  # messages, JSON schema -> the parsed answer ({} if it is no JSON)

WALKS: tuple[GraphWalk, ...] = ("peer", "tag", "studio", "review")
DEFAULT_WALK: GraphWalk = "peer"
# What the LLM is shown of a player.
SHOWN_GAMES = 15
SHOWN_RECENT = 5
SHOWN_STUDIOS = 5
SHOWN_ASPECTS = 6
MAX_GROUNDS = 3
MAX_TAGS = 3
MAX_ASPECTS = 2


@dataclass(frozen=True)
class Plan:
    """A path: a walk and the conditions on the games it leads to."""

    walk: GraphWalk = DEFAULT_WALK
    tags: tuple[str, ...] = ()  # concepts; a game needs one of them
    same_studio: bool = False
    aspects: tuple[str, ...] = ()  # a game needs one of them praised
    grounds: tuple[str, ...] = ()  # the played games that show the taste
    taste: dict[str, str] = field(default_factory=dict)  # language -> the LLM's words
    chosen: bool = False  # by the LLM

    @property
    def conditions(self) -> bool:
        return bool(self.tags or self.same_studio or self.aspects)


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

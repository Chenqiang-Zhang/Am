"""Closed-set parsing of one Japanese request into graph IDs (N in E2_PLAN.md).

Two LLM calls at most, and the LLM never writes an ID:

1. extract: the request's mentions (a tag, a game or a studio, wanted or not, with an English rendering of the
   words), the relation to a named game, the price, and the wishes the graph cannot hold (kind "other").
2. link: for each mention, a few candidates are looked up by embedding its English rendering against the
   graph's names (tag groups, game titles, studios); the LLM picks among them, or none. A mention with no pick
   is returned in `unmatched`, to ask back about.

The result is a TurnUpdate plus `unmatched`. Prices in yen are converted at JPY_PER_USD, the graph being in USD.
`Parser.parse` is the two halves `extract` and `link_mentions`; the second half also links the new mentions of a
later message, which chat_context.py reads in the context of the conversation instead of extracting them alone.

v3 (PARSER_V3_PLAN.md) adds rules around the two calls, each for an error v2 made on dev:

- A candidate whose name is the English rendering (for a game, whose name starts with it) wins over the LLM's
  pick, which sometimes took a near neighbour ("Zombies" -> Vampire, "Stardew Valley" -> Starbound).
- Words that name the relation, not a company ("会社", "開発元", "メーカー"), are never linked to a studio, and a
  relation the request states with such words fills a missing one.
- A tag linked with an embedding similarity under MIN_TAG_SIMILARITY is asked back about instead: the graph has
  no tag for "猫" or "ペンギン", and the nearest one is not what the user meant.
- Prices written with kanji numerals ("千円") are price words, not something to ask back about.

After v3, a guard for number words (numbers_fit), for an error of a real session: the graph has no "3D" tag, and
the link LLM took the nearest names, "2D" or "3D Vision", so "3Dゲームが苦手です" excluded 2D games. When a tag
mention's English rendering carries a number word, the LLM's pick is dropped, and the mention asked back about, if
the tag's numbers say otherwise: a dimension word ("2D", "2.5D", "3D") goes only to a tag with the same one, and
when the rendering is nothing else, to the tag of exactly that name; another number ("1990s", "4 players") only to
a tag without a different number. The guard looks at the final choice only: the link prompt is the same as without
it, so the other mentions' picks do not change. A mention of only number words joins the tag mention written right
after it when the two name a tag ("3D" + "Platformer"). Games and studios ("Portal 2") are not concerned.
"""

import hashlib
import http.client
import json
import os
import re
import socket
import time
import unicodedata
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from app.api.chat_state import Relation, TurnUpdate

NLU_BASE_URL = os.environ.get("NLU_BASE_URL", os.environ.get("EMBED_BASE_URL", "http://host.docker.internal:11434"))
NLU_MODEL = os.environ.get("NLU_MODEL", "qwen2.5:7b-instruct")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
CACHE_ROOT = Path("data/nlu")
JPY_PER_USD = 150
CANDIDATES = {"tag": 8, "game": 6, "studio": 6}
MAX_MENTIONS = 8
MAX_CHOICES = 1  # two near-duplicate tags of one word both became hard conditions (B_PLAN.md)
EMBED_BATCH = 64
# On dev, wanted tag links scored 0.60-0.66 as often as wrong ones ("猫" -> Cartoon 0.64), so the threshold only
# drops links far below any wanted one ("ペンギン" -> Psychedelic 0.54); the link prompt handles the rest.
MIN_TAG_SIMILARITY = 0.58
MIN_PREFIX = 4  # a game title is matched by its start only from this many letters

Complete = Callable[[list[dict], dict], dict]  # (messages, JSON schema) -> parsed JSON
Embed = Callable[[list[str]], np.ndarray]


# ---- what the LLM returns ----

class Mention(BaseModel):
    text: str = Field(description="the words as written in the request")
    kind: Literal["tag", "game", "studio", "other"]
    polarity: Literal["include", "exclude"] = "include"
    english: str = Field(default="", description="the words in English: a Steam tag, a game's or a company's name")


class Extraction(BaseModel):
    mentions: list[Mention] = Field(default_factory=list, max_length=MAX_MENTIONS)
    relation: Relation | None = None
    max_price: float | None = Field(default=None, ge=0)
    currency: Literal["USD", "JPY"] | None = None


class Parse(TurnUpdate):
    unmatched: list[str] = Field(default_factory=list)


# ---- the graph's names, embedded once ----

@dataclass
class Entry:
    id: str  # attribute key ("tag:pixel_graphics", "studio:valve") or appid
    name: str
    note: str = ""  # shown to the LLM to tell candidates apart (number of players or games)


@dataclass
class NameIndex:
    entries: list[Entry]
    vectors: np.ndarray  # normalized, one row per entry

    def nearest(self, vector: np.ndarray, k: int, exact: str = "") -> list[Entry]:
        scores = self.vectors @ vector
        order = list(np.argsort(-scores, kind="stable")[:k])
        if exact:  # a title written exactly comes first even if the embedding ranks it lower
            hits = [i for i, e in enumerate(self.entries) if normalize(e.name) == exact]
            order = hits[:1] + [i for i in order if i not in hits[:1]]
        return [self.entries[i] for i in order[:k]]


def normalize(name: str) -> str:
    return re.sub(r"[\W_]+", "", name.lower().replace("&amp;", "&"))


def exact_entry(entries: list["Entry"], english: str) -> "Entry | None":
    """The candidate whose name is the English rendering, letter for letter (a tag group's names count each)."""
    wanted = normalize(english)
    for entry in entries:
        if wanted and any(normalize(name) == wanted for name in entry.name.split(" / ")):
            return entry
    return None


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def build_index(kind: str, entries: list[Entry], embed: Embed, model_digest: str) -> NameIndex:
    texts = [e.name for e in entries]
    names_sha = hashlib.sha256("\n".join(f"{e.id}\t{e.name}" for e in entries).encode()).hexdigest()
    path = CACHE_ROOT / f"{kind}-{EMBED_MODEL.replace(':', '_')}-{model_digest[:12]}-{names_sha[:12]}.npy"
    if path.exists():
        return NameIndex(entries, np.load(path))
    vectors = _unit(np.concatenate([embed(texts[i:i + EMBED_BATCH]) for i in range(0, len(texts), EMBED_BATCH)]))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return NameIndex(entries, vectors)


TAG_NAMES_QUERY = "MATCH (t:Tag) RETURN t.tag_id AS tag_id, t.name AS name"
STUDIOS_QUERY = """
MATCH (s:Studio)<-[:DEVELOPED_BY]-(g:Game)
RETURN s.studio_id AS id, s.name AS name, count(g) AS games
"""
GAMES_QUERY = """
MATCH (g:Game) OPTIONAL MATCH (g)<-[:PLAYED]-(p:Player)
RETURN g.appid AS appid, g.name AS name, count(p) AS players
"""


def graph_entries(reader) -> dict[str, list[Entry]]:
    groups: dict[str, set[str]] = {}
    for row in reader.query(TAG_NAMES_QUERY):
        groups.setdefault("tag:" + row["tag_id"].split(":", 1)[1], set()).add(row["name"].replace("&amp;", "&"))
    tags = [Entry(key, " / ".join(sorted(names))) for key, names in sorted(groups.items())]
    studios = [Entry("studio:" + r["id"], r["name"].replace("&amp;", "&"), f"{r['games']} games")
               for r in reader.query(STUDIOS_QUERY) if r["id"]]
    games = [Entry(r["appid"], r["name"].replace("&amp;", "&"), f"{r['players']} players")
             for r in reader.query(GAMES_QUERY) if r["name"]]
    return {"tag": tags, "studio": studios, "game": games}


# ---- the two prompts ----

EXTRACT_PROMPT = """あなたはゲーム検索の条件を読み取る係です。ユーザの1つの発言から、次をJSONで出してください。

mentions: 発言の中の、検索条件になる言葉の一覧。1つの言葉につき1件。
  - text: 発言に書かれたとおりの言葉（短く）
  - kind:
    - "tag": ジャンル、遊び方、雰囲気、題材、視点、プレイ人数など、Steam のタグで表せる特徴
    - "game": ゲームのタイトル
    - "studio": 開発会社の名前
    - "other": タグでもタイトルでも会社でもない希望（対応言語、対応機種、発売時期、登場キャラクター、声優、評価など）
  - polarity: 欲しいなら "include"、避けたい・嫌い・以外なら "exclude"
  - english: その言葉の英語。tag は Steam のタグ名、game は正式な英語タイトル、studio は英語の会社名。other は ""
relation: 発言がゲームのタイトルを基準にしているときの関係。
  - "similar": そのゲームに似たもの（「〇〇みたいな」「〇〇っぽい」）
  - "same_developer": そのゲームと同じ開発会社の作品（「〇〇を作った会社の」）
  - "co_played": そのゲームを遊んでいる人が、ほかに遊んでいるもの
  - タイトルがなければ null
max_price: 価格の上限の数値。書かれていなければ null。「無料」「タダ」は 0
currency: max_price の通貨。「ドル」は "USD"、「円」は "JPY"、無料は "USD"

規則:
- 「〇〇を作った会社の」「〇〇と同じ開発元の」「〇〇と同じところが作った」のように、会社をタイトルで指すときは、kind "game" と relation "same_developer" にする。studio にはしない。
- SF、FPS、RPG、MMO のような略語も、ジャンルなら kind "tag" にする。
- 「ゲーム」「やつ」「おすすめ」のような、条件にならない言葉は出さない。
- 価格の言葉（「10ドル以下」「無料」）は mentions に入れず、max_price に入れる。
- 「基本無料」「無料プレイ」は遊び方の種類なので、kind "tag"（Free to Play）にする。価格ではないので max_price は null のまま。
- 同じ言葉を2回出さない。
- 「2Dアクション」「協力アクション」「雰囲気のいいパズル」のように、2つ以上の特徴をつなげた言葉は、特徴ごとに別々に出す。
- 「協力プレイ」「協力できる」は english "Co-op" にする。「ローカル」「ソファで」とあるときだけ "Local Co-Op"、「オンライン」とあるときだけ "Online Co-Op" にする。「画面分割」は "Split Screen" にする。
- 「〇〇は苦手」「〇〇じゃない」「〇〇以外」「〇〇は無し」「〇〇は嫌」の〇〇は polarity "exclude" にする。「簡単なの」「難しくない」は "Difficult" の exclude にする。
- 「会社」「開発元」「メーカー」「スタジオ」「作ったところ」のような、関係を表すだけの言葉は mentions に出さない（relation で表す）。

例:
発言: レトロな見た目のレースゲームで、オンライン対戦は要らない
{"mentions": [{"text": "レトロな見た目", "kind": "tag", "polarity": "include", "english": "Retro"},
 {"text": "レースゲーム", "kind": "tag", "polarity": "include", "english": "Racing"},
 {"text": "オンライン対戦", "kind": "tag", "polarity": "exclude", "english": "Online PvP"}],
 "relation": null, "max_price": null, "currency": null}
発言: Half-Life 2 が好きな人がよくやってるゲームで、500円まで。PS4でも遊べるとうれしい
{"mentions": [{"text": "Half-Life 2", "kind": "game", "polarity": "include", "english": "Half-Life 2"},
 {"text": "PS4でも遊べる", "kind": "other", "polarity": "include", "english": ""}],
 "relation": "co_played", "max_price": 500, "currency": "JPY"}
発言: 雰囲気のいい2Dアクションで、ゾンビもの以外
{"mentions": [{"text": "雰囲気のいい", "kind": "tag", "polarity": "include", "english": "Atmospheric"},
 {"text": "2D", "kind": "tag", "polarity": "include", "english": "2D"},
 {"text": "アクション", "kind": "tag", "polarity": "include", "english": "Action"},
 {"text": "ゾンビもの", "kind": "tag", "polarity": "exclude", "english": "Zombies"}],
 "relation": null, "max_price": null, "currency": null}
発言: ベセスダのRPG
{"mentions": [{"text": "ベセスダ", "kind": "studio", "polarity": "include", "english": "Bethesda"},
 {"text": "RPG", "kind": "tag", "polarity": "include", "english": "RPG"}],
 "relation": null, "max_price": null, "currency": null}"""

LINK_PROMPT = """あなたはゲーム検索の条件を、決まった候補に結びつける係です。
ユーザの発言と、発言から取り出した言葉ごとの候補の一覧を渡します。言葉ごとに、意味が合う候補の番号を選んでください。

規則:
- 候補の番号だけを選ぶ。一覧にない番号は使わない。
- 言葉と同じ意味の候補を選ぶ。似ているだけ、関係があるだけの候補は選ばない。
- 1つの言葉には、いちばん意味の近い候補を1つだけ選ぶ。
- ゲームのタイトルは、そのゲーム本体を1つ選ぶ。DLC、サウンドトラック、体験版は選ばない。シリーズ名だけなら、いちばん遊ばれている本編を選ぶ。
- ユーザが避けたい言葉（「〇〇以外」「〇〇じゃなくて」）でも、その言葉と同じ意味の候補を選ぶ。避けるかどうかは別に扱う。
- 合う候補がなければ、空の配列にする。動物、食べ物、場所、季節、登場人物のように、候補に同じ意味の言葉がないものは、近いだけの候補を選ばず空にする（「猫」に Cute、「料理」に Crafting、「雪山」に Survival を選ばない）。

出力: 言葉 i の答えを "m{i}" に、候補の番号の配列で入れる。例: {"m0": [0], "m1": [], "m2": [3]}"""


def _schema(model: type[BaseModel]) -> dict:
    return model.model_json_schema()


PRICE_WORDS = re.compile(r"[\d一二三四五六七八九十百千万][\d,一二三四五六七八九十百千万]*\s*(円|ドル|ﾄﾞﾙ)|[$＄]\s*\d"
                         r"|(?<!基本)無料(?!プレイ)|タダ|予算|お金")
# words that name how a game relates to another, not a company (v3)
RELATION_WORDS = re.compile(r"会社|開発元|開発会社|開発|制作|メーカー|スタジオ|デベロッパー|作った|作ってる|ところ|同じ")
SAME_DEVELOPER_CUES = re.compile(r"作った|作ってる|開発元|開発会社|同じ会社|同じところ|メーカー|スタジオの|が出してる|デベロッパー")
CO_PLAYED_CUES = re.compile(r"(遊んで|やって|プレイして|ハマって)(る|いる)人|プレイヤー|好きな人|好きの人|ファン(?!タ)")
# words the extraction prompt says are not conditions, which the LLM still lists now and then (v3)
NOT_CONDITIONS = {"ゲーム", "げーむ", "やつ", "もの", "作品", "タイトル", "おすすめ", "オススメ", "何か", "なにか"}
PARTICLES = re.compile(r"[のとがをにでへもはや、。\s]")
FREE_TO_PLAY = re.compile(r"基本無料|無料プレイ")


def names_relation_only(text: str) -> bool:
    """"会社" or "同じ開発元": words that say how a game relates to another, not which company (v3)."""
    return not PARTICLES.sub("", RELATION_WORDS.sub("", text))


def stated_relation(text: str) -> Relation | None:
    """The relation the request states in so many words, if any (v3)."""
    if SAME_DEVELOPER_CUES.search(text):
        return "same_developer"
    if CO_PLAYED_CUES.search(text):
        return "co_played"
    return None


def players(entry: Entry) -> int:
    match = re.match(r"(\d+) players", entry.note)
    return int(match.group(1)) if match else 0


def named_entry(entries: list[Entry], english: str, kind: str) -> "Entry | None":
    """The candidate named by the English rendering: letter for letter, or for a game, the most played one whose
    title starts with it ("Dark Souls" -> "DARK SOULS: Prepare To Die Edition") (v3)."""
    exact = exact_entry(entries, english)
    if exact is not None or kind != "game":
        return exact
    wanted = normalize(english)
    if len(wanted) < MIN_PREFIX:
        return None
    starts = [e for e in entries if normalize(e.name).startswith(wanted)]
    return max(starts, key=players, default=None)


def is_price(text: str) -> bool:
    """Words about price, which the extraction sometimes lists as a mention although max_price holds them."""
    return bool(PRICE_WORDS.search(text))


# ---- number words in tag links ----

WORD = re.compile(r"[a-z0-9]*\d\.\d[a-z0-9]*|[a-z0-9]+")  # "2.5d" is one word; any other mark splits words
ORDINALS = {"1st": "first", "2nd": "second", "3rd": "third"}  # spelled out in tag names ("Third Person")
# words a rendering adds around its number words without naming another feature ("3D games", "2D graphics"),
# compared after _stem
GENERIC_WORDS = frozenset({"game", "title", "style", "type", "genre", "graphic", "visual", "art", "look", "view",
                           "perspective", "degree", "a", "an", "the", "of", "and", "or", "with", "in", "on", "for"})


def words(name: str) -> list[str]:
    """The words of an English rendering or a tag name, lowercased (letters other than a-z are dropped), for
    comparing number words: "1990's" as "1990s", "2.5D" one word, "3-D" and "8-bit" as "3d" and "8bit", "40,000"
    and "40000" as "40k", a two-digit decade as the 1900s' ("80s" as "1980s"), "1st" to "3rd" spelled out."""
    text = unicodedata.normalize("NFKC", name).lower().replace("&amp;", "&").replace("’", "'")
    text = re.sub(r"(?<=\d)'s\b", "s", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)-(?=[a-z]{1,3}\b)", "", text)
    found = []
    for word in WORD.findall(text):
        word = re.sub(r"^(\d+)000$", r"\1k", ORDINALS.get(word, word))
        found.append("19" + word if re.fullmatch(r"[3-9]0s", word) else word)
    return found


def number_words(name: str) -> frozenset[str]:
    """The words with a digit: "3d", "2.5d", "4x", "1990s", "40k", "6dof", "360", the "3" of "Match 3", the "hl2"
    of "Mods (require HL2)"."""
    return frozenset(w for w in words(name) if re.search(r"\d", w))


def _stem(word: str) -> str:
    """Enough of a stem to match "Platformer" with "platformers" or "platforming", "Fighter" with "fighting"."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    for suffix in ("ing", "er"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[:-len(suffix)]
    return word


def content_words(name: str) -> frozenset[str]:
    """The other words, stemmed, but the generic ones ("games", "style", "the")."""
    stems = (_stem(w) for w in words(name) if not re.search(r"\d", w))
    return frozenset(s for s in stems if s not in GENERIC_WORDS)


DIMENSION = re.compile(r"\d+(?:\.\d+)?d")  # "2d", "2.5d", "3d"


def _dimensions(numbers: frozenset[str]) -> frozenset[str]:
    return frozenset(word for word in numbers if DIMENSION.fullmatch(word))


def _numbers(words: frozenset[str]) -> frozenset[str]:
    """The numbers in number words: the "4" of "4x" and of "4v", the "2.5" of "2.5d", the "2" of "hl2"."""
    return frozenset(number for word in words for number in re.findall(r"\d+(?:\.\d+)?", word))


def numbers_fit(rendering: str, name: str) -> bool:
    """Whether a tag name (or one of a tag group's names) may stand for a mention's English rendering, as far as
    number words go. Always, for a rendering without a number word. Otherwise:

    - Dimension words ("2D", "2.5D", "3D", which the link LLM mixed up: "3D" as "2D" or "3D Vision"): the name must
      carry the same number words, and as other words none when the rendering has none ("3D" fits neither "2D"
      nor "3D Vision" nor "3D Platformer"); else none ("2D pixel art" fits "2D") or some of the rendering's, with
      all of them or no others ("3D platformers" fits "3D Platformer"; "3D action" fits no tag).
    - Other number words: the name must carry no other number ("1980s retro" fits "1980s", not "1990's"; "2 player"
      does not fit "4 Player Local"). A name without one fits ("8-bit" may be "Retro", "World War 2" "World War
      II"), and so does another rendering of the same number ("4v", written for "4人", fits "4 Player Local").
    """
    numbers = number_words(rendering)
    if not numbers:
        return True
    wanted = content_words(rendering)
    for one in name.split(" / "):
        theirs = number_words(one)
        if _dimensions(theirs) != _dimensions(numbers):
            continue
        if not _dimensions(numbers):
            if not theirs or _numbers(theirs) == _numbers(numbers):
                return True
            continue
        has = content_words(one)
        if theirs == numbers and (not has or (wanted and has & wanted and (wanted <= has or has <= wanted))):
            return True
    return False


def tag_fits(mention: Mention, entry: Entry) -> bool:
    """numbers_fit for a tag mention, on its English rendering (its words when it has none, as in candidates). When
    the rendering lost the words' own dimension ("3D酔い" as "Motion Sickness"), no tag with a dimension fits."""
    if mention.kind != "tag":
        return True
    rendering = mention.english or mention.text
    if _dimensions(number_words(mention.text)) and not _dimensions(number_words(rendering)) \
            and _dimensions(number_words(entry.name)):
        return False
    return numbers_fit(rendering, entry.name)


JOINER = re.compile(r"[のな・\s-]?")  # what may stand between the two words of one tag ("3Dのプラットフォーマー")


def joined(text: str, first: Mention, second: Mention, tags: list[Entry]) -> "Mention | None":
    """The two mentions as one, if they are tag mentions of the same polarity, the first written just before the
    second, one of them only number words, and their English renderings together name a tag that fits them."""
    if first is second or first.kind != "tag" or second.kind != "tag" or first.polarity != second.polarity \
            or not first.text or not second.text:
        return None
    renderings = (first.english or first.text, second.english or second.text)
    if not any(number_words(r) and not content_words(r) for r in renderings):
        return None
    start, after = text.find(first.text), text.find(second.text)
    end = start + len(first.text)
    if start < 0 or after < end or not JOINER.fullmatch(text[end:after]):
        return None
    english = " ".join(renderings)
    entry = exact_entry(tags, english)
    if entry is None or not numbers_fit(english, entry.name):
        return None
    return Mention(text=text[start:after + len(second.text)], kind="tag", polarity=first.polarity, english=english)


def join_number_words(text: str, mentions: list[Mention], tags: list[Entry]) -> list[Mention]:
    """Mentions with each pair that joined() makes one replaced by it. The extraction splits "3Dのプラットフォーマー"
    into "3D" and "Platformer", as the prompt asks of "2Dアクション"; "3D" alone fits no tag, "3D Platformer" is one."""
    result = list(mentions)
    for first in mentions:
        for second in mentions:
            if first in result and second in result and (one := joined(text, first, second, tags)) is not None:
                result[result.index(first)] = one
                result.remove(second)
    return result


class Parser:
    def __init__(self, indexes: dict[str, NameIndex], complete: Complete, embed: Embed) -> None:
        self.indexes = indexes
        self.complete = complete
        self.embed = embed
        self.positions = {kind: {e.id: i for i, e in enumerate(index.entries)} for kind, index in indexes.items()}

    def extract(self, text: str) -> Extraction:
        raw = self.complete([{"role": "system", "content": EXTRACT_PROMPT},
                             {"role": "user", "content": f"発言: {text}"}], _schema(Extraction))
        try:
            return Extraction.model_validate(raw)
        except ValidationError:  # keep the parts that are well formed
            raw = raw if isinstance(raw, dict) else {}
            mentions = []
            for item in raw.get("mentions") or []:
                try:
                    mentions.append(Mention.model_validate(item))
                except ValidationError:
                    continue
            rest = {}
            for field in ("relation", "max_price", "currency"):
                try:
                    Extraction.model_validate({field: raw.get(field)})
                    rest[field] = raw.get(field)
                except ValidationError:
                    continue
            return Extraction(mentions=mentions[:MAX_MENTIONS], **rest)

    def candidates(self, mentions: list[Mention]) -> tuple[list[list[Entry]], list[dict[str, float]]]:
        """For each mention, the nearest names to its English rendering, then to its own words (the rendering of a
        Japanese title can be wrong), without repeats; for a game, the most played title that starts with the
        rendering comes first (v3). Also each candidate's similarity to the mention (the higher of the two)."""
        if not mentions:
            return [], []
        english = _unit(self.embed([m.english or m.text for m in mentions]))
        written = _unit(self.embed([m.text for m in mentions]))
        found, similarity = [], []
        for m, by_english, by_text in zip(mentions, english, written):
            index, k = self.indexes[m.kind], CANDIDATES[m.kind]
            entries = index.nearest(by_english, k, exact=normalize(m.english))
            entries += [e for e in index.nearest(by_text, k // 2, exact=normalize(m.text)) if e not in entries]
            if m.kind == "game":
                named = named_entry(index.entries, m.english, "game")
                if named is not None and named not in entries:
                    entries = [named] + entries
            found.append(entries)
            rows = [self.positions[m.kind][e.id] for e in entries]
            similarity.append({e.id: float(max(index.vectors[r] @ by_english, index.vectors[r] @ by_text))
                               for e, r in zip(entries, rows)})
        return found, similarity

    def link(self, text: str, mentions: list[Mention], candidates: list[list[Entry]]) -> dict[int, list[Entry]]:
        lines = [f"発言: {text}", ""]
        for i, (mention, entries) in enumerate(zip(mentions, candidates)):
            lines.append(f"言葉 {i}: 「{mention.text}」（{mention.kind}、英語: {mention.english}）")
            lines += [f"  {j}: {e.name}" + (f"（{e.note}）" if e.note else "") for j, e in enumerate(entries)]
        schema = {"type": "object", "required": [f"m{i}" for i in range(len(mentions))], "properties": {
            f"m{i}": {"type": "array", "maxItems": MAX_CHOICES, "uniqueItems": True,
                      "items": {"type": "integer", "enum": list(range(len(entries)))}}
            for i, entries in enumerate(candidates)}}
        raw = self.complete([{"role": "system", "content": LINK_PROMPT},
                             {"role": "user", "content": "\n".join(lines)}], schema)
        chosen: dict[int, list[Entry]] = {}
        for i, entries in enumerate(candidates):
            picks = raw.get(f"m{i}") if isinstance(raw, dict) else None
            picks = picks if isinstance(picks, list) else []
            chosen[i] = [entries[j] for j in dict.fromkeys(picks) if isinstance(j, int) and 0 <= j < len(entries)]
            chosen[i] = chosen[i][:MAX_CHOICES]
        return chosen

    def link_mentions(self, text: str, mentions: list[Mention]) -> dict:
        """The mentions of `text` (from `extract`, or from chat_context.py's review of a later message) linked to graph
        IDs: the filters, the candidates, the link call and the rules after it. The second half of `parse`.

        Returns include, exclude (less what include has), anchors, unmatched (the wishes of kind "other", then the
        mentions nothing was linked to: to ask back about), links (each linkable mention with the IDs it got: text,
        english, polarity, ids) and others (the wishes of kind "other").
        """
        mentions = [m for m in {(m.text, m.kind): m for m in mentions}.values() if not is_price(m.text)]
        # "同じ会社" as a studio or a wish: the words name the relation, not a company (v3)
        mentions = [m for m in mentions if not names_relation_only(m.text) and m.text.strip() not in NOT_CONDITIONS]
        mentions = join_number_words(text, mentions, self.indexes["tag"].entries)  # "3D" + "Platformer"
        linkable = [m for m in mentions if m.kind != "other"]
        unmatched = [m.text for m in mentions if m.kind == "other"]
        candidates, similarity = self.candidates(linkable)
        chosen = self.link(text, linkable, candidates) if linkable else {}
        for i, mention in enumerate(linkable):
            named = named_entry(candidates[i], mention.english, mention.kind)
            if named is not None:  # the name the user said wins over the LLM's pick (v3)
                chosen[i] = [named]
            elif mention.kind == "tag" and chosen.get(i) and \
                    similarity[i].get(chosen[i][0].id, 1.0) < MIN_TAG_SIMILARITY:
                chosen[i] = []  # only a distant tag: ask back instead (v3)
            # however it was picked, a number word only to a tag that fits it; checked after the link call, which
            # sees every candidate (a shorter list there changed the LLM's picks for the other mentions)
            if mention.kind == "tag":
                chosen[i] = [e for e in chosen.get(i, []) if tag_fits(mention, e)]
        include: list[str] = []
        exclude: list[str] = []
        anchors: list[str] = []
        links: list[dict] = []
        for i, mention in enumerate(linkable):
            ids = [e.id for e in chosen.get(i, [])]
            links.append({"text": mention.text, "english": mention.english, "polarity": mention.polarity, "ids": ids})
            if not ids:
                unmatched.append(mention.text)
            elif mention.kind == "game":
                if mention.polarity == "include":
                    anchors += [a for a in ids[:1] if a not in anchors]
            else:
                target = include if mention.polarity == "include" else exclude
                target.extend(k for k in ids if k not in target)
        return {"include": include, "exclude": [k for k in exclude if k not in include], "anchors": anchors,
                "unmatched": unmatched, "links": links, "others": [m.text for m in mentions if m.kind == "other"]}

    def parse(self, text: str) -> Parse:
        extraction = self.extract(text)
        linked = self.link_mentions(text, extraction.mentions)
        price = extraction.max_price
        if price == 0 and FREE_TO_PLAY.search(text) and not PRICE_WORDS.search(FREE_TO_PLAY.sub("", text)):
            price = None  # "基本無料" names a kind of game, not a budget
        if price is not None and extraction.currency == "JPY":
            price = round(price / JPY_PER_USD, 2)
        relation = extraction.relation if linked["anchors"] else None
        if linked["anchors"] and relation in (None, "similar"):  # a relation said in words beats a missing one (v3)
            relation = stated_relation(text) or relation
        return Parse(include=linked["include"], exclude=linked["exclude"], anchors=linked["anchors"],
                     relation=relation, max_price=price, unmatched=linked["unmatched"])


# ---- the Ollama server ----

OLLAMA_TIMINGS = ("prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "load_duration")


# From a container, one connection in about 150 to Ollama on the host hung for 4-20 s while others went through at once
# (from the host itself: none of 1739), and a first message took 40-60 s. So a new one is tried soon.
CONNECT_WAITS = (1.0, 1.0, 2.0, 4.0, 8.0, 16.0)  # seconds


def _connect(address: tuple, timeout=None, source_address=None) -> socket.socket:
    """A connection within the first of CONNECT_WAITS that suffices; `timeout` then holds for reading. When no address
    of the host hung (Ollama is not running), that is raised at once; one that hung is tried again whatever the others
    said (Docker also gives an IPv6 address, which is unreachable)."""
    for tries, wait in enumerate(CONNECT_WAITS, 1):
        try:
            sock = socket.create_connection(address, wait, source_address, all_errors=True)
        except ExceptionGroup as errors:
            hung = next((error for error in errors.exceptions if isinstance(error, TimeoutError)), None)
            if hung is None or tries == len(CONNECT_WAITS):
                raise (hung or errors.exceptions[0]) from None
            continue
        sock.settimeout(timeout if isinstance(timeout, (int, float)) else None)
        return sock


class _Connection(http.client.HTTPConnection):
    def connect(self) -> None:
        self.sock = _connect((self.host, self.port), self.timeout, self.source_address)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _Handler(urllib.request.HTTPHandler):
    def http_open(self, request):
        return self.do_open(_Connection, request)


_opener = urllib.request.build_opener(_Handler)


def _open(request: urllib.request.Request | str, timeout: float):
    return _opener.open(request, timeout=timeout)


def ollama_complete(messages: list[dict], schema: dict, base_url: str = NLU_BASE_URL, model: str = NLU_MODEL,
                    timeout: float = 600, timings: list | None = None, max_tokens: int | None = None) -> dict:
    """One chat call with the JSON schema as the output format (temperature 0, seed 0, no thinking): the parsed
    JSON, or {} when the output is not JSON. `timeout` is the socket's, in seconds. `max_tokens` caps the output (a
    model now and then goes on for ever inside a string; what it cut off is no JSON). With `timings`, the call's model,
    seconds and Ollama's own counts and durations (OLLAMA_TIMINGS, in nanoseconds) are appended to it."""
    body = json.dumps({"model": model, "messages": messages, "format": schema, "stream": False, "think": False,
                       "options": {"temperature": 0, "seed": 0,
                                   **({"num_predict": max_tokens} if max_tokens else {})}}).encode()
    request = urllib.request.Request(base_url + "/api/chat", body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    with _open(request, timeout=timeout) as response:
        raw = json.loads(response.read())
    content = raw["message"]["content"]
    if timings is not None:
        timings.append({"model": model, "seconds": round(time.perf_counter() - start, 3),
                        **{key: raw.get(key) for key in OLLAMA_TIMINGS}})
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {}


def ollama_stream(messages: list[dict], schema: dict, base_url: str = NLU_BASE_URL, model: str = NLU_MODEL,
                  timeout: float = 600, max_tokens: int | None = None) -> Iterator[str]:
    """The same call as `ollama_complete`, its output in pieces as the model writes it. Closing the iterator ends the
    call, and the model stops writing."""
    body = json.dumps({"model": model, "messages": messages, "format": schema, "stream": True, "think": False,
                       "options": {"temperature": 0, "seed": 0,
                                   **({"num_predict": max_tokens} if max_tokens else {})}}).encode()
    request = urllib.request.Request(base_url + "/api/chat", body, {"Content-Type": "application/json"})
    try:
        with _open(request, timeout=timeout) as response:
            for line in response:
                yield json.loads(line).get("message", {}).get("content", "")
    except http.client.HTTPException as error:  # cut off in the middle
        raise OSError("the model's answer broke off") from error


def ollama_embed(texts: list[str], base_url: str = NLU_BASE_URL, model: str = EMBED_MODEL) -> np.ndarray:
    body = json.dumps({"model": model, "input": texts}).encode()
    request = urllib.request.Request(base_url + "/api/embed", body, {"Content-Type": "application/json"})
    with _open(request, timeout=600) as response:
        return np.asarray(json.loads(response.read())["embeddings"], dtype=np.float32)


def model_digest(name: str, base_url: str = NLU_BASE_URL) -> str:
    with _open(base_url + "/api/tags", timeout=30) as response:
        models = json.loads(response.read())["models"]
    wanted = name if ":" in name else name + ":latest"
    for item in models:
        if item["name"] == wanted:
            return item["digest"]
    raise RuntimeError(f"model {wanted} is not on {base_url}")


def load_parser(reader, complete: Complete | None = None, embed: Embed = ollama_embed) -> Parser:
    digest = model_digest(EMBED_MODEL)
    indexes = {kind: build_index(kind, entries, embed, digest) for kind, entries in graph_entries(reader).items()}
    return Parser(indexes, complete or ollama_complete, embed)

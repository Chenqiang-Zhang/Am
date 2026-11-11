"""Closed-set parsing of one Japanese request into graph IDs (N in E2_PLAN.md).

Two LLM calls at most, and the LLM never writes an ID:

1. extract: the request's mentions (a tag, a game or a studio, wanted or not, with an English rendering of the
   words), the relation to a named game, the price, and the wishes the graph cannot hold (kind "other").
2. link: for each mention, a few candidates are looked up by embedding its English rendering against the
   graph's names (tag groups, game titles, studios); the LLM picks among them, or none. A mention with no pick
   is returned in `unmatched`, to ask back about.

The result is a TurnUpdate plus `unmatched`. Prices in yen are converted at JPY_PER_USD, the graph being in USD.
"""

import hashlib
import json
import os
import re
import urllib.request
from collections.abc import Callable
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
- 合う候補がなければ、空の配列にする。

出力: 言葉 i の答えを "m{i}" に、候補の番号の配列で入れる。例: {"m0": [0], "m1": [], "m2": [3]}"""


def _schema(model: type[BaseModel]) -> dict:
    return model.model_json_schema()


PRICE_WORDS = re.compile(r"\d[\d,]*\s*(円|ドル|ﾄﾞﾙ)|[$＄]\s*\d|(?<!基本)無料(?!プレイ)|タダ|予算")
FREE_TO_PLAY = re.compile(r"基本無料|無料プレイ")


def is_price(text: str) -> bool:
    """Words about price, which the extraction sometimes lists as a mention although max_price holds them."""
    return bool(PRICE_WORDS.search(text))


class Parser:
    def __init__(self, indexes: dict[str, NameIndex], complete: Complete, embed: Embed) -> None:
        self.indexes = indexes
        self.complete = complete
        self.embed = embed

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

    def candidates(self, mentions: list[Mention]) -> list[list[Entry]]:
        """For each mention, the nearest names to its English rendering, then to its own words (the rendering of a
        Japanese title can be wrong), without repeats."""
        if not mentions:
            return []
        english = _unit(self.embed([m.english or m.text for m in mentions]))
        written = _unit(self.embed([m.text for m in mentions]))
        found = []
        for m, by_english, by_text in zip(mentions, english, written):
            index, k = self.indexes[m.kind], CANDIDATES[m.kind]
            entries = index.nearest(by_english, k, exact=normalize(m.english))
            entries += [e for e in index.nearest(by_text, k // 2, exact=normalize(m.text)) if e not in entries]
            found.append(entries)
        return found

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

    def parse(self, text: str) -> Parse:
        extraction = self.extract(text)
        mentions = [m for m in {(m.text, m.kind): m for m in extraction.mentions}.values() if not is_price(m.text)]
        linkable = [m for m in mentions if m.kind != "other"]
        unmatched = [m.text for m in mentions if m.kind == "other"]
        candidates = self.candidates(linkable)
        chosen = self.link(text, linkable, candidates) if linkable else {}
        for i, mention in enumerate(linkable):  # the LLM chose none, but one name is exactly what was said
            exact = exact_entry(candidates[i], mention.english)
            if not chosen.get(i) and exact is not None:
                chosen[i] = [exact]
        include: list[str] = []
        exclude: list[str] = []
        anchors: list[str] = []
        for i, mention in enumerate(linkable):
            ids = [e.id for e in chosen.get(i, [])]
            if not ids:
                unmatched.append(mention.text)
            elif mention.kind == "game":
                if mention.polarity == "include":
                    anchors += ids[:1]
            else:
                (include if mention.polarity == "include" else exclude).extend(ids)
        price = extraction.max_price
        if price == 0 and FREE_TO_PLAY.search(text) and not PRICE_WORDS.search(FREE_TO_PLAY.sub("", text)):
            price = None  # "基本無料" names a kind of game, not a budget
        if price is not None and extraction.currency == "JPY":
            price = round(price / JPY_PER_USD, 2)
        return Parse(include=include, exclude=exclude, anchors=anchors,
                     relation=extraction.relation if anchors else None, max_price=price, unmatched=unmatched)


# ---- the Ollama server ----

def ollama_complete(messages: list[dict], schema: dict, base_url: str = NLU_BASE_URL, model: str = NLU_MODEL) -> dict:
    body = json.dumps({"model": model, "messages": messages, "format": schema, "stream": False, "think": False,
                       "options": {"temperature": 0, "seed": 0}}).encode()
    request = urllib.request.Request(base_url + "/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        content = json.loads(response.read())["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {}


def ollama_embed(texts: list[str], base_url: str = NLU_BASE_URL, model: str = EMBED_MODEL) -> np.ndarray:
    body = json.dumps({"model": model, "input": texts}).encode()
    request = urllib.request.Request(base_url + "/api/embed", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return np.asarray(json.loads(response.read())["embeddings"], dtype=np.float32)


def model_digest(name: str, base_url: str = NLU_BASE_URL) -> str:
    with urllib.request.urlopen(base_url + "/api/tags", timeout=30) as response:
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

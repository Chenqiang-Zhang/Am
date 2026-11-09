"""The parsers N is compared with in E2 (E2_PLAN.md, 比較対象).

L: the LLM alone. Every tag group's name is in the prompt (and in the JSON schema, so it cannot invent one);
   games and studios are answered by name and looked up by normalized name only, with no embedding or alias.
C: the analysis step of the current /chat, frozen at 0ee35f7: build_analysis_prompt with the 80 most used tags,
   the aspects and the currency. It gives tag names and max_price; its tags are mapped to tag groups by name.

Both use the same LLM, temperature and seed as N, and return the fields of chat_nlu.Parse.
"""

import json

from app.api.chat_nlu import NLU_MODEL, TAG_NAMES_QUERY, normalize, ollama_complete
from app.api.chat_prompts import build_analysis_prompt
from utils.graph_reader import GraphReader

C_TAG_CHOICES = 80  # chat.py TAG_CHOICE_COUNT at 0ee35f7
JPY_PER_USD = 150

L_PROMPT = """あなたはゲーム検索の条件を読み取る係です。ユーザの1つの発言から、次をJSONで出してください。

include_tags: 欲しい特徴。タグの一覧から選ぶ（一覧にないものは出さない）
exclude_tags: 避けたい特徴。タグの一覧から選ぶ
games: 発言に出てくるゲームの正式な英語タイトル
studios: 発言に出てくる開発会社の英語の正式名
relation: games があるときの関係。似たもの "similar"、同じ開発会社の作品 "same_developer"、そのゲームを遊んでいる人がほかに遊んでいるもの "co_played"。games がなければ null
max_price: 価格の上限の数値。なければ null。「無料」は 0
currency: max_price の通貨。"USD" か "JPY"
unmatched: タグでもゲームでも会社でも表せない希望（対応言語、機種、発売時期、登場キャラクターなど）を、発言の言葉のまま

規則:
- 「〇〇を作った会社の」「〇〇と同じ開発元の」「〇〇と同じところが作った」は、games に〇〇、relation に "same_developer"。
- 同じ意味のタグが2つあれば両方選んでよい。似ているだけのタグは選ばない。

タグの一覧:
{tags}

例:
発言: レトロな見た目のレースゲームで、オンライン対戦は要らない
{{"include_tags": ["Retro", "Racing"], "exclude_tags": ["PvP"], "games": [], "studios": [], "relation": null,
 "max_price": null, "currency": null, "unmatched": []}}
発言: Half-Life 2 が好きな人がよくやってるゲームで、500円まで。PS4でも遊べるとうれしい
{{"include_tags": [], "exclude_tags": [], "games": ["Half-Life 2"], "studios": [], "relation": "co_played",
 "max_price": 500, "currency": "JPY", "unmatched": ["PS4でも遊べる"]}}
発言: ベセスダのRPG
{{"include_tags": ["RPG"], "exclude_tags": [], "games": [], "studios": ["Bethesda Game Studios"], "relation": null,
 "max_price": null, "currency": null, "unmatched": []}}"""

GAMES_QUERY = """
MATCH (g:Game) OPTIONAL MATCH (g)<-[:PLAYED]-(p:Player)
RETURN g.appid AS appid, g.name AS name, count(p) AS players
"""
STUDIOS_QUERY = "MATCH (s:Studio) RETURN s.studio_id AS id, s.name AS name"


def _clean(name: str) -> str:
    return name.replace("&amp;", "&")


def tag_groups_by_name(reader: GraphReader) -> dict[str, str]:
    """Lower-cased tag name -> tag group key."""
    return {_clean(r["name"]).lower(): "tag:" + r["tag_id"].split(":", 1)[1] for r in reader.query(TAG_NAMES_QUERY)}


class LParser:
    def __init__(self, reader: GraphReader, complete=ollama_complete) -> None:
        self.tags = tag_groups_by_name(reader)
        names: dict[str, str] = {}
        for r in reader.query(TAG_NAMES_QUERY):
            names.setdefault("tag:" + r["tag_id"].split(":", 1)[1], _clean(r["name"]))
        self.tag_names = sorted(set(names.values()))
        games: dict[str, tuple[int, str]] = {}  # the most played game of a name wins
        for r in reader.query(GAMES_QUERY):
            if r["name"]:
                key = normalize(_clean(r["name"]))
                if key not in games or r["players"] > games[key][0]:
                    games[key] = (r["players"], r["appid"])
        self.games = {k: appid for k, (_, appid) in games.items()}
        self.studios = {normalize(_clean(r["name"])): "studio:" + r["id"] for r in reader.query(STUDIOS_QUERY)
                        if r["id"] and r["name"]}
        self.complete = complete
        names_schema = {"type": "array", "items": {"type": "string", "enum": self.tag_names}}
        free = {"type": "array", "items": {"type": "string"}}
        self.schema = {"type": "object", "required": ["include_tags", "exclude_tags", "games", "studios", "relation", "max_price", "currency",
                                    "unmatched"],
                       "properties": {"include_tags": names_schema, "exclude_tags": names_schema, "games": free,
                                      "studios": free, "unmatched": free,
                                      "relation": {"enum": ["similar", "same_developer", "co_played", None]},
                                      "max_price": {"type": ["number", "null"]},
                                      "currency": {"enum": ["USD", "JPY", None]}}}
        self.prompt = L_PROMPT.format(tags=", ".join(self.tag_names))

    def parse(self, text: str) -> dict:
        raw = self.complete([{"role": "system", "content": self.prompt},
                             {"role": "user", "content": f"発言: {text}"}], self.schema)

        def strings(field):
            values = raw.get(field) if isinstance(raw, dict) else None
            return [v for v in values if isinstance(v, str)] if isinstance(values, list) else []

        unmatched = strings("unmatched")
        include = [self.tags[n.lower()] for n in strings("include_tags") if n.lower() in self.tags]
        exclude = [self.tags[n.lower()] for n in strings("exclude_tags") if n.lower() in self.tags]
        for name in strings("studios"):
            key = self.studios.get(normalize(name))
            include.append(key) if key else unmatched.append(name)
        anchors = []
        for name in strings("games"):
            appid = self.games.get(normalize(name))
            anchors.append(appid) if appid else unmatched.append(name)
        price = raw.get("max_price") if isinstance(raw.get("max_price"), (int, float)) else None
        if price is not None and raw.get("currency") == "JPY":
            price = round(price / JPY_PER_USD, 2)
        relation = raw.get("relation") if raw.get("relation") in ("similar", "same_developer", "co_played") else None
        return {"include": list(dict.fromkeys(include)), "exclude": list(dict.fromkeys(exclude)),
                "anchors": list(dict.fromkeys(anchors))[:3], "relation": relation if anchors else None,
                "max_price": price, "unmatched": unmatched}


class CParser:
    def __init__(self, reader: GraphReader, complete=ollama_complete) -> None:
        self.tags = tag_groups_by_name(reader)
        self.tag_choices = reader.top_tags(C_TAG_CHOICES)
        self.prompt = build_analysis_prompt(self.tag_choices, reader.aspect_names(), "USD", "")
        self.complete = complete

    def parse(self, text: str) -> dict:
        raw = self.complete([{"role": "system", "content": self.prompt}, {"role": "user", "content": text}], "json")
        tags = raw.get("tags") if isinstance(raw, dict) and isinstance(raw.get("tags"), list) else []
        include = [self.tags[t.lower()] for t in tags if isinstance(t, str) and t in self.tag_choices]
        price = raw.get("max_price") if isinstance(raw.get("max_price"), (int, float)) else None
        return {"include": list(dict.fromkeys(include)), "max_price": price}


def info() -> dict:
    return {"model": NLU_MODEL, "c_frozen_at": "0ee35f7", "c_tag_choices": C_TAG_CHOICES}


if __name__ == "__main__":
    print(json.dumps(info()))

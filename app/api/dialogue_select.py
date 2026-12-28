"""The LLM chooses which games come first, among those the graph found.

The retriever's order knows tags, graph paths and popularity only; a wish such as "with children" or "a sad story"
has no tag and cannot move it. So the first POOL games go to the LLM with what the graph has on them (tags, paths to
the conditions, price, a review passage or two), and it picks the TOP to show first; the rest of the list keeps the
retriever's order. The answer is limited to the given games by the JSON schema, and a failed call leaves the
retriever's order as it is. Prompt, cards and shuffling are those of eval/crs/select_proto.py, where the picks fit
30 wishes better than the retriever's first three (1.77 against 1.49 of 2) and held the hidden target in 96 of 270
dialogues against 69. The games are shuffled, since in the retriever's order the picks leaned to the first ones.

The server keeps no session, so the browser carries the user's earlier wishes (`Wish`) and sends them each turn.
"""

import hashlib
import re

from pydantic import BaseModel, Field

from .chat_evidence import facts
from .chat_evidence import Complete

POOL, TOP = 20, 3
TAGS_SHOWN = 10
REVIEW_CHARS = 160
MAX_WISHES = 5

PROMPT = """あなたはゲーム推薦の店員です。お客さんの希望と、条件に合いそうなゲームの候補を渡します。
候補を読み比べて、お客さんの希望にいちばん合う3本を、合う順に選んでください。

- 希望のすべての部分を見る。「タグにない希望」は、候補のタグやレビューから当てはまるかを読み取る。
- 避けたいことに当てはまりそうな候補は選ばない。
- 有名かどうか、候補の並び順は関係ない。
- 3本は別々の候補にする。"""
LATER = "\n- 希望が複数あるときは、前から順に言ったもの。「いまの条件」と食い違うときは、「いまの条件」が正しい。"

REVIEWS_QUERY = """
UNWIND $appids AS id
MATCH (g:Game {appid: id})<-[:ABOUT]-(r:Review)
WHERE size(r.text) > 40
RETURN id AS appid, r.text AS text ORDER BY r.votes_up DESC, r.review_id
"""


class Wish(BaseModel):
    """What the user typed in one turn, and its words that no tag covers."""

    text: str = Field(max_length=300)
    wanted: list[str] = Field(default_factory=list, max_length=10)
    avoided: list[str] = Field(default_factory=list, max_length=10)
    english: list[str] = Field(default_factory=list, max_length=10)  # the wanted ones, to look for in the reviews


def passage(text: str, words: list[str]) -> str | None:
    """The part of a review around the first of `words` it uses; its start without words."""
    text = re.sub(r"\s+", " ", text).strip()
    if not words:
        return text[:REVIEW_CHARS]
    found = re.search("|".join(rf"\b{re.escape(word)}(?:s|es)?\b" for word in words), text, re.IGNORECASE)
    if found is None:
        return None
    start = max(0, found.start() - REVIEW_CHARS // 2)
    return text[start:start + REVIEW_CHARS]


def request_text(wishes: list[Wish], conditions: list[str]) -> str:
    """The user's side of the message. One wish and nothing else is written as it was measured; the conditions are
    added when there is more to weigh (buttons, earlier turns)."""
    lines = [f"お客さんの希望: {' → '.join(wish.text for wish in wishes) or '、'.join(conditions)}"]
    for label, words in (("タグにない希望", [w for wish in wishes for w in wish.wanted]),
                         ("タグにない、避けたいこと", [w for wish in wishes for w in wish.avoided])):
        if words:
            lines.append(f"{label}: {'、'.join(dict.fromkeys(words))}")
    if wishes and conditions:
        lines.append(f"いまの条件: {'、'.join(conditions)}")
    return "\n".join(lines)


def card(label: str, view: dict, said: list[str]) -> str:
    info = view.get("info") or {}
    price = view.get("price")
    lines = [f"{label}: {view['name']}",
             f"  価格 {'無料' if price == 0 else f'${price:g}' if price is not None else '不明'}"
             + (f"、{info['year']}年" if info.get("year") else ""),
             "  タグ: " + ", ".join((info.get("top_tags") or [])[:TAGS_SHOWN])]
    paths = [fact["text"] for fact in facts(view) if fact["kind"] in ("studio", "co_play", "anchor_tag", "unmet")]
    if paths:
        lines.append("  つながり: " + "／".join(paths))
    return "\n".join(lines + [f"  レビュー: {text}" for text in said])


class Selector:
    def __init__(self, reader, complete: Complete) -> None:
        self.reader = reader
        self.complete = complete

    def reviews(self, appids: list[str], words: list[str]) -> dict[str, list[str]]:
        """Per game: a passage on `words`, if a review uses one, and the start of the most voted review."""
        texts: dict[str, list[str]] = {}
        for row in self.reader.query(REVIEWS_QUERY, appids=appids):
            texts.setdefault(row["appid"], []).append(row["text"])
        result = {}
        for appid, own in texts.items():
            about = next((p for text in own if (p := passage(text, words))), None) if words else None
            result[appid] = list(dict.fromkeys(filter(None, [about, passage(own[0], [])])))
        return result

    def select(self, views: list[dict], wishes: list[Wish], conditions: list[str]) -> list[str]:
        """The appids to show first, best first, or none when there is nothing to choose by or the call fails.
        `views` are candidate_view's, in Japanese as the prompt is; `conditions` as for `request_text`."""
        if len(views) <= TOP or not (wishes or conditions):
            return []
        by_appid = {view["appid"]: view for view in views}
        said = self.reviews(list(by_appid), [word for wish in wishes for word in wish.english])
        request = request_text(wishes, conditions)
        shown = sorted(by_appid, key=lambda appid: hashlib.sha256(f"select:{request}:{appid}".encode()).hexdigest())
        labels = {f"g{i + 1}": appid for i, appid in enumerate(shown)}
        keys = [f"pick{i + 1}" for i in range(TOP)]
        schema = {"type": "object", "required": keys,
                  "properties": {key: {"type": "string", "enum": list(labels)} for key in keys}}
        content = request + "\n\n候補:\n" + "\n".join(
            card(label, by_appid[appid], said.get(appid, [])) for label, appid in labels.items())
        prompt = PROMPT + (LATER if wishes and conditions else "")
        try:
            raw = self.complete([{"role": "system", "content": prompt}, {"role": "user", "content": content}], schema)
        except OSError:
            return []
        raw = raw if isinstance(raw, dict) else {}
        return list(dict.fromkeys(labels[raw[key]] for key in keys if raw.get(key) in labels))

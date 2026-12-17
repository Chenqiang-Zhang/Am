"""Reasons for the dialogue's recommendations, written by the LLM from the graph evidence only.

Each shown game's evidence (graph paths, dialogue_view.py) and condition checks become numbered facts in plain
words. One LLM call per turn writes, for each of the top EXPLAIN_TOP games, one or two sentences and the facts it
used. The LLM sees no game data besides the facts, and is told not to add what it knows about the games: E4 then
measures whether the sentences say only what the facts say.

Nothing here checks the sentences against the facts beyond dropping fact ids that do not exist; the raw text is
kept (and logged by dialogue.py) so that E4 measures what the LLM wrote. When the call fails, a game has no
explanation and the screen falls back to its template sentence (app/web/src/components/cardData.ts).
"""

import os
import re
from collections.abc import Callable

from .models import Lang

EXPLAIN_TOP = int(os.environ.get("DIALOGUE_EXPLAIN_TOP", "3"))
MAX_FACTS = 8  # per game; the evidence comes strongest first within a path
MAX_ANCHOR_TAGS = 4  # shared tags with an anchor can be many; the strongest few say enough
MAX_TEXT = 200

Complete = Callable[[list[dict], dict], dict]  # (messages, JSON schema) -> parsed JSON, as in chat_nlu.py

WORDS = {
    "ja": {
        "tag": "「{label}」のタグが付いている（ユーザが求めた条件）",
        "anchor_tag": "「{anchor}」と同じく「{label}」のタグが付いている",
        "studio": "「{anchor}」と同じ開発元「{label}」が作った",
        "co_play": "「{anchor}」を遊んだ人のうち {count} 人（{percent}）が、このゲームも遊んでいる",
        "exclude": "「{label}」のタグは付いていない（ユーザが避けたい条件）",
        "unmet": "「{label}」のタグは付いていない（ユーザが求めた条件のうち、合わないもの）",
        "budget": "価格は ${price:g} で、ユーザの予算に合う",
        "free": "無料で遊べる（ユーザの予算に合う）",
    },
    "en": {
        "tag": 'has the tag "{label}" (the user asked for it)',
        "anchor_tag": 'has the tag "{label}", as "{anchor}" does',
        "studio": 'made by "{label}", the developer of "{anchor}"',
        "co_play": '{count} of the players of "{anchor}" ({percent}) also played this game',
        "exclude": 'does not have the tag "{label}" (the user wants to avoid it)',
        "unmet": 'does not have the tag "{label}" (the user asked for it; this game misses it)',
        "budget": "costs ${price:g}, within the user's budget",
        "free": "free to play (within the user's budget)",
    },
}

PROMPT = {
    "ja": """あなたはゲーム推薦の理由を書く係です。ゲームごとに、番号の付いた「事実」が与えられます。
ゲームごとに、なぜこのユーザに薦めるのかを、日本語で1〜2文（全体で80字以内）にまとめてください。

守ること:
- 書いてよいのは、そのゲームの事実に書かれていることだけ。ゲームの内容、ストーリー、評判、遊び方など、事実にないことは、知っていても書かない。
- 評価や感想を足さない。「人気」「楽しめる」「面白い」「安心」「お得」「リーズナブル」「高め」のような言葉は使わない。
- 事実にある数字、タグ、ゲーム名、開発元の名前は、そのまま使う。変えたり、大げさにしたりしない。人数が少ないときに「多くの人」と書かない。
- 価格の事実は「予算に合う」と書く。高い・安いは判断しない。
- 事実の意味:
  - 「ユーザが求めた条件」：ユーザが欲しいと言い、このゲームにあるもの。
  - 「合わないもの」：ユーザが欲しいと言ったが、このゲームにはないもの。使うなら「〇〇はない」と書く。
  - 「避けたい条件」：ユーザが避けたいと言い、このゲームにはないもの。
  - 「〇〇と同じく」：ユーザが挙げたゲームと共通の特徴。
- 別のゲームの事実を混ぜない。
- 使った事実の番号を facts に入れる。

出力: ゲーム i の答えを "g{i}" に入れる。例: {"g0": {"text": "…", "facts": ["f1", "f2"]}}""",
    "en": """You write the reasons for game recommendations. Each game comes with numbered facts.
For each game, say in one or two English sentences (at most 40 words) why it is recommended to this user.

Rules:
- Say only what the game's facts say. Do not add the game's content, story, reputation or how it plays, even if you
  know it.
- Do not add judgements or feelings: no "popular", "fun", "enjoy", "great", "cheap", "pricey" and the like.
- Use the facts' numbers, tags, game names and developer names as they are. Do not change or exaggerate them. Do
  not say "many players" when the number is small.
- For a price fact, say it is within the budget. Do not judge whether it is cheap or expensive.
- What the facts mean:
  - "the user asked for it": the user wants it and this game has it.
  - "this game misses it": the user wants it and this game does not have it. If you use it, say the game lacks it.
  - "the user wants to avoid it": the user wants to avoid it and this game does not have it.
  - "as X does": a feature this game shares with a game the user named.
- Do not mix in another game's facts.
- Put the ids of the facts you used in "facts".

Output: game i's answer under "g{i}". Example: {"g0": {"text": "...", "facts": ["f1", "f2"]}}""",
}

FACT_ID = re.compile(r"^f\d+$")


def facts(candidate: dict, lang: Lang = "ja") -> list[dict]:
    """A shown game's evidence and met (or missed) conditions as numbered facts.

    `candidate` is a candidate as dialogue_view.candidate_view builds it. A fact keeps the index of its evidence
    item, if it has one, so that the screen can tell which paths the sentence used. The user's wanted tags come
    from the evidence (tag paths), not from the checks, so a tag is not said twice.
    """
    words = WORDS[lang]
    out: list[dict] = []

    def add(kind: str, text: str, evidence: int | None = None) -> None:
        # two tag groups can share a display name ("ストラテジー" for the genre and the user tag): say it once
        if len(out) < MAX_FACTS and all(fact["text"] != text for fact in out):
            out.append({"id": f"f{len(out) + 1}", "kind": kind, "text": text, "evidence": evidence})

    evidence = list(enumerate(candidate.get("evidence") or []))
    order = {"studio": 0, "co_play": 1, "anchor_tag": 2, "tag": 3}
    anchor_tags = 0
    for index, item in sorted(evidence, key=lambda pair: (order.get(pair[1]["path"], 9), pair[0])):
        path = item["path"]
        anchor = (item.get("anchor") or {}).get("name", "")
        if path == "anchor_tag":
            anchor_tags += 1
            if anchor_tags > MAX_ANCHOR_TAGS:
                continue
        if path == "co_play":
            percent = 100 * (item.get("share") or 0.0)
            # "0%" reads as nobody; under 1% is said as such
            percent_text = f"{round(percent)}%" if percent >= 1 else ("1%未満" if lang == "ja" else "under 1%")
            text = words["co_play"].format(anchor=anchor, count=item.get("count") or 0, percent=percent_text)
        else:
            text = words[path].format(anchor=anchor, label=item.get("label") or "")
        add(path, text, index)
    for check in candidate.get("checks") or []:
        if check["kind"] == "exclude" and check["ok"]:
            add("exclude", words["exclude"].format(label=check["attribute"]["label"]))
        elif check["kind"] == "include" and not check["ok"]:
            add("unmet", words["unmet"].format(label=check["attribute"]["label"]))
        elif check["kind"] == "budget" and check["ok"]:
            price = candidate.get("price")
            if price is not None:
                add("budget", words["free"] if price == 0 else words["budget"].format(price=price))
    return out


def _schema(count: int) -> dict:
    item = {"type": "object", "properties": {"text": {"type": "string"},
                                             "facts": {"type": "array", "items": {"type": "string"}}},
            "required": ["text", "facts"]}
    keys = [f"g{i}" for i in range(count)]
    return {"type": "object", "properties": {key: item for key in keys}, "required": keys}


def _user_message(games: list[tuple[dict, list[dict]]], lang: Lang) -> str:
    blocks = []
    for i, (candidate, game_facts) in enumerate(games):
        lines = [f"g{i}: {candidate['name']}"] + [f"  {fact['id']}: {fact['text']}" for fact in game_facts]
        blocks.append("\n".join(lines))
    head = "ゲームと事実:" if lang == "ja" else "Games and facts:"
    return head + "\n\n" + "\n\n".join(blocks)


class Explainer:
    """Writes the top games' reasons in one LLM call."""

    def __init__(self, complete: Complete, top: int = EXPLAIN_TOP) -> None:
        self.complete = complete
        self.top = top

    def explain(self, candidates: list[dict], lang: Lang = "ja") -> dict[str, dict]:
        """appid -> {"text", "facts" (the ids used), "all_facts"} for the top games that have facts.

        Games without facts are skipped (there is nothing to say). If the LLM call fails or a game's answer is
        empty, that game gets no entry.
        """
        games = [(candidate, game_facts) for candidate in candidates[:self.top]
                 if (game_facts := facts(candidate, lang))]
        if not games:
            return {}
        messages = [{"role": "system", "content": PROMPT[lang]},
                    {"role": "user", "content": _user_message(games, lang)}]
        try:
            raw = self.complete(messages, _schema(len(games)))
        except OSError:  # Ollama not reachable or timed out: the screen keeps its template sentences
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, dict] = {}
        for i, (candidate, game_facts) in enumerate(games):
            answer = raw.get(f"g{i}")
            if not isinstance(answer, dict):
                continue
            text = str(answer.get("text") or "").strip()[:MAX_TEXT]
            if not text:
                continue
            known = {fact["id"] for fact in game_facts}
            used = [fid for fid in answer.get("facts") or [] if isinstance(fid, str) and FACT_ID.match(fid)
                    and fid in known]
            out[candidate["appid"]] = {"text": text, "facts": list(dict.fromkeys(used)), "all_facts": game_facts}
        return out

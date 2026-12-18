"""Reasons for the dialogue's recommendations, and the system's reply, written by the LLM from given facts only.

Each shown game's evidence (graph paths, dialogue_view.py) and condition checks become numbered facts in plain
words. One LLM call per turn writes, for each of the top EXPLAIN_TOP games, one or two sentences and the facts it
used. The LLM sees no game data besides the facts, and is told not to add what it knows about the games: E4 then
measures whether the sentences say only what the facts say.

Nothing here checks the sentences against the facts beyond dropping fact ids that do not exist; the raw text is
kept (and logged by dialogue.py) so that E4 measures what the LLM wrote. When the call fails, a game has no
explanation and the screen falls back to its template sentence (app/web/src/components/cardData.ts).

`Explainer.respond` (the dialogue API) also writes the system's reply: a sentence before the cards ("intro": what
was read, how many games fit) and the next question in plain words ("ask"), from the turn's facts only
(`turn_facts`: what the user said or pressed, the conditions, the counts, the question). The reply is a second call
run alongside `explain`, whose prompt stays the one E4 measured (tag e4-frozen): asking for both in one call let the
reasons drift ("深い物語を楽しめます").
"""

import os
import re
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable

from .models import Lang

JPY_PER_USD = 150  # chat_nlu.JPY_PER_USD (not imported: chat_nlu loads numpy and the parser's prompts)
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

REPLY_PROMPT = {
    "ja": """あなたはゲーム推薦の対話で、システムの返事を書く係です。です・ます調で、やわらかく、短く書きます。
使ってよいのは「会話の事実」に書かれたことだけです。

- intro：ユーザへの返事を1〜2文。今回わかったこと（読み取った条件、ユーザの答えや操作）を受け止め、合うゲームの数を伝える。ゲームの中身や名前の一覧は書かない（カードに出る）。
- 「読み取れなかった言葉」があれば、それは条件にできなかったと伝える。
- 合うゲームがないときは、そう伝え、外せる条件があれば1つ例に挙げる。
- intro では質問しない。問いかけは ask だけに書く。
- ask：「次に聞くこと」を、ユーザへの自然な問いかけ1文にする。聞く中身は変えない（「〇〇」のタグについて聞くなら、そのタグが欲しいかを聞く）。次に聞くことがなければ空にする。
- 条件にすべて合うゲームと、一部だけ合うゲームの数が分かれているときは、すべて合う数を伝える。
- 評価や感想（「人気」「楽しめる」「おすすめの名作」など）を足さない。数字は事実のとおりに書く。

出力: {"intro": "…", "ask": "…"}""",
    "en": """You write the system's reply in a game recommendation dialogue. Be friendly and brief. Use only what the
conversation facts say.

- intro: one or two sentences to the user. Acknowledge what was learned this turn (the conditions read, the user's
  answer or action) and say how many games fit. Do not describe the games or list their names (the cards show them).
- If there are words that could not be read, say they could not be used as conditions.
- If no game fits, say so and name one condition that could be dropped, if any.
- Do not ask anything in intro; the question goes in ask only.
- ask: the next question as one natural question to the user. Do not change what is asked (for the tag "X", ask
  whether they want X). Empty if there is no next question.
- When the facts give how many games meet every condition apart from how many meet some, give the first number.
- Do not add judgements ("popular", "fun", "a classic"). Give numbers as the facts give them.

Output: {"intro": "...", "ask": "..."}""",
}
REPLY_SCHEMA = {"type": "object", "properties": {"intro": {"type": "string"}, "ask": {"type": "string"}},
                "required": ["intro", "ask"]}

TURN_WORDS = {
    "ja": {"said": "ユーザの発言：「{text}」", "read_include": "読み取った欲しい条件：{items}",
           "read_exclude": "読み取った避けたい条件：{items}", "read_anchor": "読み取ったゲーム：{items}（{relation}）",
           "read_budget": "読み取った予算：${price:g} まで{yen}", "unmatched": "読み取れなかった言葉：{items}",
           "answer": "ユーザの答え：「{label}」→ {answer}", "action": "ユーザの操作：{text}",
           "now_include": "いまの欲しい条件：{items}", "now_exclude": "いまの避けたい条件：{items}",
           "now_anchor": "いま基準にしているゲーム：{items}（{relation}）", "now_budget": "いまの予算：${price:g} まで{yen}",
           "tentative": "文章から読んだ条件は、まだ確定していない（画面で確定や取り消しができる）",
           "found": "候補のゲーム：{count}件{more}。上位{shown}件をカードで見せる",
           "full": "そのうち、文章から読んだ条件にすべて合うゲーム：{count}件{more}（ほかは一部だけ合う）",
           "none": "合うゲーム：0件", "relax": "「{label}」を外すと {count}件{more}",
           "ask_tag": "次に聞くこと：「{label}」のタグが欲しいか", "ask_studio": "次に聞くこと：開発元「{label}」の作品が欲しいか",
           "ask_price": "次に聞くこと：価格は {label} 以下がよいか", "no_ask": "次に聞くこと：なし（候補が十分に絞れた）",
           "yes": "はい", "no": "いいえ", "no_preference": "どちらでもよい", "budget": "予算", "anchor": "基準のゲーム",
           "more": "以上", "similar": "似ているゲーム", "same_developer": "同じ開発元のゲーム",
           "co_played": "同じ人に遊ばれているゲーム"},
    "en": {"said": 'The user said: "{text}"', "read_include": "Wanted conditions read: {items}",
           "read_exclude": "Conditions to avoid read: {items}", "read_anchor": "Games read: {items} ({relation})",
           "read_budget": "Budget read: up to ${price:g}{yen}", "unmatched": "Words that could not be read: {items}",
           "answer": 'The user\'s answer: "{label}" -> {answer}', "action": "The user's action: {text}",
           "now_include": "Wanted now: {items}", "now_exclude": "Avoided now: {items}",
           "now_anchor": "Games the search starts from: {items} ({relation})", "now_budget": "Budget now: up to ${price:g}{yen}",
           "tentative": "Conditions read from text are not confirmed yet (the screen lets the user confirm or drop them)",
           "found": "Candidate games: {count}{more}. The top {shown} are shown as cards",
           "full": "Of these, games meeting every condition read from text: {count}{more} (the others meet some)",
           "none": "Games that fit: 0", "relax": 'Without "{label}": {count}{more} games',
           "ask_tag": 'Next question: whether they want the tag "{label}"',
           "ask_studio": 'Next question: whether they want games by "{label}"',
           "ask_price": "Next question: whether the price should be {label} or less",
           "no_ask": "Next question: none (the list is narrow enough)",
           "yes": "yes", "no": "no", "no_preference": "no preference", "budget": "the budget", "anchor": "the base game",
           "more": " or more", "similar": "similar games", "same_developer": "games by the same developer",
           "co_played": "games played by the same people"},
}


def turn_facts(turn: dict, actions: list[str], lang: Lang = "ja", total: int | None = None,
               fully_met: int | None = None, capped: bool = False) -> list[str]:
    """The turn as plain lines for the reply: what the user said or did, the conditions, the counts, the question.

    `turn` is the "turn" of the dialogue API's response; `actions` are the user's button actions in words, which
    the response does not carry. `total` is how many candidates there are (shown plus the question's pool, a lower
    bound when `capped`); `fully_met` how many of them meet every tentative condition, when some do not.
    """
    w = TURN_WORDS[lang]
    sep = "、" if lang == "ja" else ", "
    labels = lambda items: sep.join(item["label"] for item in items)
    names = lambda items: sep.join(item["name"] for item in items)
    user, state = turn["user"], turn["state"]

    def yen(price: float) -> str:  # the graph is in USD; a Japanese user says prices in yen (chat_nlu.JPY_PER_USD)
        return f"（約{round(price * JPY_PER_USD, -1):,.0f}円）" if lang == "ja" else ""

    lines = []
    if user.get("text"):
        lines.append(w["said"].format(text=user["text"]))
        if user["include"]:
            lines.append(w["read_include"].format(items=labels(user["include"])))
        if user["exclude"]:
            lines.append(w["read_exclude"].format(items=labels(user["exclude"])))
        if user["anchors"]:
            lines.append(w["read_anchor"].format(items=names(user["anchors"]),
                                                 relation=w.get(user.get("relation") or "similar", "")))
        if user.get("max_price") is not None:
            lines.append(w["read_budget"].format(price=user["max_price"], yen=yen(user["max_price"])))
        if user.get("unmatched"):
            lines.append(w["unmatched"].format(items=sep.join(user["unmatched"])))
    if user.get("answer"):
        lines.append(w["answer"].format(label=user["answer"]["question"]["label"], answer=w[user["answer"]["answer"]]))
    lines += [w["action"].format(text=text) for text in actions]
    if state["include"]:
        lines.append(w["now_include"].format(items=labels(state["include"])))
    if state["exclude"]:
        lines.append(w["now_exclude"].format(items=labels(state["exclude"])))
    if state["anchors"]:
        lines.append(w["now_anchor"].format(items=names(state["anchors"]),
                                            relation=w.get(state.get("relation") or "similar", "")))
    if state.get("max_price") is not None:
        lines.append(w["now_budget"].format(price=state["max_price"], yen=yen(state["max_price"])))
    if state.get("tentative") or state.get("tentative_relation"):
        lines.append(w["tentative"])
    candidates = turn["candidates"]
    if candidates:
        more = w["more"] if capped else ""
        lines.append(w["found"].format(count=total if total is not None else len(candidates), more=more,
                                       shown=len(candidates)))
        if fully_met is not None and total is not None and fully_met < total:
            lines.append(w["full"].format(count=fully_met, more=more if fully_met else ""))
    else:
        lines.append(w["none"])
        for option in turn.get("relax") or []:
            label = (option.get("attribute") or {}).get("label") or w[option["kind"]]
            lines.append(w["relax"].format(label=label, count=option["count"], more=w["more"] if option["capped"] else ""))
    question = turn.get("question")
    if question:
        lines.append(w["ask_" + question["kind"]].format(label=question["label"]))
    elif candidates:
        lines.append(w["no_ask"])
    return lines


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
        return _read_games(raw, games)

    def reply(self, lines: list[str], lang: Lang = "ja") -> dict | None:
        """The system's reply {"intro", "ask"} from the turn's facts, or None if the call fails."""
        head = "会話の事実:" if lang == "ja" else "Conversation facts:"
        messages = [{"role": "system", "content": REPLY_PROMPT[lang]},
                    {"role": "user", "content": head + "\n" + "\n".join(f"- {line}" for line in lines)}]
        try:
            raw = self.complete(messages, REPLY_SCHEMA)
        except OSError:
            return None
        if not isinstance(raw, dict):
            return None
        intro = str(raw.get("intro") or "").strip()[:MAX_TEXT]
        ask = str(raw.get("ask") or "").strip()[:MAX_TEXT]
        return {"intro": intro, "ask": ask or None} if intro else None

    def respond(self, candidates: list[dict], lines: list[str], lang: Lang = "ja") -> dict:
        """The reply and the top games' reasons, as two calls run side by side."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            reasons = pool.submit(self.explain, candidates, lang)
            reply = pool.submit(self.reply, lines, lang)
            return {"reply": reply.result(), "explanations": reasons.result()}


def _read_games(raw, games: list[tuple[dict, list[dict]]]) -> dict[str, dict]:
    """The LLM's reason per game, with the cited fact ids that exist; games with an empty answer are left out."""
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

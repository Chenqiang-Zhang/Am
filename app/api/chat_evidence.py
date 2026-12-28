"""Reasons for the dialogue's recommendations, and the system's reply, written by the LLM from given facts only.

Each shown game's evidence (graph paths, dialogue_view.py) and condition checks become numbered facts in plain
words. One LLM call per turn writes, for each of the top EXPLAIN_TOP games, one or two sentences and the facts it
used. The LLM sees no game data besides the facts, and is told not to add what it knows about the games: E4 then
measures whether the sentences say only what the facts say.

Nothing here checks the sentences against the facts beyond dropping fact ids that do not exist; the raw text is
kept (and logged by dialogue.py) so that E4 measures what the LLM wrote. When the call fails, a game has no
explanation and the screen falls back to its template sentence (app/web/src/components/cardData.ts).

`Explainer.reply` writes the system's reply: a sentence before the cards ("intro": what was read, how many games
fit) and the next question in plain words ("ask"), from the turn's facts only (`turn_facts`: what the user said or
pressed, the conditions, the counts, the question). It is a call of its own, before `explain`, whose prompt stays the
one E4 measured (tag e4-frozen): asking for both in one call let the reasons drift ("深い物語を楽しめます"), and the
reply can be shown while the reasons, which take about twice as long, are being written. The dialogue API shows each
part of both as soon as the model has written it (`reply_parts`, `explain_parts`). A reply whose intro says that no
game fits while games are shown (`says_none_fit`), or that it looks for what the user avoids (`misstates`) is
dropped, so the screen shows its template sentences, as when the call fails.

Words that no tag was found for are not the LLM's to tell: qwen3.5:9b passed over them ("条件に合う作品が含まれているか
確認してみましょう") or claimed to have understood. The screen says so itself, in a fixed sentence before the reply
(LiveDialogue.tsx), as it words an offer to use another tag (chat_offer.py); the facts of such a turn leave out the
user's message and the offer.
"""

import json
import os
import re
import unicodedata
from collections.abc import Callable, Generator, Iterable, Iterator

from .models import Lang

JPY_PER_USD = 150  # chat_nlu.JPY_PER_USD (not imported: chat_nlu loads numpy and the parser's prompts)
EXPLAIN_TOP = int(os.environ.get("DIALOGUE_EXPLAIN_TOP", "3"))
MAX_FACTS = 8  # per game; the evidence comes strongest first within a path
MAX_ANCHOR_TAGS = 4  # shared tags with an anchor can be many; the strongest few say enough
MAX_TEXT = 200

Complete = Callable[[list[dict], dict], dict]  # (messages, JSON schema) -> parsed JSON, as in chat_nlu.py
Stream = Callable[[list[dict], dict], Iterator[str]]  # the same call, giving the JSON's text in pieces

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
- 「条件から外した」「欲しい条件に変えた」「避ける条件に変えた」「基準のゲームから外した」「予算の条件を外した」があれば、それを短く伝える。名前は事実のとおりに書き、外した条件を、いまの条件として書かない。
- 「変えていない」とあれば、その条件は前からそのまま（欲しい、または避けたい）だと短く伝える。外した、変えた、いま加えた、とは書かない。
- 「答えは読み取らなかった」とあれば、ユーザが質問に答えたことにしない。
- 「うまく読み取れなかった」とあれば、そう伝え、条件は変えていないと言う。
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
- If conditions were dropped or changed (dropped from the conditions, changed from avoided to wanted or from
  wanted to avoided, no longer searched from, the budget dropped), say so briefly, naming them as the facts do. Do
  not present a dropped condition as a current one.
- If the facts say that something was wanted or avoided all along, say briefly that it still is. Do not say that it was
  dropped, changed or just added.
- If the facts say that no answer to the question was read, do not say that the user answered it.
- If the message could not be read, say so, and that the conditions are unchanged.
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

# The intro says that no game fits or none was found ("今回は合うゲームが見つかりませんでした", "I couldn't find any").
# qwen3.5:9b wrote that once with ten games on the screen. Not "申し訳ございません" / "申し訳ありませんでした", nor
# "避けたい条件はありませんでした", nor "0件" inside "上位10件".
NONE_FIT = re.compile(
    r"見つかりません|見つからなかった|見つからず|(?<!申し訳)(?<!条件は)(?<!条件が)ありませんでした"
    r"|(?<!申し訳)(?<!問題)(?<!間違い)ございません"
    r"|(?<![\d,.])0\s*件|[1一]件も(ない|なかった|あり)|(合う|該当する|当てはまる)(ゲーム|もの|作品)(は|が)(ない|なかった|ありません)"
    r"|\bno (matching |suitable )?games?\b|\bnone (of (them|the games) )?(fits?|match(es)?)\b|\bcould(n'?t| not) find\b"
    r"|\bfound (nothing|no)\b|\bnothing (fits|matches|matched)\b|\b(0|zero) (games|matches|results)\b|\bno results\b",
    re.IGNORECASE)
# a sentence about words that could not be read, not about games ("「猫」に合うタグは見つかりませんでした")
ABOUT_WORDS = re.compile(r"タグ|言葉|単語|\btags?\b|\bwords?\b|\bterms?\b", re.IGNORECASE)
ABOUT_GAMES = re.compile(r"ゲーム|作品|候補|タイトル|\bgames?\b|\btitles?\b", re.IGNORECASE)
# a sentence about the games that meet every condition or only some: "すべての条件に合うゲームは0件でした" is what the
# facts say when the tentative conditions split the list (turn_facts "full"), and the prompt asks for that number
PARTIAL = re.compile(r"すべて|全て|全部|一部|\bevery condition|\ball (of )?(the |your )?conditions"
                     r"|\bsome of (the |your )?conditions|\bpart(ly|ially)\b", re.IGNORECASE)
# a sentence that says nothing on its own: an apology (for what is not so), or only "承知いたしました。"
FILLER = re.compile(r"申し訳|すみません|ごめん|残念|\bsorry\b|\bunfortunately\b|\bapolog"
                    r"|^\s*(承知|了解|かしこまり|わかりました|分かりました|got it|okay|sure|understood)[^、,]*$", re.IGNORECASE)
# a count the model left open: "すべて合うものが〇件、一部だけ合うものが△件です"
LEFT_OPEN = re.compile(r"[〇○◯△□]+\s*(件|本|個|作)")
SENTENCES = re.compile(r".+?(?:[。!?！？\n]+|\.(?=\s)|$)\s*", re.DOTALL)  # each with its end mark
SENTENCE_END = re.compile(r"(?<=[。!?\n])|(?<=\.)\s+")


def says_none_fit(intro: str, split: bool = True) -> bool:
    """Whether the reply's intro says that no game fits. A sentence about words that could not be read does not
    count, unless it speaks of games too, and neither does one about the games that meet every condition or some
    when the facts count those (`split`). Without that count every game shown meets them all."""
    for sentence in SENTENCE_END.split(unicodedata.normalize("NFKC", intro)):
        if NONE_FIT.search(sentence) and not (split and PARTIAL.search(sentence)) and \
                (ABOUT_GAMES.search(sentence) or not ABOUT_WORDS.search(sentence)):
            return True
    return False


# The intro looks for what the user avoids ("2D のゲームを探します" with 2D avoided). qwen3.5:9b wrote that against the
# facts and the prompt, and rewording them did not stop it. Matched on the sentence without spaces, lowercased.
SOUGHT = re.compile(r"探し|探す|絞り込|で絞|見つけ|見つか|のゲームで|lookingfor|found|search")
AVOIDING = re.compile(r"避け|除|外|苦手|含ま|以外|なし|無し|ない|ません|出さ|嫌|抜き|not|without|no(?![a-z])|avoid|exclud|except")


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def misstates(intro: str, avoided: list[str]) -> bool:
    """Whether the reply's intro says that it looks for a condition the user avoids (`avoided`, labels): a sentence
    with it and "探します" / "見つかりました" / "のゲームで", without a word of avoiding."""
    labels = {_compact(label) for label in avoided} - {""}
    for sentence in SENTENCE_END.split(unicodedata.normalize("NFKC", intro)):
        compact = _compact(sentence)
        if SOUGHT.search(compact) and not AVOIDING.search(compact) and any(label in compact for label in labels):
            return True
    return False


def _true_part(intro: str, shown: int, avoided: list[str], split: bool) -> str:
    """The intro without the sentences that are wrong on this screen. The rest stands: "インディーは引き続き希望条件として
    残しますね。…合うゲームが見つかりませんでした。" was written over ten games, and its first half answers the user. A
    question belongs in ask: with nothing read yet, the intro asked for a genre besides the question on screen."""
    parts = [part for part in SENTENCES.findall(intro) if not part.rstrip().endswith(("?", "？"))]
    true = [part for part in parts if not (shown and says_none_fit(part, split)) and not misstates(part, avoided)
            and not LEFT_OPEN.search(part)]
    if len(true) < len(parts):
        true = [part for part in true if not FILLER.search(part)]
    return "".join(true).strip()


# Without these words (the budget alone, or "変えていない") the reply took the amount of an ironic message for the budget
KEPT_JA = "この発言は予算の変更ではない（出てきた金額は予算ではない）。"
KEPT_EN = "This message does not change the budget (an amount in it is not one). "
TURN_WORDS = {
    "ja": {"said": "ユーザの発言：「{text}」", "read_include": "読み取った欲しい条件：{items}",
           "read_exclude": "読み取った避けたい条件：{items}", "read_anchor": "読み取ったゲーム：{items}（{relation}）",
           "read_budget": "読み取った予算：${price:g} まで{yen}", "read_min_budget": "読み取った予算：${price:g} より上",
           "fallback": "この発言はうまく読み取れなかった。条件は変えていない",
           # "取り消した条件：2D" alone read to qwen3.5:9b as if the user's "3D" were dropped and 2D kept
           "removed_include": "ユーザの言葉に合わせて欲しい条件から外した：{items}（いまは条件にしていない）",
           "removed_exclude": "ユーザの言葉に合わせて避けたい条件から外した：{items}（いまは条件にしていない）",
           "kept_include": "前から欲しい条件で、変えていない：{items}", "kept_exclude": "前から避けたい条件で、変えていない：{items}",
           "reversed_in": "避ける条件から欲しい条件に変えた：{items}", "reversed_out": "欲しい条件から避ける条件に変えた：{items}",
           "dropped_anchor": "基準のゲームから外した：{items}", "cleared_budget": "予算の条件を外した",
           "changed_budget": "予算の条件を改めた", "kept_budget": KEPT_JA + "前からの予算のまま：${price:g} まで{yen}",
           "kept_min_budget": KEPT_JA + "前からの予算のまま：${price:g} より上",
           "kept_no_budget": "この発言は予算の希望ではない（出てきた金額は予算ではない）。予算の条件は前からない",
           "answer": "ユーザの答え：「{label}」→ {answer}", "typed_answer": "ユーザの答え（文章から読んだ）：「{label}」→ {answer}",
           "declined": "ユーザは、いまの条件のままでいいと言った",
           "unanswered": "質問「{label}」への答えは読み取らなかった", "action": "ユーザの操作：{text}",
           "now_include": "いまの欲しい条件：{items}", "now_exclude": "いまの避けたい条件：{items}",
           "now_anchor": "いま基準にしているゲーム：{items}（{relation}）", "now_budget": "いまの予算：${price:g} まで{yen}",
           "now_min_budget": "いまの予算：${price:g} より上",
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
           "read_budget": "Budget read: up to ${price:g}{yen}", "read_min_budget": "Budget read: more than ${price:g}",
           "fallback": "Could not read this message; the conditions are unchanged",
           "removed_include": "Dropped from the wanted conditions as the user said: {items} (no longer conditions)",
           "removed_exclude": "Dropped from the conditions to avoid as the user said: {items} (no longer conditions)",
           "kept_include": "Wanted all along, unchanged: {items}", "kept_exclude": "Avoided all along, unchanged: {items}",
           "reversed_in": "Changed from avoided to wanted: {items}", "reversed_out": "Changed from wanted to avoided: {items}",
           "dropped_anchor": "No longer searching from: {items}", "cleared_budget": "Dropped the budget",
           "changed_budget": "Changed the budget", "kept_budget": KEPT_EN + "It is still up to ${price:g}{yen}",
           "kept_min_budget": KEPT_EN + "It is still more than ${price:g}",
           "kept_no_budget": "This message asks for no budget (an amount in it is not one). There was none before either",
           "answer": 'The user\'s answer: "{label}" -> {answer}',
           "typed_answer": 'The user\'s answer (read from text): "{label}" -> {answer}',
           "declined": "The user said the conditions are fine as they are",
           "unanswered": 'Did not read an answer to the question about "{label}"', "action": "The user's action: {text}",
           "now_include": "Wanted now: {items}", "now_exclude": "Avoided now: {items}",
           "now_anchor": "Games the search starts from: {items} ({relation})", "now_budget": "Budget now: up to ${price:g}{yen}",
           "now_min_budget": "Budget now: more than ${price:g}",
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
    bound when `capped`); `fully_met` how many of them meet every tentative condition, when some do not. A message
    read in context (chat_context.py) also says what it took back or turned round, whether it answered the question
    on screen, and whether it could be read at all. What the screen says itself is left out: that some words could not
    be used (with them the user's message, which holds them, and that it did not answer the question), and a question
    that offers another tag for them.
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
        if not user.get("unmatched"):
            lines.append(w["said"].format(text=user["text"]))
        if user.get("fallback"):
            lines.append(w["fallback"])
        for name in ("removed", "kept"):
            for side in ("include", "exclude"):  # the side is said: the model took it from the user's 嫌 or 好き
                items = [item for item in user.get(name) or [] if item["side"] == side]
                if items:
                    lines.append(w[f"{name}_{side}"].format(items=labels(items)))
        for now, key in (("include", "reversed_in"), ("exclude", "reversed_out")):
            turned = [item for item in user.get("reversed") or [] if item.get("now") == now]
            if turned:
                lines.append(w[key].format(items=labels(turned)))
        if user.get("dropped_anchors"):
            lines.append(w["dropped_anchor"].format(items=names(user["dropped_anchors"])))
        if user.get("cleared_budget"):
            limited = state.get("max_price") is not None or state.get("min_price") is not None
            lines.append(w["changed_budget" if limited else "cleared_budget"])
        elif user.get("kept_budget"):
            most, least = state.get("max_price"), state.get("min_price")
            lines.append(w["kept_budget"].format(price=most, yen=yen(most)) if most is not None else
                         w["kept_min_budget"].format(price=least) if least is not None else w["kept_no_budget"])
        if user["include"]:
            lines.append(w["read_include"].format(items=labels(user["include"])))
        if user["exclude"]:
            lines.append(w["read_exclude"].format(items=labels(user["exclude"])))
        if user["anchors"]:
            lines.append(w["read_anchor"].format(items=names(user["anchors"]),
                                                 relation=w.get(user.get("relation") or "similar", "")))
        if user.get("max_price") is not None:
            lines.append(w["read_budget"].format(price=user["max_price"], yen=yen(user["max_price"])))
        if user.get("min_price") is not None:
            lines.append(w["read_min_budget"].format(price=user["min_price"]))
    if user.get("answer"):
        answer = user["answer"]
        if answer.get("offer") and answer["answer"] == "no_preference":  # its tag named, the reply took it for wanted
            lines.append(w["declined"])
        else:
            lines.append(w["typed_answer" if answer.get("typed") else "answer"].format(
                label=answer["question"]["label"], answer=w[answer["answer"]]))
    elif user.get("unanswered") and not user.get("unmatched"):  # else the reply takes the one for the other
        lines.append(w["unanswered"].format(label=user["unanswered"]["label"]))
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
    if state.get("min_price") is not None:
        lines.append(w["now_min_budget"].format(price=state["min_price"]))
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
    if turn.get("offer"):
        pass
    elif question:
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


FIELD = re.compile(r'\s*[{,]\s*("(?:[^"\\]|\\.)*")\s*:\s*')


def written_fields(pieces: Iterable[str]) -> Iterator[tuple[str, object]]:
    """The fields of a JSON object that arrives in pieces, each as soon as its value is complete (a string, a list or an
    object: the end of a number would not show)."""
    decoder = json.JSONDecoder()
    text, at = "", 0
    for piece in pieces:
        text += piece
        while field := FIELD.match(text, at):
            try:
                value, at = decoder.raw_decode(text, field.end())
            except ValueError:
                break  # not all of it is there yet
            yield json.loads(field[1]), value


class Explainer:
    """Writes the system's reply, and the top games' reasons in one LLM call.

    With `stream`, which gives a call's output in pieces, `reply_parts` and `explain_parts` give each part as soon as the
    model has written it. Without, the parts come together when `complete` returns.
    """

    def __init__(self, complete: Complete, top: int = EXPLAIN_TOP, stream: Stream | None = None) -> None:
        self.complete = complete
        self.top = top
        self.stream = stream

    def _fields(self, messages: list[dict], schema: dict) -> Iterator[tuple[str, object]]:
        """The answer's fields in the schema's order; none more once the call fails."""
        try:
            if self.stream is not None:
                yield from written_fields(self.stream(messages, schema))
                return
            raw = self.complete(messages, schema)
        except OSError:  # Ollama not reachable or timed out: the screen keeps its template sentences
            return
        if isinstance(raw, dict):
            yield from ((name, raw[name]) for name in schema["properties"] if name in raw)

    def told(self, candidates: list[dict], lang: Lang = "ja") -> list[tuple[dict, list[dict]]]:
        """The games `explain` writes a reason for, with their facts: of the top ones, those that have facts."""
        return [(candidate, game_facts) for candidate in candidates[:self.top]
                if (game_facts := facts(candidate, lang))]

    def explain(self, candidates: list[dict], lang: Lang = "ja") -> dict[str, dict]:
        """appid -> {"text", "facts" (the ids used), "all_facts"} for the top games that have facts.

        Games without facts are skipped (there is nothing to say). If the LLM call fails or a game's answer is
        empty, that game gets no entry.
        """
        return dict(self.explain_parts(candidates, lang))

    def explain_parts(self, candidates: list[dict], lang: Lang = "ja") -> Iterator[tuple[str, dict]]:
        """`explain`'s entries (appid, reason), one by one."""
        games = self.told(candidates, lang)
        if not games:
            return
        messages = [{"role": "system", "content": PROMPT[lang]},
                    {"role": "user", "content": _user_message(games, lang)}]
        by_name = {f"g{i}": game for i, game in enumerate(games)}
        for name, answer in self._fields(messages, _schema(len(games))):
            if name in by_name and (reason := _read_reason(answer, by_name[name][1])):
                yield by_name[name][0]["appid"], reason

    def reply(self, lines: list[str], lang: Lang = "ja", shown: int = 0,
              avoided: list[str] | None = None) -> dict | None:
        """The system's reply {"intro", "ask"} from the turn's facts, or None if the call fails or nothing is left of
        the intro: a sentence that says that no game fits while `shown` games are on the screen, or that looks for a
        condition of `avoided` (labels), is left out (_true_part). Without a reply the screen keeps its template
        sentences, which give the count."""
        reply = None
        for reply in self.reply_parts(lines, lang, shown, avoided):
            pass
        return reply

    def reply_parts(self, lines: list[str], lang: Lang = "ja", shown: int = 0,
                    avoided: list[str] | None = None) -> Generator[dict, None, None]:
        """`reply` as it is written: with the intro alone ("ask" is None), then with the question too, if there is
        one. Nothing where `reply` is None."""
        head = "会話の事実:" if lang == "ja" else "Conversation facts:"
        messages = [{"role": "system", "content": REPLY_PROMPT[lang]},
                    {"role": "user", "content": head + "\n" + "\n".join(f"- {line}" for line in lines)}]
        intro = ""
        for name, value in self._fields(messages, REPLY_SCHEMA):
            text = str(value or "")
            if name == "intro":
                full = TURN_WORDS[lang]["full"].split("{")[0]  # the line that counts the games meeting every condition
                split = any(line.startswith(full) for line in lines)
                intro = _true_part(text, shown, avoided or [], split)[:MAX_TEXT]
                if not intro:
                    return
                yield {"intro": intro, "ask": None}
            elif name == "ask" and intro and (ask := text.strip()[:MAX_TEXT]):
                yield {"intro": intro, "ask": ask}


def _read_reason(answer, game_facts: list[dict]) -> dict | None:
    """The LLM's reason for one game, with the cited fact ids that exist; None for an empty answer."""
    text = str(answer.get("text") or "").strip()[:MAX_TEXT] if isinstance(answer, dict) else ""
    if not text:
        return None
    known = {fact["id"] for fact in game_facts}
    used = [fid for fid in answer.get("facts") or [] if isinstance(fid, str) and FACT_ID.match(fid) and fid in known]
    return {"text": text, "facts": list(dict.fromkeys(used)), "all_facts": game_facts}

"""The system's reply in the dialogue: the LLM acknowledges and asks, the program states what must be right.

The first version let the LLM write the whole reply (chat_evidence.Explainer.reply, frozen with E4 but never
measured), and it said no game fitted while showing ten, and took a "no" to a budget for the budget. Here answers,
counts, words that could not be read and undone readings are sentences of the program; the LLM acknowledges free
text and card buttons only, and an acknowledgement that talks about results is dropped. The reasons
under the games stay Explainer's, with the prompt E4 measured.
"""

import re

from .chat_evidence import MAX_TEXT, REPLY_SCHEMA, Explainer, turn_facts
from .dialogue_select import TOP
from .models import Lang

PROMPT = {
    "ja": """あなたはゲーム推薦の対話で、システムの返事を書く係です。です・ます調で、やわらかく、短く書きます。
使ってよいのは「会話の事実」に書かれたことだけです。

- intro：今回わかった条件や答えを受け止める1文。欲しいことと避けたいことを取り違えない。
  ゲームの数、見つかったかどうかは書かない（別に表示する）。質問もしない。
  「次に聞くこと」は、まだ決まっていないので intro に書かない。
- ask：「次に聞くこと」を、ユーザへの自然な問いかけ1文にする。聞く中身は変えない（「〇〇」のタグについて聞くなら、そのタグが欲しいかを聞く）。次に聞くことがなければ空にする。
- 評価や感想（「人気」「楽しめる」など）を足さない。数字は事実のとおりに書く。

出力: {"intro": "…", "ask": "…"}""",
    "en": """You write the system's reply in a game recommendation dialogue. Be friendly and brief. Use only what the
conversation facts say.

- intro: one sentence that acknowledges the conditions or the answer learned this turn. Do not mix up what is wanted
  and what is avoided. Leave out how many games there are and whether any were found (the screen says it). Do not
  ask anything. The next question is not decided yet: leave it out of intro.
- ask: the next question as one natural question to the user. Do not change what is asked (for the tag "X", ask
  whether they want X). Empty if there is no next question.
- Do not add judgements ("popular", "fun"). Give numbers as the facts give them.

Output: {"intro": "...", "ask": "..."}""",
}

WORDS = {
    "ja": {"undone": "失礼しました。直前の読み取り（{items}）を取り消しました。",
           "undone_nothing": "失礼しました。うまく読み取れていないようです。もう少し詳しく教えてください。",
           "still_instead": "「{word}」は避けたいのですね。ただ、「{word}」というタグがないため、そのままでは条件にできません。",
           "covered": "「{word}」というタグはないので、近いタグ（{tags}）が付いたゲームを避けて探します。",
           "still_covered": "「{word}」は避けたいのですね。近いタグ（{tags}）が付いたゲームは、もう避けています。",
           "narrow": "「{label}」のゲームに絞りますか？",
           "yes": "「{label}」を条件に加えました。", "no": "「{label}」は避けて探します。",
           "no_preference": "「{label}」にはこだわらずに探します。", "price_yes": "予算を {label} までにしました。",
           "price_open": "予算は条件にせずに探します。",
           "unmatched": "「{items}」は、条件にできませんでした。",
           "considered": "「{items}」というタグはないので絞り込みには使えませんが、上の{top}件を選ぶときに考えに入れました。",
           "considered_all": "はっきりした条件は読み取れませんでしたが、上の{top}件を選ぶときに考えに入れました。", "sep": "」「",
           "none": "条件に合うゲームは見つかりませんでした。",
           "no_conditions": "まだ条件がないので、よく遊ばれているゲームから出しています。",
           "all": "条件に合うゲームは{count}件{more}あります。",
           "partly": "条件にすべて合うゲームは{count}件です。",
           "nearest": "条件にすべて合うゲームはなかったので、近いものを出しています。",
           "more": "以上", "instead": "「{word}」の代わりに、「{label}」のゲームを探しますか？",
           "join": ""},
    "en": {"undone": "Sorry about that. I took back what I had read last ({items}).",
           "undone_nothing": "Sorry, I seem to have misread you. Could you tell me a little more?",
           "still_instead": 'You want to avoid "{word}", but there is no such tag, so it cannot be a condition as it is.',
           "covered": 'There is no tag for "{word}", so I will avoid games with tags close to it ({tags}).',
           "still_covered": 'You want to avoid "{word}": games with tags close to it ({tags}) are already left out.',
           "narrow": 'Shall I keep to "{label}" games?',
           "yes": 'I added "{label}".', "no": 'I will avoid "{label}".',
           "no_preference": 'I will not mind "{label}" either way.', "price_yes": "I set the budget to {label}.",
           "price_open": "I will leave the budget open.",
           "unmatched": 'I could not use "{items}" as a condition.',
           "considered": 'There is no tag for "{items}", so it cannot narrow the list, but I weighed it for the first '
                         "{top} games.",
           "considered_all": "I found no clear condition in that, but I weighed it for the first {top} games.", "sep": '", "',
           "none": "No game fits these conditions.",
           "no_conditions": "There are no conditions yet, so these are widely played games.",
           "all": "{count}{more} games fit.", "partly": "{count} games fit every condition.",
           "nearest": "No game fits every condition, so these are the nearest ones.",
           "more": " or more", "instead": 'Instead of "{word}", shall I look for "{label}" games?', "join": " "},
}

# an acknowledgement that states results, which are the program's to state
RESULTS = re.compile(r"\d\s*件|見つか|見当た|該当|ございません|\bfound\b|\bno games?\b|\d+ games?\b", re.IGNORECASE)


class DialogueWriter(Explainer):
    """Explainer with this module's prompt for the reply; `lines` come from `acknowledgement_facts`."""

    def reply(self, lines: list[str], lang: Lang = "ja") -> dict | None:
        if not lines:
            return None
        head = "会話の事実:" if lang == "ja" else "Conversation facts:"
        messages = [{"role": "system", "content": PROMPT[lang]},
                    {"role": "user", "content": head + "\n" + "\n".join(f"- {line}" for line in lines)}]
        try:
            raw = self.complete(messages, REPLY_SCHEMA)
        except OSError:
            return None
        if not isinstance(raw, dict):
            return None
        intro = str(raw.get("intro") or "").strip()[:MAX_TEXT]
        ask = str(raw.get("ask") or "").strip()[:MAX_TEXT]
        return {"intro": intro, "ask": ask or None}


def acknowledgement_facts(turn: dict, actions: list[str], lang: Lang) -> list[str]:
    """The turn's facts without results: what was said and read, the conditions, and the next question.

    turn_facts ends with the count of games (one line when there are none) and then the question, so the facts of
    the same turn without games, less that line, are the ones about the user. When a word could not be read, the
    user's own sentence is left out, or the acknowledgement repeats the word as if it had been.
    """
    first = 1 if turn["user"].get("text") and turn["user"].get("unmatched") else 0
    user = {**turn["user"], "unmatched": [], "answer": None}
    lines = turn_facts({**turn, "user": user, "candidates": [], "relax": [], "question": None}, actions, lang)[first:-1]
    if turn.get("question"):
        lines.append(turn_facts({**turn, "user": user}, actions, lang)[-1])
    return lines


def oversteps(intro: str, turn: dict, facts: list[str]) -> bool:
    """Whether an acknowledgement states results, or takes the next question for something settled."""
    question = turn.get("question")
    known = "\n".join(facts[:-1] if question else facts)
    return bool(RESULTS.search(intro) or question and question["label"] in intro and question["label"] not in known)


def learned(turn: dict, actions: list[str]) -> bool:
    """Whether the turn gave the system something to acknowledge."""
    user = turn["user"]
    return bool(actions or user["include"] or user["exclude"] or user["anchors"] or user.get("max_price") is not None)


def answered(user: dict, declined_instead: bool, lang: Lang) -> str:
    """What an answer changed. Declining an alternative leaves it open, as no preference does."""
    question, answer = user["answer"]["question"], user["answer"]["answer"]
    if question["kind"] == "price":
        word = "price_yes" if answer == "yes" else "price_open"
    else:
        word = "no_preference" if declined_instead and answer == "no" else answer
    return WORDS[lang][word].format(label=question["label"])


def compose(written: dict | None, turn: dict, actions: list[str], lang: Lang, total: int, fully_met: int | None,
            capped: bool, undone: list[str] | None, instead: str | None, last_instead: str | None = None,
            repeated: bool = False, considered: bool = False) -> dict:
    """The reply on screen. `undone` are the taken-back conditions in words (None: no correction this turn),
    `instead` the word this turn's question offers an alternative to, `last_instead` the last one's, `fully_met` how
    many games meet every tentative condition (None without tentative conditions), `repeated` whether the user only
    said the last turn's avoided word again, `considered` whether the LLM chose the first games, which weighs the
    words without a tag too. The tags avoided for a word (turn["covered"]) are all named, as they
    are the system's choice and not the user's."""
    w, user, state = WORDS[lang], turn["user"], turn["state"]
    written = written or {}
    parts = []
    if undone is not None:
        parts.append(w["undone"].format(items="、".join(undone) if lang == "ja" else ", ".join(undone)) if undone
                     else "" if learned(turn, actions) or user.get("unmatched") or turn.get("covered")
                     else w["still_instead"].format(word=instead) if instead else w["undone_nothing"])
    if user.get("answer"):
        parts.append(answered(user, last_instead is not None, lang))
    intro = written.get("intro") or ""
    if learned(turn, actions) and not oversteps(intro, turn, acknowledgement_facts(turn, actions, lang)):
        parts.append(intro)
    for item in turn.get("covered") or []:
        tags = "、".join(tag["label"] for tag in item["tags"]) if lang == "ja" else ", ".join(
            tag["label"] for tag in item["tags"])
        parts.append(w["still_covered" if repeated else "covered"].format(word=item["word"], tags=tags))
    if user.get("unmatched"):
        parts.append(w["considered" if considered else "unmatched"].format(items=w["sep"].join(user["unmatched"]), top=TOP))
    elif considered and user.get("text") and not (learned(turn, actions) or user.get("answer") or turn.get("covered")
                                                  or undone is not None or repeated):
        parts.append(w["considered_all"].format(top=TOP))
    more = w["more"] if capped else ""
    if not turn["candidates"]:
        parts.append(w["none"])
    elif not (state["include"] or state["exclude"] or state["anchors"] or state["max_price"] is not None
              or state["min_price"] is not None):
        parts.append(w["no_conditions"])
    elif fully_met is None or fully_met >= total:
        parts.append(w["all"].format(count=total, more=more))
    elif fully_met:
        parts.append(w["partly"].format(count=fully_met))  # exact: the games that fit all come first in the pool
    else:
        parts.append(w["nearest"])
    ask = written.get("ask")
    if instead is not None and turn.get("question"):
        covered = any(item["word"] == instead for item in turn.get("covered") or [])
        ask = w["narrow" if covered else "instead"].format(word=instead, label=turn["question"]["label"])
    return {"intro": w["join"].join(part for part in parts if part), "ask": ask if turn.get("question") else None}

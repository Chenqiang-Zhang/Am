"""How the dialogue reads what the user types, around the parser the evaluations froze (chat_nlu.py, unchanged).

- CheckedParser: the v3 parser plus a check that each linked tag means the same as the user's word. The link step
  picks among near names, so it can take the opposite one ("3D" -> 2D). A link that is not letter for letter goes
  through one more LLM call; only "same" and "close" links stay, and the other words are returned as unmatched.
  When the user avoids a word and the graph only has its opposite, `instead` names that tag, to ask about and to
  find the tags to avoid (dialogue_cover.py).
- ReplyReader: whether a typed message answers the question on screen, corrects what the system understood, or is
  a new wish. It sees the user's last words, what was understood from them, and the question.

DIALOGUE_READER=frozen (main.py) turns both off and gives the parser as evaluated.
"""

import re
import threading
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .chat_nlu import Complete, Entry, Mention, Parse, Parser, named_entry

CHECK_PROMPT = """ゲームの特徴を表す「言葉」と「タグ」の組を渡します。組ごとに、2つの意味の関係を1つ選んでください。
- "same"：同じ意味、または言いかえ（「死にゲー」と Difficult、「まったり」と Relaxing、「ドット絵」と Pixel Graphics）
- "close"：タグの方が少し広いか狭いが、その言葉で探す人に合う（「農場づくり」と Agriculture）
- "opposite"：反対、または両立しない（「昼」と「夜」、「一人用」と Multiplayer）
- "different"：別のもの。関係があるだけ、字が似ているだけ（「犬」と Cute、「料理」と Crafting）
言葉を欲しいか避けたいかは関係ない。言葉そのものの意味だけを比べる。"""
# a reaction without its object: nothing to tell the user it could not be a condition
REACTIONS = {"苦手", "大丈夫", "無理", "嫌", "嫌い", "好き", "遊ばない", "いらない", "違う"}
# words that avoid something, for telling "I said I am bad at it" from "that is wrong" after a correction
AVOIDING = re.compile(r"苦手|嫌|いや|無理|遊ばな|やらな|いらな|避け")
RELATIONS = ["same", "close", "opposite", "different"]

REPLY_PROMPT = """ゲーム推薦の対話で、お客さんの返事の種類を判定します。お客さんの前の発言、それを店員がどう理解したか、店員の質問を見て、返事が何を言っているかを選んでください。
- "yes"：質問に、はい・欲しいと答えている
- "no"：質問に、いいえ・いらない・苦手と答えている
- "any"：質問に、どちらでもいい・わからない・任せる・気にしないと答えている
- "correction"：店員の理解が間違っていると言っている、または前に言ったことをもう一度言っている
- "new"：質問には答えず、別の希望や条件を言っている
店員の理解がお客さんの前の発言と食い違っているときは、返事がその訂正でないかをまず考える。
「苦手ですよ」「だから嫌いなの」のように、前の発言と同じことを言っているだけの返事は "correction" にする。
質問の内容と合わない返事（予算の質問に「苦手」「遊ばない」など）は、質問への答えではない。
rest：返事の中に、質問への答えや「違う」のほかに希望や条件があれば、その部分をそのまま抜き出す。なければ空。"""

Kind = Literal["yes", "no", "any", "correction", "new"]
REPLY_SCHEMA = {"type": "object", "required": ["kind", "rest"], "properties": {
    "kind": {"type": "string", "enum": ["yes", "no", "any", "correction", "new"]}, "rest": {"type": "string"}}}


class Instead(BaseModel):
    word: str  # what the user avoids, which the graph has no tag for
    key: str  # the tag that means the opposite


class CheckedParse(Parse):
    instead: list[Instead] = Field(default_factory=list)
    avoided: list[str] = Field(default_factory=list)  # the words of `unmatched` the user wants to avoid
    english: dict[str, str] = Field(default_factory=dict)  # `unmatched` words in English, where the LLM gave it


class CheckedParser(Parser):
    def __init__(self, base: Parser, complete: Complete) -> None:
        super().__init__(base.indexes, complete, base.embed)
        self._found = threading.local()  # one parser serves every request thread

    def relations(self, pairs: list[tuple[str, str, str]]) -> list[str]:
        """How each (word, its English rendering, tag name) relate; "same" when the LLM gives no answer."""
        keys = [f"p{i}" for i in range(len(pairs))]
        schema = {"type": "object", "required": keys,
                  "properties": {key: {"type": "string", "enum": RELATIONS} for key in keys}}
        text = "\n".join(f"{key}: 言葉「{word}」（{english}） / タグ {tag}"
                         for key, (word, english, tag) in zip(keys, pairs))
        raw = self.complete([{"role": "system", "content": CHECK_PROMPT}, {"role": "user", "content": text}], schema)
        raw = raw if isinstance(raw, dict) else {}
        return [raw.get(key) if raw.get(key) in RELATIONS else "same" for key in keys]

    def link(self, text: str, mentions: list[Mention], candidates: list[list[Entry]]) -> dict[int, list[Entry]]:
        self._found.mentions = mentions
        chosen = super().link(text, mentions, candidates)
        doubtful = [i for i, m in enumerate(mentions) if m.kind == "tag" and chosen.get(i)
                    and named_entry(candidates[i], m.english, "tag") is None]
        if doubtful:
            pairs = [(mentions[i].text, mentions[i].english, chosen[i][0].name) for i in doubtful]
            for i, relation in zip(doubtful, self.relations(pairs)):
                if relation in ("same", "close"):
                    continue
                if relation == "opposite" and mentions[i].polarity == "exclude":
                    self._found.instead.append(Instead(word=mentions[i].text, key=chosen[i][0].id))
                chosen[i] = []
        return chosen

    def parse(self, text: str) -> CheckedParse:
        self._found.instead, self._found.mentions = [], []
        parsed = super().parse(text)
        parsed.unmatched = [word for word in parsed.unmatched if word.strip() not in REACTIONS]
        own = [m for m in self._found.mentions if m.text in parsed.unmatched]
        return CheckedParse(**parsed.model_dump(), instead=self._found.instead,
                            avoided=[m.text for m in own if m.polarity == "exclude"],
                            english={m.text: m.english for m in own if m.english})


class Reading(BaseModel):
    kind: Kind = "new"
    rest: str = ""


def _squeeze(text: str) -> str:
    return re.sub(r"\s+", "", text)


class ReplyReader:
    def __init__(self, complete: Complete) -> None:
        self.complete = complete

    def read(self, text: str, said: str, understood: str, question: str | None) -> Reading:
        """What `text` does. An answer without a question on screen, or a failed call, counts as a new wish."""
        lines = [f"お客さんの前の発言: {said or 'なし'}", f"店員の理解: {understood}",
                 f"店員の質問: {question or 'なし'}", f"お客さんの返事: {text}"]
        try:
            reading = Reading.model_validate(self.complete(
                [{"role": "system", "content": REPLY_PROMPT}, {"role": "user", "content": "\n".join(lines)}],
                REPLY_SCHEMA))
        except (OSError, ValidationError):
            return Reading()
        if question is None and reading.kind in ("yes", "no", "any"):
            return Reading()
        if _squeeze(reading.rest) not in _squeeze(text):  # the LLM's own words, not the user's
            reading.rest = ""
        return reading

"""A condition to offer in place of words the graph has no tag for.

The parser links a wish only to a tag of the same meaning (first_message.py), and the graph has no tag for some words
("3D" has none, "2D" does). Those words came back as `unmatched`, and nothing more happened to them. Here one LLM
call looks at them again, with a wider question: which of the nearest tags says the same in other words, or the
opposite. From that and from whether the user wants or avoids the thing, the program derives the condition (USE): no
3D means only the games with the tag 2D, 3D wanted means the games without it.

The condition is only ever offered: dialogue.py asks about it as the turn's question, and nothing changes unless the
user agrees (conversation_state.Offer). The LLM picks among numbered candidates and never writes a tag. It also says which of
the words ask for nothing new (a complaint, "something like that one", an answer already read), so that the screen
does not report them as unread.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from app.api.dialogue_recommend.read_message import first_message as nlu
from app.api.dialogue_recommend.conversation_state import ChatState, Offer
from app.api.schemas import Lang

Complete = Callable[[list[dict], dict], dict]  # (messages, JSON schema) -> parsed JSON, as in first_message.py

NEAREST = 8  # tags per word by their English names, and as many by their Japanese ones
MAX_WORDS = 3  # unread words looked at per message

# (what the user feels about the thing, how the tag relates to it) -> what the condition does with the tag
USE = {("want", "same"): "include", ("want", "opposite"): "exclude",
       ("avoid", "same"): "exclude", ("avoid", "opposite"): "include"}

OFFER_PROMPT = """あなたはゲーム検索の相談係です。検索に使える条件はタグだけです。ユーザの発言のうち、タグに結びつかなかった言葉を渡します。
言葉ごとに、代わりに使えるタグを候補から探してください。見つけたタグは、使ってよいかをこのあとユーザに確認します。

言葉ごとの出力:
thing: その言葉が指しているものを短く。ユーザの好き嫌いは書かない。
tag: その言葉の代わりに使えるタグの番号。なければ -1。
relation: thing と、そのタグの関係。ユーザの好き嫌いは考えない。
  "same" = 同じもの、または言いかえ / "opposite" = 反対のもの、両立しないもの / "loose" = 少し関係があるだけ、または -1
meaning: ユーザがその言葉で言いたいことを、発言全体から短く1文で。
wish: ユーザは thing を
  "want" = 欲しい、好き / "avoid" = 避けたい、苦手、嫌い、もう飽きた、それより別のものがいい
  "base" = 会話に出たゲームに似たものがいい、と言っているだけ（「似たの」「ああいう感じ」）
  "none" = 新しく頼んではいない。条件の取り消しや文句（「頼んでない」「言ったっけ」「外して」）、もう条件になっているものの言いかえ、質問への返事の一部、雑談

規則:
- まず同じ意味のタグを探す。なければ、反対の意味のタグを探す（「夜」に同じ意味のタグがなくても、「昼」があればそれ）。
- 話題や雰囲気が近いだけのタグは "loose"。

例: 「夜のゲームは苦手」の「夜」、候補 0: Vampire 1: Daytime 2: Night Vision
→ {"thing": "夜が舞台のゲーム", "tag": 1, "relation": "opposite", "meaning": "夜が舞台のゲームは避けたい", "wish": "avoid"}
例: 「りんごが出てくるやつ」の「りんご」、候補 0: Farming 1: Cute 2: Colorful
→ {"thing": "りんご", "tag": -1, "relation": "loose", "meaning": "りんごが登場するゲームが欲しい", "wish": "want"}
例: 「夜なんて頼んだっけ」の「夜」、候補 0: Vampire 1: Night Vision
→ {"thing": "夜が舞台のゲーム", "tag": -1, "relation": "loose", "meaning": "夜の条件は頼んでいないという文句", "wish": "none"}
例: 「Tetrisが好きで、あんなのがいい」の「あんなの」（基準のゲーム: Tetris）、候補 0: Cute 1: Classic
→ {"thing": "基準のゲームの Tetris", "tag": -1, "relation": "loose", "meaning": "Tetris に似たものがいい", "wish": "base"}"""


@dataclass
class Suggestion:
    """What came of the unread words.

    - offers: the conditions to offer, in the words' order
    - idle: the words that ask for nothing new: not to be called unread
    - info: for the log (the raw output, or why it failed)
    """

    offers: list[Offer] = field(default_factory=list)
    idle: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


class Suggester:
    """Finds what to offer for the unread words. `parser` is the first message's (its tag index), `names` the
    engine's, `complete` the LLM call. `japanese` is an index of the tags' Japanese names (japanese_index)."""

    def __init__(self, parser: nlu.Parser, names, complete: Complete, japanese: nlu.NameIndex | None = None) -> None:
        self.parser = parser
        self.names = names
        self.complete = complete
        self.japanese = japanese

    def candidates(self, words: list[str]) -> list[list[nlu.Entry]]:
        """The tags nearest to each word by either name, without repeats."""
        index = self.parser.indexes["tag"]
        by_id = {entry.id: entry for entry in index.entries}
        vectors = nlu._unit(np.asarray(self.parser.embed(words)))
        found = []
        for word, vector in zip(words, vectors):
            near = [entry.id for entry in index.nearest(vector, NEAREST, exact=nlu.normalize(word))]
            if self.japanese is not None:
                near += [entry.id for entry in self.japanese.nearest(vector, NEAREST) if entry.id in by_id]
            found.append([by_id[key] for key in dict.fromkeys(near)])
        return found

    def __call__(self, state: ChatState, user: dict, unread: list[str], lang: Lang) -> Suggestion:
        """The offers for the words of the message that no tag was found for. `state` is the one after the message
        and `user` the response's turn.user (what was read from it). Empty when the LLM or the embedding fails: the
        words are then only reported as unread."""
        words = list(dict.fromkeys(word for word in unread if word.strip()))[:MAX_WORDS]
        if not words:
            return Suggestion()
        try:
            found = self.candidates(words)
            budget = _budget(state)
            raw = self.complete(self.messages(state, user, words, found, budget), schema(found, bool(budget)))
        except (OSError, ValueError) as error:
            return Suggestion(info={"failed": repr(error)})
        return read(raw, words, found, bool(budget), bool(state.anchors))

    def messages(self, state: ChatState, user: dict, words: list[str], found: list[list[nlu.Entry]],
                 budget: str = "") -> list[dict]:
        def label(key: str) -> str:
            return self.names.attribute(key, "ja")["label"]

        lines = [f"発言: 「{user.get('text') or ''}」"]
        for keys, title in ((state.include, "いま欲しい条件"), (state.exclude, "いま避けている条件"),
                            ([item["key"] for item in user.get("removed") or []], "この発言で外した条件")):
            if keys:
                lines.append(f"{title}: " + "、".join(label(key) for key in keys))
        if state.anchors:
            lines.append("基準のゲーム: " + "、".join(self.names.game(appid)["name"] for appid in state.anchors))
        if user.get("answer"):
            said = {"yes": "欲しい", "no": "いらない"}.get(user["answer"]["answer"], "どちらでもいい")
            lines.append(f"この発言で答えた質問: 「{label(user['answer']['question']['key'])}」→ {said}")
        for i, (word, entries) in enumerate(zip(words, found)):
            lines += ["", f"言葉 w{i}: 「{word}」の候補"]
            for j, entry in enumerate(entries):
                name = label(entry.id)
                lines.append(f"  {j}: {entry.name}" + (f"（{name}）" if name != entry.name else ""))
            if budget:
                lines.append(f"  {len(entries)}: Price（値段。いまの条件: {budget}）")
        return [{"role": "system", "content": OFFER_PROMPT}, {"role": "user", "content": "\n".join(lines)}]


def _budget(state: ChatState) -> str:
    """The budget in words, "" without one."""
    return "、".join(f"${amount:g} {side}" for amount, side in ((state.min_price, "より上"), (state.max_price, "以下"))
                    if amount is not None)


def read(raw, words: list[str], found: list[list[nlu.Entry]], budget: bool = False,
         based: bool = True) -> Suggestion:
    """The LLM's output, word by word; a word without a valid pick gets no offer. "Something like that game" asks for
    nothing new only when there is a base game (`based`): "ポケモンみたいな" names one that the graph does not have. The number after the last tag is the
    budget, when there is one: "安いの、1000円以下" asks for nothing more with "安い"."""
    result = Suggestion(info={"raw": raw})
    for i, (word, entries) in enumerate(zip(words, found)):
        answer = raw.get(f"w{i}") if isinstance(raw, dict) else None
        if not isinstance(answer, dict):
            continue
        if answer.get("wish") == "none" or answer.get("wish") == "base" and based:
            result.idle.append(word)
            continue
        side = USE.get((answer.get("wish"), answer.get("relation")))
        tag = answer.get("tag")
        if budget and tag == len(entries) and answer.get("relation") != "loose":
            result.idle.append(word)
            continue
        if side is None or not isinstance(tag, int) or isinstance(tag, bool) or not 0 <= tag < len(entries):
            continue
        key = entries[tag].id
        if all(offer.key != key for offer in result.offers):
            result.offers.append(Offer(key=key, side=side, words=word))
    return result


def schema(found: list[list[nlu.Entry]], budget: bool = False) -> dict:
    """The output format: every word's answer, its tag one of the word's candidates, the budget's number or -1."""
    props = {}
    for i, entries in enumerate(found):
        fields = {"thing": {"type": "string"},  # what the tag is compared with, before the user's feelings about it
                  "tag": {"type": "integer", "enum": list(range(-1, len(entries) + budget))},
                  "relation": {"type": "string", "enum": ["same", "opposite", "loose"]},
                  "meaning": {"type": "string"},
                  "wish": {"type": "string", "enum": ["want", "avoid", "base", "none"]}}
        props[f"w{i}"] = {"type": "object", "properties": fields, "required": list(fields)}
    return {"type": "object", "properties": props, "required": list(props)}


def japanese_index(names, embed: nlu.Embed) -> nlu.NameIndex:
    """The tags' Japanese names (through screen_view.Names), embedded once and cached
    like the graph's names."""
    entries = [nlu.Entry(key, name) for key, name in sorted(names.tags_ja.items())]
    return nlu.build_index("tag_ja", entries, embed, nlu.model_digest(nlu.EMBED_MODEL))

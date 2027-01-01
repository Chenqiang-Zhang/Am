"""The check that each linked tag means the same as the user's word, around the parser (first_message.py).

The link step picks among near names, so it can take the opposite one ("3D" -> 2D). A link that is not letter for
letter goes through one more LLM call; only "same" and "close" links stay, and the other words are returned as
unmatched. When the graph only has a word's opposite, `instead` names that tag, to find the tags that stand for the
word (cover_tags.py) and, when the user avoids it, to ask about. A first message goes through `parse`; the new
mentions of a later one, which next_message.py reads, through `link_mentions`.

For a wanted word only a dimension ("3D": 2D) counts: a game is one or the other, so the tags that never go with the
opposite do mean the word. For other wanted words the tags found that way were off ("泣ける": Shooter, "頭を使う":
Tactical); those words are weighed when the first games are picked (choose_top_games.py).
"""

import re
import threading

from pydantic import BaseModel, Field

from app.api.dialogue_recommend.read_message.first_message import (
    Complete,
    Entry,
    Mention,
    Parse,
    Parser,
    content_words,
    named_entry,
    number_words,
    tag_fits,
)

CHECK_PROMPT = """ゲームの特徴を表す「言葉」と「タグ」の組を渡します。組ごとに、2つの意味の関係を1つ選んでください。
- "same"：同じ意味、または言いかえ（「死にゲー」と Difficult、「まったり」と Relaxing、「ドット絵」と Pixel Graphics）
- "close"：タグの方が少し広いか狭いが、その言葉で探す人に合う（「農場づくり」と Agriculture）
- "opposite"：反対、または両立しない（「昼」と「夜」、「一人用」と Multiplayer）
- "different"：別のもの。関係があるだけ、字が似ているだけ（「犬」と Cute、「料理」と Crafting）
言葉を欲しいか避けたいかは関係ない。言葉そのものの意味だけを比べる。"""
# a reaction without its object: nothing to tell the user it could not be a condition
REACTIONS = {"苦手", "大丈夫", "無理", "嫌", "嫌い", "好き", "遊ばない", "いらない", "違う"}
RELATIONS = ["same", "close", "opposite", "different"]


# tags that a word can be linked to only by its "ゲーム": "オンラインゲームは嫌" excluded "Gaming" (games about games)
NAMES_NOTHING = {"tag:gaming"}


class Instead(BaseModel):
    word: str  # what the graph has no tag for
    key: str  # the tag that means the opposite
    avoided: bool = True  # else the user wants it


class Unread(BaseModel):
    word: str  # a word of `unmatched`
    english: str = ""  # the LLM's rendering
    avoided: bool = False


class CheckedParse(Parse):
    instead: list[Instead] = Field(default_factory=list)
    unread: list[Unread] = Field(default_factory=list)


def other_dimension(mention: Mention, candidates: list[Entry]) -> Entry | None:
    """For a word that only names a dimension without a tag of its own ("3D", "3Dゲーム"), the tag of the other ("2D";
    not "2.5D" or "2D Fighter")."""
    def plain(name: str) -> str | None:
        number = number_words(name)
        return next(iter(number)) if len(number) == 1 and not content_words(name) \
            and re.fullmatch(r"\dd", next(iter(number))) else None

    said = plain(mention.english or mention.text)
    if mention.kind != "tag" or said is None or any(tag_fits(mention, entry) for entry in candidates):
        return None
    return next((entry for entry in candidates if plain(entry.name) not in (None, said)), None)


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

    def candidates(self, mentions: list[Mention]) -> tuple[list[list[Entry]], list[dict[str, float]]]:
        found, similarity = super().candidates(mentions)
        return [[entry for entry in entries if entry.id not in NAMES_NOTHING] for entries in found], similarity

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
        for i, mention in enumerate(mentions):  # whatever the LLM picked for "3D"
            other = other_dimension(mention, candidates[i])
            if other is not None and all(item.word != mention.text for item in self._found.instead):
                self._found.instead.append(Instead(word=mention.text, key=other.id, avoided=mention.polarity == "exclude"))
        return chosen

    def link_mentions(self, text: str, mentions: list[Mention]) -> dict:
        """The parser's links, with `instead` and, for each unmatched word, what the user makes of it (`unread`)."""
        self._found.instead, self._found.mentions = [], mentions
        linked = super().link_mentions(text, mentions)
        unmatched = [word for word in linked["unmatched"] if word.strip() not in REACTIONS]
        own = {m.text: m for m in [*mentions, *self._found.mentions]}
        self._found.unread = [Unread(word=word, english=own[word].english or "", avoided=own[word].polarity == "exclude")
                              for word in unmatched if word in own]
        return {**linked, "unmatched": unmatched, "instead": self._found.instead, "unread": self._found.unread}

    def parse(self, text: str) -> CheckedParse:
        parsed = super().parse(text)
        return CheckedParse(**parsed.model_dump(), instead=self._found.instead, unread=self._found.unread)

"""Avoiding something the graph has no tag for, by the tags that go with it ("3D": First-Person, FPS, VR ...).

The LLM alone chose such tags badly (from the whole list it took the opposite, or spurious ones), so the graph
proposes and the LLM only sorts: when the avoided word has an opposite tag (dialogue_reading.Instead, "3D": 2D),
the candidates are the tags whose games almost never carry that opposite. Without an opposite, or when the tags
found would take away much of the catalog, nothing is covered and the word stays unmatched.
"""

import threading
from collections.abc import Callable

from .chat_nlu import Complete
from .chat_questioner import QuestionCatalog
from .chat_state import ChatState, Cover

RICH_TAGS = 8  # a game with a couple of tags lacks the opposite one for no reason, so it is no evidence
MIN_GAMES = 30  # games a candidate tag needs
MIN_EXPECTED = 5.0  # games that would carry both tags by chance; with fewer, none says little
MAX_LIFT = 0.15  # at most this share of the games expected by chance carry both
MAX_CANDIDATES = 30
MAX_COVERED = 8  # ChatState keeps 12 avoided keys, and the user's own must not be pushed out
MAX_SHARE = 0.2  # of the catalog; more is a guess about most games, not about the word

PROMPT = """ゲームのタグを、反対の意味を持つ2つの特徴 A と B で分けます。タグごとに、タグの名前の意味から言えることを選んでください。
- "A"：そのタグのゲームは、ほとんどが A
- "B"：そのタグのゲームは、ほとんどが B
- "both"：A のゲームも B のゲームもある、または関係がない。迷ったらこれ
視点・操作・見た目・遊び方のタグは、ふつうどちらになるかで決める。
題材・時代・話の雰囲気のタグは、A と B が題材や雰囲気の話でなければ both。
例（A「乗り物で進む」、B「歩いて進む」）: Racing は A、Walking Simulator は B、Horror と Medieval は both"""


class Coverer:
    def __init__(self, catalog: QuestionCatalog, tag_name: Callable[[str], str], complete: Complete,
                 skip: frozenset[str] = frozenset()) -> None:
        """`skip` are tags that say nothing about the game itself (store features such as Steam Cloud)."""
        self.total = len(catalog.games)
        self.tag_name = tag_name
        self.complete = complete
        self.games: dict[str, set[str]] = {}
        self.rich: dict[str, set[str]] = {}
        rich_games = 0
        for appid, game in catalog.games.items():
            rich = len(game.tag_keys) >= RICH_TAGS
            rich_games += rich
            for key in game.tag_keys:
                if key not in skip:
                    self.games.setdefault(key, set()).add(appid)
                    if rich:
                        self.rich.setdefault(key, set()).add(appid)
        self.rich_games = rich_games
        self._found: dict[tuple[str, str], list[str]] = {}
        self._lock = threading.Lock()

    def rivals(self, opposite: str) -> list[str]:
        """The tags whose games almost never carry `opposite`, the most common first."""
        with_opposite = self.rich.get(opposite, set())
        found = []
        for key, games in self.rich.items():
            expected = len(games) * len(with_opposite) / max(self.rich_games, 1)
            if key != opposite and len(games) >= MIN_GAMES and expected >= MIN_EXPECTED \
                    and len(games & with_opposite) <= MAX_LIFT * expected:
                found.append(key)
        return sorted(found, key=lambda key: (-len(self.games[key]), key))[:MAX_CANDIDATES]

    def cover(self, word: str, opposite: str) -> list[str]:
        """The tags to avoid for `word`, or none. The same word gets the same tags while the server runs."""
        with self._lock:
            if (word, opposite) in self._found:
                return self._found[word, opposite]
        candidates = self.rivals(opposite)
        if not candidates:
            return []
        names = {f"t{i}": key for i, key in enumerate(candidates)}
        schema = {"type": "object", "required": list(names),
                  "properties": {name: {"type": "string", "enum": ["A", "B", "both"]} for name in names}}
        text = f"A: 「{word}」\nB: 「{self.tag_name(opposite)}」\n" + "\n".join(
            f"{name}: {self.tag_name(key)}" for name, key in names.items())
        try:
            raw = self.complete([{"role": "system", "content": PROMPT}, {"role": "user", "content": text}], schema)
        except OSError:
            return []
        raw = raw if isinstance(raw, dict) else {}
        keys = [key for name, key in names.items() if raw.get(name) == "A"][:MAX_COVERED]
        if len(set().union(*(self.games[key] for key in keys))) > MAX_SHARE * self.total:
            keys = []
        with self._lock:
            self._found[word, opposite] = keys
        return keys


# ---- a cover in the conversation (chat_state.Cover) ----

class CoveredNames:
    """The names, with each cover's id under the user's own word."""

    def __init__(self, names, covers: list[Cover]) -> None:
        self._names = names
        self._words = {cover.id: cover.word for cover in covers}

    def __getattr__(self, name: str):
        return getattr(self._names, name)

    def attribute(self, key: str, lang: str = "en") -> dict:
        if key in self._words:
            return {"key": key, "kind": "tag", "label": self._words[key]}
        return self._names.attribute(key, lang)


def as_said(state: ChatState) -> ChatState:
    """The state as the user would put it: each cover's id in `exclude` instead of its tags."""
    held = {key for cover in state.covers for key in cover.keys}
    return state.model_copy(update={"exclude": [key for key in state.exclude if key not in held]
                                    + [cover.id for cover in state.covers if cover.keys]})


def as_searched(said: ChatState) -> ChatState:
    """The other way round, after a message was read: the tags of each cover still avoided, less those that the user
    has now named. A cover that the message took back, or turned round, holds no tags any more."""
    ids = {cover.id for cover in said.covers}
    named = set(said.include) | set(said.exclude)
    covers = [cover.model_copy(update={"keys": [key for key in cover.keys if key not in named]
                                       if cover.id in said.exclude else []}) for cover in said.covers]
    own = [key for key in said.exclude if key not in ids]
    return said.model_copy(update={
        "covers": covers, "exclude": own + [key for cover in covers for key in cover.keys if key not in own],
        **{name: [key for key in getattr(said, name) if key not in ids] for name in ("include", "tentative", "asked")}})

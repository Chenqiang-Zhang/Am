"""Dialogue state and the interfaces between the parts of the conversational recommender.

The state's conditions are graph node IDs only, never names or free text, so every turn's search is a pure
function of them. Names are linked to IDs before they reach the state (chat_nlu.py), and the state comes back from
the browser on every turn (ChatRequest.state), so it is validated as untrusted input: malformed keys are dropped,
lists are capped, and `restricted_to` drops IDs the graph does not know. The one piece of free text is in `recent`,
the last MAX_KEPT turns (what the user typed, cut to MAX_TURN_TEXT, or answered with a button, what was read from
it and what was asked next), kept with `pending`, the question on screen, only to read the next message in their
context (chat_context.py); no search reads them.

Attributes share one key space, "<kind>:<value>":

- tag:<group>    a tag group, the part of Tag.tag_id after the kind ("genre:action" and "usertag:action" are
                 both "tag:action"), so a Genre and a UserTag of the same name count once
- studio:<id>    Studio.studio_id
- price:<amount> a price band "at most <amount>" in the graph's currency (settings.CURRENCY: USD on UCSD,
                 JPY on live); including it sets max_price, excluding it sets min_price ("more than <amount>")
"""

import json
import re
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

MAX_ATTRIBUTES = 12
MAX_ANCHORS = 3
MAX_SEEN_GAMES = 300
MAX_ASKED = 30
MAX_RECENT = 3  # the turns the next typed message is read with (chat_context.py)
MAX_KEPT = 8  # the turns kept: where a budget came from is looked for in all of them
MAX_TURN_TEXT = 300  # dialogue.MAX_TEXT, the longest message a turn takes
MAX_WISHES = 5  # the typed wishes kept for the choice of the first games (dialogue_select.py)
MAX_COVERS = 4
MAX_OFFER_WORDS = 60  # the user's words an offer stands in for

Relation = Literal["similar", "same_developer", "co_played"]
AttributeKind = Literal["tag", "studio", "price"]
Answer = Literal["yes", "no", "no_preference"]

ATTRIBUTE_KEY = re.compile(r"^(tag|studio):[a-z0-9_]+$|^price:\d+(\.\d+)?$")
APPID = re.compile(r"^\d+$")


def tag_key(tag_id: str) -> str:
    """The attribute key of a Tag.tag_id: "usertag:rogue_like" -> "tag:rogue_like"."""
    return "tag:" + tag_id.split(":", 1)[-1]


def attribute_kind(key: str) -> AttributeKind:
    return key.split(":", 1)[0]  # type: ignore[return-value]


def attribute_value(key: str) -> str:
    return key.split(":", 1)[1]


def _clean(values: list[Any], pattern: re.Pattern[str], cap: int) -> list[str]:
    """Keep well-formed strings, drop duplicates (first one wins) and keep the latest `cap` of them."""
    seen: dict[str, None] = {}
    for value in values:
        if isinstance(value, str) and pattern.match(value) and value not in seen:
            seen[value] = None
    return list(seen)[-cap:]


def _key_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and ATTRIBUTE_KEY.match(value) else None


class RecentRead(BaseModel):
    """What one turn put into the state: the keys, anchors and prices its text was read as, with the effect of its
    answer to the question (yes: the key in include, or max_price for a price band; no: exclude, or min_price).
    `dropped` has the limits that it took out of the state, or that a button without a turn of its own did after it."""

    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    anchors: list[str] = Field(default_factory=list)
    relation: Relation | None = None
    max_price: float | None = Field(default=None, ge=0)
    min_price: float | None = Field(default=None, ge=0)
    dropped: list[str] = Field(default_factory=list)

    @field_validator("dropped", mode="before")
    @classmethod
    def _clean_dropped(cls, values: Any) -> list[str]:
        return [kind for kind in ("max_price", "min_price") if isinstance(values, list) and kind in values]

    @field_validator("include", "exclude", mode="before")
    @classmethod
    def _clean_attributes(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], ATTRIBUTE_KEY, MAX_ATTRIBUTES)

    @field_validator("anchors", mode="before")
    @classmethod
    def _clean_anchors(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], APPID, MAX_ANCHORS)


class Offer(BaseModel):
    """A tag the system asked to use in place of words the graph has no tag for (chat_offer.py): "3Dは苦手" with no 3D
    tag, and "only 2D games instead?". `words` are the user's, `side` what a yes does with `key`: include keeps only
    the games with it, exclude leaves them out. A no only declines the offer: the key goes to neither side."""

    key: str = Field(pattern=r"^tag:[a-z0-9_]+$")
    side: Literal["include", "exclude"]
    words: str = Field(min_length=1)

    @field_validator("words", mode="before")
    @classmethod
    def _clean_words(cls, value: Any) -> Any:
        return value.strip()[:MAX_OFFER_WORDS] if isinstance(value, str) else value

    def answer(self, answer: Answer) -> Answer:
        """The answer to the offer as an answer about its key (as to "do you want `key`?")."""
        if answer != "yes":
            return "no_preference"
        return "yes" if self.side == "include" else "no"


def _offer_or_none(value: Any) -> "Offer | None":
    try:
        return None if value is None else Offer.model_validate(value)
    except ValidationError:
        return None


class RecentAnswer(BaseModel):
    """An answer to a question: an attribute key (a price band "price:<amount>" for the budget question)."""

    key: str
    answer: Answer


class RecentTurn(BaseModel):
    """One turn of the conversation as the next message is read with it (chat_context.py).

    - user: what the user typed (stripped, cut to MAX_TURN_TEXT); None for a turn of buttons only
    - button: the question the turn answered, with a button or with its text read as the answer
    - read: what the turn put into the state (RecentRead)
    - asked: the question the system asked after the turn, None when it asked none
    - offer: when that question offered `asked` in place of words the graph has no tag for
    """

    user: str | None = None
    button: RecentAnswer | None = None
    read: RecentRead = Field(default_factory=RecentRead)
    asked: str | None = None
    offer: Offer | None = None

    @field_validator("user", mode="before")
    @classmethod
    def _clean_user(cls, value: Any) -> str | None:
        return (value.strip()[:MAX_TURN_TEXT] or None) if isinstance(value, str) else None

    @field_validator("button", mode="before")
    @classmethod
    def _clean_button(cls, value: Any) -> Any:
        key = value.get("key") if isinstance(value, dict) else getattr(value, "key", None)
        return value if _key_or_none(key) else None

    @field_validator("read", mode="before")
    @classmethod
    def _clean_read(cls, value: Any) -> Any:
        return value if isinstance(value, (dict, RecentRead)) else {}

    @field_validator("asked", mode="before")
    @classmethod
    def _clean_asked(cls, value: Any) -> str | None:
        return _key_or_none(value)

    @field_validator("offer", mode="before")
    @classmethod
    def _clean_offer(cls, value: Any) -> Offer | None:
        return _offer_or_none(value)

    @model_validator(mode="after")
    def _offer_is_asked(self) -> "RecentTurn":
        if self.offer is not None and self.offer.key != self.asked:
            self.offer = None
        return self


class Cover(BaseModel):
    """Tags that stand for a word the graph has no tag for ("3D": FPS, First-Person ...; dialogue_cover.py).
    - avoided: they are in the state's `exclude` like any other, and a message is read with `id` in their place, under
      the user's own word: the user spoke of "3D" and never of FPS.
    - wanted: `id` itself is in `include`, and a game with any one of the tags meets it (ChatState.tags_of).
    Without `keys` the user has taken it back."""

    id: str = Field(pattern=r"^tag:covered_\d+$")
    word: str = Field(min_length=1, max_length=MAX_TURN_TEXT)
    keys: list[str] = Field(default_factory=list)

    @field_validator("keys", mode="before")
    @classmethod
    def _clean_keys(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], ATTRIBUTE_KEY, MAX_ATTRIBUTES)


class Wish(BaseModel):
    """What the user typed in one turn, and its words that no tag covers."""

    text: str = Field(max_length=MAX_TURN_TEXT)
    wanted: list[str] = Field(default_factory=list, max_length=10)
    avoided: list[str] = Field(default_factory=list, max_length=10)
    english: list[str] = Field(default_factory=list, max_length=10)  # the wanted ones, to look for in the reviews


class ChatState(BaseModel):
    """What the user has said so far, as graph IDs.

    include / exclude are hard conditions. A key never sits in both: exclude wins, so a game the user said
    no to cannot come back. Price keys never stay in include or exclude: an included band becomes max_price (at
    most) and an excluded one min_price (more than). A game of unknown price passes neither.
    `shown` are games already presented and `rejected` games the user turned down; neither is offered again.
    `asked` are attribute keys the system has asked about or the user said they do not care about.
    `tentative` are the keys of include that came from free text the parser read, not from an answer the user
    gave with a button, and `tentative_relation` says the same of the anchors' relation. A retriever may treat
    them as preferences instead of conditions (GraphRetriever with soft_weight); the others treat them as hard.
    `pending` is the question on screen after the last response (an attribute key, None when none), and `recent` the
    last MAX_KEPT turns with text or an answer, oldest first: the next typed message is read in their context
    (chat_context.py). A state without them (an older client's) has its next message read as a first one.
    `offer` is set when `pending` is offered in place of words the graph has no tag for: a no then only declines it.
    `covers` has the tags that stand for a word of the user's (Cover), and `wishes` the typed wishes, for the choice of
    the first games (dialogue_select.py); no search reads those.
    """

    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    anchors: list[str] = Field(default_factory=list)
    relation: Relation | None = None
    max_price: float | None = Field(default=None, ge=0)
    min_price: float | None = Field(default=None, ge=0)
    shown: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    asked: list[str] = Field(default_factory=list)
    turn: int = Field(default=0, ge=0)
    tentative: list[str] = Field(default_factory=list)
    tentative_relation: bool = False
    pending: str | None = None
    offer: Offer | None = None
    recent: list[RecentTurn] = Field(default_factory=list)
    covers: list[Cover] = Field(default_factory=list, max_length=MAX_COVERS)
    wishes: list[Wish] = Field(default_factory=list, max_length=MAX_WISHES)

    @field_validator("include", "exclude", "tentative", mode="before")
    @classmethod
    def _clean_attributes(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], ATTRIBUTE_KEY, MAX_ATTRIBUTES)

    @field_validator("asked", mode="before")
    @classmethod
    def _clean_asked(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], ATTRIBUTE_KEY, MAX_ASKED)

    @field_validator("anchors", mode="before")
    @classmethod
    def _clean_anchors(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], APPID, MAX_ANCHORS)

    @field_validator("pending", mode="before")
    @classmethod
    def _clean_pending(cls, value: Any) -> str | None:
        return _key_or_none(value)

    @field_validator("offer", mode="before")
    @classmethod
    def _clean_offer(cls, value: Any) -> Offer | None:
        return _offer_or_none(value)

    @field_validator("recent", mode="before")
    @classmethod
    def _clean_recent(cls, values: Any) -> list[RecentTurn]:
        """Each turn validated on its own: a malformed one is dropped, not the request."""
        turns = []
        for value in values if isinstance(values, list) else []:
            try:
                turns.append(RecentTurn.model_validate(value))
            except ValidationError:
                continue
        return turns[-MAX_KEPT:]

    @field_validator("shown", "rejected", mode="before")
    @classmethod
    def _clean_games(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], APPID, MAX_SEEN_GAMES)

    @model_validator(mode="after")
    def _consistent(self) -> "ChatState":
        prices = [float(attribute_value(key)) for key in self.include if attribute_kind(key) == "price"]
        if prices:
            self.max_price = min(prices + ([self.max_price] if self.max_price is not None else []))
        floors = [float(attribute_value(key)) for key in self.exclude if attribute_kind(key) == "price"]
        if floors:
            self.min_price = max(floors + ([self.min_price] if self.min_price is not None else []))
        self.exclude = [key for key in self.exclude if attribute_kind(key) != "price"]
        self.include = [key for key in self.include if attribute_kind(key) != "price" and key not in self.exclude]
        self.tentative = [key for key in self.tentative if key in self.include]
        if not self.anchors:
            self.relation = None
            self.tentative_relation = False
        elif self.relation is None:
            self.relation = "similar"
        if self.offer is not None and self.offer.key != self.pending:
            self.offer = None
        return self

    def restricted_to(self, known_attributes: set[str], known_appids: set[str]) -> "ChatState":
        """Drop IDs the graph does not have. Price keys are not graph nodes and always pass."""

        covers = [cover.model_copy(update={"keys": [key for key in cover.keys if key in known_attributes]})
                  for cover in self.covers]
        known_attributes = known_attributes | {cover.id for cover in covers if cover.keys}

        def known(key: str) -> bool:
            return attribute_kind(key) == "price" or key in known_attributes

        recent = [turn.model_copy(update={
            "button": turn.button if turn.button is not None and known(turn.button.key) else None,
            "read": turn.read.model_copy(update={"include": [key for key in turn.read.include if known(key)],
                                                 "exclude": [key for key in turn.read.exclude if known(key)],
                                                 "anchors": [a for a in turn.read.anchors if a in known_appids]}),
            "asked": turn.asked if turn.asked is not None and known(turn.asked) else None,
            "offer": turn.offer if turn.offer is not None and known(turn.offer.key) else None,
        }) for turn in self.recent]
        return ChatState(
            include=[key for key in self.include if known(key)],
            exclude=[key for key in self.exclude if known(key)],
            anchors=[appid for appid in self.anchors if appid in known_appids],
            relation=self.relation,
            max_price=self.max_price,
            min_price=self.min_price,
            shown=[appid for appid in self.shown if appid in known_appids],
            rejected=[appid for appid in self.rejected if appid in known_appids],
            asked=[key for key in self.asked if known(key)],
            turn=self.turn,
            tentative=[key for key in self.tentative if known(key)],
            tentative_relation=self.tentative_relation,
            pending=self.pending if self.pending is not None and known(self.pending) else None,
            offer=self.offer,
            recent=recent,
            covers=covers,
            wishes=self.wishes,
        )

    @property
    def firm(self) -> list[str]:
        """The keys of include that are not tentative."""
        return [key for key in self.include if key not in self.tentative]

    def tags_of(self, key: str) -> list[str]:
        """The graph's keys that meet a key of include, any one of them: a wanted cover's tags, or the key itself."""
        return next((cover.keys for cover in self.covers if cover.id == key), [key])

    def unavailable_appids(self) -> list[str]:
        """Games a search must not return: anchors, games already shown and games the user rejected."""
        return list(dict.fromkeys(self.anchors + self.shown + self.rejected))


class TurnUpdate(BaseModel):
    """What one user turn adds, already linked to IDs (by chat_nlu.py, or written directly by a simulator).

    - include / exclude: attribute keys the user wants / does not want
    - no_preference: keys the user does not care about; they leave include and exclude and are not asked again
    - anchors / relation: reference games and how candidates should relate to them
    - max_price / min_price: a new budget in USD, the most and the least to pay, or None if the turn says nothing
      about it
    - reject_shown: the user turned down everything shown so far ("さっきの以外で")
    - tentative: the update was read from free text, so its include and relation may be wrong (ChatState)
    """

    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    no_preference: list[str] = Field(default_factory=list)
    anchors: list[str] = Field(default_factory=list)
    relation: Relation | None = None
    max_price: float | None = Field(default=None, ge=0)
    min_price: float | None = Field(default=None, ge=0)
    reject_shown: bool = False
    tentative: bool = False

    @field_validator("include", "exclude", "no_preference", mode="before")
    @classmethod
    def _clean_attributes(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], ATTRIBUTE_KEY, MAX_ATTRIBUTES)

    @field_validator("anchors", mode="before")
    @classmethod
    def _clean_anchors(cls, values: Any) -> list[str]:
        return _clean(values if isinstance(values, list) else [], APPID, MAX_ANCHORS)


def apply_update(state: ChatState, update: TurnUpdate) -> ChatState:
    """The state after a user turn. A later statement about a key overrides an earlier one.

    A key a firm update includes stops being tentative; a tentative update never makes a firm key tentative.
    """
    include = [key for key in state.include if key not in update.exclude and key not in update.no_preference]
    exclude = [key for key in state.exclude if key not in update.include and key not in update.no_preference]
    include += [key for key in update.include if key not in update.exclude]
    exclude += update.exclude
    anchors = state.anchors + update.anchors if update.anchors else state.anchors
    relation = update.relation or (state.relation if not update.anchors else None)
    max_price = update.max_price if update.max_price is not None else state.max_price
    min_price = update.min_price if update.min_price is not None else state.min_price
    rejected = state.rejected + state.shown if update.reject_shown else state.rejected
    if update.tentative:
        tentative = state.tentative + [key for key in update.include if key not in state.firm]
    else:
        tentative = [key for key in state.tentative if key not in update.include]
    tentative_relation = update.tentative if update.anchors else state.tentative_relation
    return ChatState(
        include=include,
        exclude=exclude,
        anchors=anchors,
        relation=relation,
        max_price=max_price,
        min_price=min_price,
        shown=state.shown,
        rejected=rejected,
        asked=state.asked + update.no_preference,
        turn=state.turn + 1,
        tentative=tentative,
        tentative_relation=tentative_relation,
        pending=state.pending,
        offer=state.offer,
        recent=state.recent,
        covers=state.covers,
        wishes=state.wishes,
    )


def record_question(state: ChatState, key: str) -> ChatState:
    return state.model_copy(update={"asked": _clean(state.asked + [key], ATTRIBUTE_KEY, MAX_ASKED)})


def record_shown(state: ChatState, appids: list[str]) -> ChatState:
    return state.model_copy(update={"shown": _clean(state.shown + appids, APPID, MAX_SEEN_GAMES)})


EvidencePath = Literal["tag", "anchor_tag", "studio", "co_play"]


class ChatEvidence(BaseModel):
    """One graph path behind a dialogue candidate. Field names follow Evidence of the static recommender
    (PR #13: path, seed, bridge, count, share) so the two can be shown with the same card.

    - tag: candidate -HAS_TAG-> tag `bridge_id`, a tag the user asked for
    - anchor_tag: anchor `anchor_appid` -HAS_TAG-> tag `bridge_id` <-HAS_TAG- candidate
    - studio: anchor `anchor_appid` -DEVELOPED_BY-> studio `bridge_id` <-DEVELOPED_BY- candidate
    - co_play: anchor <-PLAYED- `count` players -PLAYED-> candidate
    """

    path: EvidencePath
    bridge_id: str | None = None
    anchor_appid: str | None = None
    count: int | None = None
    share: float = 0.0


class Candidate(BaseModel):
    appid: str
    score: float
    evidence: list[ChatEvidence] = Field(default_factory=list)


def rank_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Score descending, then appid ascending as a string, so equal scores always come out in one order."""
    return sorted(candidates, key=lambda candidate: (-candidate.score, candidate.appid))


class Retriever(Protocol):
    """Graph templates (G), vectors (V), the LLM alone (L) or popularity (P), behind one call.

    Returns at most `k` candidates that satisfy the state's hard conditions, ranked by `rank_candidates`, and
    never a game from `state.unavailable_appids()`. The pipeline passes a large `k` to get the candidate pool
    the questioner looks at, and shows the first ones.
    """

    def retrieve(self, state: ChatState, k: int) -> list[Candidate]: ...


class Questioner(Protocol):
    """Picks the attribute key to ask about next, or None to stop asking and recommend.

    `candidates` is the whole pool from the retriever, not just the games shown. A questioner never returns a
    key in `state.include`, `state.exclude` or `state.asked`.
    """

    def choose(self, state: ChatState, candidates: list[Candidate]) -> str | None: ...


class TurnLog(BaseModel):
    """One line of the per-turn JSONL log the dialogue evaluation reads."""

    dialogue_id: str
    turn: int
    state_before: ChatState
    update: TurnUpdate
    state_after: ChatState
    pool_size: int
    shown: list[Candidate]
    question: str | None
    entropy: dict[str, float] = Field(default_factory=dict)


def append_turn_log(path: Path, log: TurnLog) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(log.model_dump(), ensure_ascii=False) + "\n")

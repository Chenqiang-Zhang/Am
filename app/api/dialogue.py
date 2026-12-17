"""The dialogue recommender's turn (POST /dialogue/turn).

The browser keeps the state (ChatState, graph IDs only) and sends it back with each turn, so the server holds no
session; the state is validated as untrusted input. One turn:

1. The user's input becomes state updates. Free text goes through the parser (chat_nlu.py) and its include keys
   and relation are tentative. Buttons are firm: an answer to the question, confirming or removing a tentative
   condition, a card's "something like this" / "same developer" (a new anchor) or "not this" (rejected).
2. The retriever returns the list (LIST_SIZE games), which is recorded as shown, then the pool for the next
   question (POOL_SIZE), as in the evaluation (eval/crs/simulator.py).
3. The response carries the new state and what the screen shows (dialogue_view.py). With an explainer, the LLM
   writes the system's reply (what was read, how many games fit, the next question in plain words) from the turn's
   facts, and the top games' reasons from their graph evidence only (chat_evidence.py, two calls side by side).

The retriever is G-tier by default (DIALOGUE_RETRIEVER=tier): tentative conditions rank instead of filter, and
only the games meeting the most of them come back (B_TIER_PLAN.md; on the test split it beat both G and
V-entropy on dialogues with a parsed opening, and equalled G when the parse was right). DIALOGUE_RETRIEVER=hard
gives G, which filters by every condition.
"""

import json
import os
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .chat_evidence import Explainer, turn_facts
from .chat_questioner import POOL_SIZE, EntropyQuestioner, QuestionCatalog, entropy_table
from .chat_state import (
    ATTRIBUTE_KEY,
    APPID,
    MAX_ANCHORS,
    MAX_SEEN_GAMES,
    Candidate,
    ChatState,
    Relation,
    Retriever,
    TurnUpdate,
    _clean,
    apply_update,
    record_question,
    record_shown,
)
from .dialogue_view import Names, candidate_view, question_why, state_view
from .models import Lang

LIST_SIZE = 10
RELAX_COUNT_CAP = 100  # "100 or more" is enough to choose what to drop
MAX_TEXT = 300
TIER_WEIGHT = 100.0  # eval/crs/run_e1.py TIER_WEIGHT; with soft_tier it only picks the tier, never the order
RETRIEVER_MODE = os.environ.get("DIALOGUE_RETRIEVER", "tier")
LOG_ROOT = Path(os.environ.get("DIALOGUE_LOG_ROOT", "data/logs/dialogue"))

Answer = Literal["yes", "no", "no_preference"]

ACTION_WORDS = {
    "ja": {"similar": "「{name}」に似たゲームを求めた", "same_developer": "「{name}」と同じ開発元のゲームを求めた",
           "reject": "「{name}」は違うと言った", "confirm": "「{label}」を条件として確定した",
           "remove": "「{label}」を条件から外した", "confirm_relation": "基準のゲームとの関係を確定した",
           "clear_budget": "予算を外した", "clear_anchor": "基準のゲームを外した"},
    "en": {"similar": 'asked for games like "{name}"', "same_developer": 'asked for games by the developer of "{name}"',
           "reject": 'said "{name}" is not it', "confirm": 'confirmed "{label}"', "remove": 'dropped "{label}"',
           "confirm_relation": "confirmed the relation to the base game", "clear_budget": "dropped the budget",
           "clear_anchor": "dropped the base game"},
}


class AnswerInput(BaseModel):
    key: str
    answer: Answer


class CardAction(BaseModel):
    appid: str
    action: Literal["similar", "same_developer", "reject"]


class DialogueRequest(BaseModel):
    dialogue_id: str | None = None  # the browser's id for the conversation; the server makes one if missing
    state: ChatState | None = None
    text: str | None = Field(default=None, max_length=MAX_TEXT)
    answer: AnswerInput | None = None
    confirm: list[str] = Field(default_factory=list)  # tentative keys the user confirmed
    confirm_relation: bool = False  # the user confirmed the anchors' relation read from free text
    remove: list[str] = Field(default_factory=list)  # keys the user took off (not avoided: just not wanted)
    card: CardAction | None = None
    clear_budget: bool = False  # drop max_price and min_price (a relaxation the screen offered)
    clear_anchor: bool = False  # drop the anchors and their relation
    lang: Lang = "ja"


Parse = Callable[[str], TurnUpdate]


class DialogueEngine:
    """One turn of the dialogue, with the graph parts passed in (tests give fakes)."""

    def __init__(self, retriever: Retriever, catalog: QuestionCatalog, names: Names,
                 game_info: Callable[[list[str]], dict[str, dict]], parse: Parse | None,
                 mode: str = RETRIEVER_MODE, log_root: Path | None = LOG_ROOT,
                 explainer: Explainer | None = None) -> None:
        self.retriever = retriever
        self.catalog = catalog
        self.questioner = EntropyQuestioner(catalog)
        self.names = names
        self.game_info = game_info
        self.parse = parse
        self.mode = mode
        self.log_root = log_root
        self.explainer = explainer

    def updates(self, request: DialogueRequest, state: ChatState) -> tuple[list[TurnUpdate], dict]:
        """The request's state updates, free text first so that a button in the same request wins, and what the
        parser understood (for the screen)."""
        updates: list[TurnUpdate] = []
        understood: dict = {"text": None, "unmatched": []}
        text = (request.text or "").strip()
        if text:
            if self.parse is None:
                raise ParserUnavailable()
            parsed = self.parse(text)
            understood = {"text": text, "unmatched": list(getattr(parsed, "unmatched", []) or []),
                          "update": TurnUpdate(**parsed.model_dump(include=set(TurnUpdate.model_fields)))}
            updates.append(understood["update"].model_copy(update={"tentative": True}))
        if request.answer is not None and ATTRIBUTE_KEY.match(request.answer.key):
            key, answer = request.answer.key, request.answer.answer
            updates.append(TurnUpdate(include=[key]) if answer == "yes"
                           else TurnUpdate(exclude=[key]) if answer == "no"
                           else TurnUpdate(no_preference=[key]))
        confirm = [key for key in _clean(request.confirm, ATTRIBUTE_KEY, 30) if key in state.tentative]
        if confirm:
            updates.append(TurnUpdate(include=confirm))
        remove = _clean(request.remove, ATTRIBUTE_KEY, 30)
        if remove:
            updates.append(TurnUpdate(no_preference=remove))
        return updates, understood

    def apply(self, state: ChatState, request: DialogueRequest, updates: list[TurnUpdate]) -> ChatState:
        turn = state.turn + 1
        for update in updates:
            state = apply_update(state, update)
        if request.confirm_relation:
            state = state.model_copy(update={"tentative_relation": False})
        if request.clear_budget:
            state = state.model_copy(update={"max_price": None, "min_price": None})
        if request.clear_anchor:
            state = ChatState(**{**state.model_dump(), "anchors": [], "relation": None})
        card = request.card
        if card is not None and APPID.match(card.appid):
            if card.action == "reject":
                rejected = _clean(state.rejected + [card.appid], APPID, MAX_SEEN_GAMES)
                state = state.model_copy(update={"rejected": rejected})
            else:  # a card's button names the game as the one anchor, firmly
                relation: Relation = card.action
                state = ChatState(**{**state.model_dump(), "anchors": [card.appid][:MAX_ANCHORS],
                                     "relation": relation, "tentative_relation": False})
        return ChatState(**{**state.model_dump(), "turn": turn})

    def relaxations(self, state: ChatState) -> list[dict]:
        """When nothing fits: each condition the user could drop, and how many games there would then be.

        Only wanted things are offered: an include key, the budget, the anchor. Exclusions and games the user
        turned down are never relaxed (a game the user said no to must not come back). Options that still give
        nothing are left out; the rest come with the most games first, then in the state's order.
        """
        options: list[tuple[dict, ChatState]] = []
        for key in state.include:
            options.append(({"kind": "include", "key": key},
                            ChatState(**{**state.model_dump(), "include": [k for k in state.include if k != key]})))
        if state.max_price is not None or state.min_price is not None:
            options.append(({"kind": "budget", "key": None},
                             state.model_copy(update={"max_price": None, "min_price": None})))
        if state.anchors:
            options.append(({"kind": "anchor", "key": None},
                             ChatState(**{**state.model_dump(), "anchors": [], "relation": None})))
        found = []
        for i, (option, relaxed) in enumerate(options):
            count = len(self.retriever.retrieve(relaxed, RELAX_COUNT_CAP))
            if count:
                found.append((-count, i, {**option, "count": count, "capped": count >= RELAX_COUNT_CAP}))
        return [option for _, _, option in sorted(found)]

    def turn(self, request: DialogueRequest) -> dict:
        start = time.perf_counter()
        dialogue_id = request.dialogue_id or uuid.uuid4().hex
        before = request.state or ChatState()
        updates, understood = self.updates(request, before)
        state = self.apply(before, request, updates)
        shown = self.retriever.retrieve(state, LIST_SIZE)
        after = record_shown(state, [candidate.appid for candidate in shown])
        pool: list[Candidate] = self.retriever.retrieve(after, POOL_SIZE) if shown else []
        question = self.questioner.choose(after, pool) if pool else None
        entropy = entropy_table(after, pool, self.catalog) if question else {}
        if question is not None:
            after = record_question(after, question)
        relax = self.relaxations(state) if not shown else []
        seconds = time.perf_counter() - start

        lang = request.lang
        info = self.game_info([candidate.appid for candidate in shown])
        views = [candidate_view(c, state, self.catalog, self.names, info, lang) for c in shown]
        parsed_update: TurnUpdate | None = understood.get("update")
        response = {
            "dialogue_id": dialogue_id,
            "retriever": self.mode,
            "state": after.model_dump(),
            "turn": {
                "turn": state.turn,
                "user": {
                    "text": understood["text"],
                    "include": [self.names.attribute(k, lang) for k in (parsed_update.include if parsed_update else [])],
                    "exclude": [self.names.attribute(k, lang) for k in (parsed_update.exclude if parsed_update else [])],
                    "anchors": [self.names.game(a) for a in (parsed_update.anchors if parsed_update else [])],
                    "relation": parsed_update.relation if parsed_update else None,
                    "max_price": parsed_update.max_price if parsed_update else None,
                    "unmatched": understood["unmatched"],
                    "answer": ({"question": self.names.attribute(request.answer.key, lang),
                                "answer": request.answer.answer} if request.answer else None),
                },
                "state": state_view(state, self.names, lang),
                "candidates": views,
                "question": self.names.attribute(question, lang) if question else None,
                "answer": None,
                "why": question_why(question, pool, entropy, self.catalog, self.names, lang) if question else None,
                "hit_rank": None,
                "relax": [{**option, "attribute": self.names.attribute(option["key"], lang) if option["key"] else None}
                          for option in relax],
                "reply": None,
            },
        }
        explain_start = time.perf_counter()
        explanations: dict = {}
        if self.explainer is not None:
            appids = [c.appid for c in shown] + [c.appid for c in pool]
            fully_met = sum(all(self.catalog.has(appid, key) for key in state.tentative) for appid in appids)
            capped = len(pool) >= POOL_SIZE
            lines = turn_facts(response["turn"], self.action_lines(request, lang), lang,
                               POOL_SIZE if capped else len(appids), fully_met if state.tentative else None, capped)
            written = self.explainer.respond(views, lines, lang)
            explanations = written["explanations"]
            response["turn"]["reply"] = written["reply"]
        explain_seconds = time.perf_counter() - explain_start
        for view in views:
            view["explanation"] = explanations.get(view["appid"])
        self.log(dialogue_id, request, before, state, shown, len(pool), question, seconds, relax,
                 explanations, explain_seconds, response["turn"]["reply"])
        return response

    def action_lines(self, request: DialogueRequest, lang: Lang) -> list[str]:
        """The user's button actions of this request in words, for the reply (the response does not carry them)."""
        words = ACTION_WORDS[lang]
        lines = []
        if request.card is not None and APPID.match(request.card.appid):
            lines.append(words[request.card.action].format(name=self.names.game(request.card.appid)["name"]))
        for key in _clean(request.confirm, ATTRIBUTE_KEY, 30):
            lines.append(words["confirm"].format(label=self.names.attribute(key, lang)["label"]))
        for key in _clean(request.remove, ATTRIBUTE_KEY, 30):
            lines.append(words["remove"].format(label=self.names.attribute(key, lang)["label"]))
        lines += [words[flag] for flag in ("confirm_relation", "clear_budget", "clear_anchor") if getattr(request, flag)]
        return lines

    def log(self, dialogue_id: str, request: DialogueRequest, before: ChatState, state: ChatState,
            shown: list[Candidate], pool_size: int, question: str | None, seconds: float,
            relax: list[dict] | None = None, explanations: dict | None = None,
            explain_seconds: float = 0.0, reply: dict | None = None) -> None:
        """One JSON line per turn, to see later how often G-tier falls back to a lower tier on real input, and
        what the LLM wrote as reasons from which facts (for E4)."""
        if self.log_root is None:
            return
        now = datetime.now(timezone.utc)
        record = {
            "at": now.isoformat(),
            "dialogue_id": dialogue_id,
            "retriever": self.mode,
            "request": request.model_dump(exclude={"state"}),
            "state_before": before.model_dump(),
            "state": state.model_dump(),
            "shown": [c.appid for c in shown],
            "unmet_tentative": {c.appid: [k for k in state.tentative if not self.catalog.has(c.appid, k)]
                                for c in shown},
            "pool_size": pool_size,
            "relax": relax or [],
            "question": question,
            "seconds": round(seconds, 3),
            "explanations": explanations or {},
            "reply": reply,
            "explain_seconds": round(explain_seconds, 3),
        }
        path = self.log_root / f"{now:%Y-%m-%d}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass  # a log that cannot be written must not break the dialogue


class ParserUnavailable(Exception):
    """Free text came in, but the parser (Ollama) could not be loaded."""

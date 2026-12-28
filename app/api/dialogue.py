"""The dialogue recommender's turn (POST /dialogue/turn).

The browser keeps the state (ChatState, graph IDs only) and sends it back with each turn, so the server holds no
session; the state is validated as untrusted input. One turn:

1. The user's input becomes state updates. Buttons are firm: an answer to the question, confirming or removing a
   tentative condition, a card's "something like this" / "same developer" (a new anchor) or "not this" (rejected).
   Free text is first read against the turn before it (dialogue_reading.ReplyReader): it can answer the question,
   as a button would, or correct what was understood, which takes the last turn's conditions back unless the text
   itself overrides them. What is left goes through the parser, and its include keys and relation are tentative.
2. The retriever returns the list (LIST_SIZE games), which is recorded as shown, then the pool for the next
   question (POOL_SIZE), as in the evaluation (eval/crs/simulator.py).
3. When the user avoids something the graph has no tag for but has the opposite of ("3D": 2D), the tags that go
   with it are avoided (dialogue_cover.py: First-Person, FPS ...), and the question is whether to look for the
   opposite; otherwise the questioner chooses.
4. The response carries the new state and what the screen shows (dialogue_view.py). With an explainer, the LLM
   writes the acknowledgement and the question's wording; counts and what could not be read are the program's
   sentences (dialogue_words.py).
   At the same time the LLM picks the TOP games to show first from the retriever's first POOL
   (dialogue_select.py, DIALOGUE_SELECT=formula turns it off). The question and the counts come from the
   retriever's own list, so they are what the evaluations measured whatever the LLM picks.
5. The LLM writes the top games' reasons from their graph evidence only. That is the longest step, so `stream`
   gives the turn first, naming the games whose reason is still to come (`explaining`), and the reasons after it.

A "no" to a price band means the budget is not a condition, not "more than that": the evaluations' simulated user
answers from a target's price and so may mean the latter, a person hardly ever does.

The retriever is G-tier by default (DIALOGUE_RETRIEVER=tier): tentative conditions rank instead of filter, and
only the games meeting the most of them come back (B_TIER_PLAN.md; on the test split it beat both G and
V-entropy on dialogues with a parsed opening, and equalled G when the parse was right). DIALOGUE_RETRIEVER=hard
gives G, which filters by every condition.
"""

import json
import os
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .chat_evidence import Explainer, facts
from .chat_questioner import (
    POOL_SIZE, PRICE_BANDS, EntropyQuestioner, QuestionCatalog, entropy_table, price_key)
from .chat_state import (
    ATTRIBUTE_KEY,
    APPID,
    MAX_ANCHORS,
    MAX_ATTRIBUTES,
    MAX_SEEN_GAMES,
    Candidate,
    ChatState,
    Relation,
    Retriever,
    TurnUpdate,
    _clean,
    apply_update,
    attribute_kind,
    record_question,
    record_shown,
)
from .dialogue_cover import Coverer
from .dialogue_reading import AVOIDING, Instead, Reading, ReplyReader
from .dialogue_select import MAX_WISHES, POOL, Selector, Wish
from .dialogue_view import Names, candidate_view, question_why, state_view
from .dialogue_words import acknowledgement_facts, compose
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


class LastTurn(BaseModel):
    """The turn before, as the browser has it, to read a typed reply against and to take its conditions back."""

    said: str = Field(default="", max_length=MAX_TEXT)
    question: str | None = None  # the attribute key on screen
    instead: str | None = Field(default=None, max_length=MAX_TEXT)  # the word that question offered it instead of
    covered: list[str] = Field(default_factory=list, max_length=MAX_ATTRIBUTES)  # the tags avoided for that word
    state: ChatState | None = None  # the state before that turn


class DialogueRequest(BaseModel):
    dialogue_id: str | None = None  # the browser's id for the conversation; the server makes one if missing
    state: ChatState | None = None
    text: str | None = Field(default=None, max_length=MAX_TEXT)
    last: LastTurn | None = None
    wishes: list[Wish] = Field(default_factory=list, max_length=MAX_WISHES)  # as the last response gave them
    answer: AnswerInput | None = None
    confirm: list[str] = Field(default_factory=list)  # tentative keys the user confirmed
    confirm_relation: bool = False  # the user confirmed the anchors' relation read from free text
    remove: list[str] = Field(default_factory=list)  # keys the user took off (not avoided: just not wanted)
    card: CardAction | None = None
    clear_budget: bool = False  # drop max_price and min_price (a relaxation the screen offered)
    clear_anchor: bool = False  # drop the anchors and their relation
    lang: Lang = "ja"


Parse = Callable[[str], TurnUpdate]
RELATION_WORDS = {"similar": "「{name}」に似たゲーム", "same_developer": "「{name}」と同じ開発元のゲーム",
                  "co_played": "「{name}」を遊んだ人がよく遊ぶゲーム"}  # for the selector's Japanese prompt
CONDITIONS = ("include", "exclude", "anchors", "relation", "max_price", "min_price", "tentative", "tentative_relation")


def answer_update(key: str, answer: Answer, last: LastTurn | None = None) -> TurnUpdate:
    if answer == "yes":
        return TurnUpdate(include=[key])
    if last is not None and last.instead and last.question == key:
        return TurnUpdate(no_preference=[key])  # who avoids 3D and declines 2D does not avoid 2D as well
    if attribute_kind(key) == "price":  # the budget is no condition: no other band is worth asking about either
        return TurnUpdate(no_preference=[key] + [price_key(band) for band in PRICE_BANDS])
    return TurnUpdate(exclude=[key]) if answer == "no" else TurnUpdate(no_preference=[key])


def overrides(update: TurnUpdate, state: ChatState) -> bool:
    """Whether the update itself turns a condition of the state around."""
    return bool(set(update.include) & set(state.exclude) or set(update.exclude) & set(state.include))


class DialogueEngine:
    """One turn of the dialogue, with the graph parts passed in (tests give fakes)."""

    def __init__(self, retriever: Retriever, catalog: QuestionCatalog, names: Names,
                 game_info: Callable[[list[str]], dict[str, dict]], parse: Parse | None,
                 mode: str = RETRIEVER_MODE, log_root: Path | None = LOG_ROOT,
                 explainer: Explainer | None = None, reader: ReplyReader | None = None,
                 coverer: Coverer | None = None, selector: Selector | None = None) -> None:
        self.retriever = retriever
        self.catalog = catalog
        self.questioner = EntropyQuestioner(catalog)
        self.names = names
        self.game_info = game_info
        self.parse = parse
        self.mode = mode
        self.log_root = log_root
        self.explainer = explainer
        self.reader = reader
        self.coverer = coverer
        self.selector = selector

    def conditions(self, state: ChatState, before: ChatState, lang: Lang) -> list[str]:
        """The conditions `state` has and `before` has not, in words."""
        ja = lang == "ja"
        label = lambda key: self.names.attribute(key, lang)["label"]
        words = [f"「{label(k)}」が欲しい" if ja else f'"{label(k)}" wanted'
                 for k in state.include if k not in before.include]
        words += [f"「{label(k)}」を避けたい" if ja else f'"{label(k)}" avoided'
                  for k in state.exclude if k not in before.exclude]
        words += [f"「{self.names.game(a)['name']}」が基準" if ja else f'starting from "{self.names.game(a)["name"]}"'
                  for a in state.anchors if a not in before.anchors]
        if state.max_price is not None and state.max_price != before.max_price:
            words.append(f"予算は ${state.max_price:g} まで" if ja else f"up to ${state.max_price:g}")
        return words

    def last_conditions(self, state: ChatState, last: LastTurn, lang: Lang) -> list[str]:
        """What the last turn added, in words; tags avoided for the user's word count as that word."""
        if not (last.instead and last.covered):
            return self.conditions(state, last.state or ChatState(), lang)
        own = state.model_copy(update={"exclude": [key for key in state.exclude if key not in last.covered]})
        return ([f"「{last.instead}」を避けたい" if lang == "ja" else f'"{last.instead}" avoided']
                + self.conditions(own, last.state or ChatState(), lang))

    def cover(self, items: list[Instead], update: TurnUpdate, state: ChatState) -> list[tuple[str, list[str]]]:
        """The tags to avoid for each avoided word without a tag, leaving out what the user wants."""
        if self.coverer is None:
            return []
        wanted = set(state.include) | set(update.include)
        avoided = set(state.exclude) | set(update.exclude)
        covered = []
        for item in items:
            keys = [key for key in self.coverer.cover(item.word, item.key) if key not in wanted]
            room = MAX_ATTRIBUTES - len(avoided)
            new = [key for key in keys if key not in avoided][:max(room, 0)]
            keys = [key for key in keys if key in avoided or key in new]
            avoided |= set(new)
            if keys:
                covered.append((item.word, keys))
        return covered

    def wishes(self, request: DialogueRequest, understood: dict) -> list[Wish]:
        """The user's typed wishes so far, this turn's last; a taken-back one is dropped. A wish counts even when
        the parser read nothing in it ("something cheap"), but not a bare "that is wrong"."""
        wishes = list(request.wishes)
        if understood["undone"] is not None and wishes and request.last and wishes[-1].text in request.last.said:
            wishes.pop()
        parsed = understood.get("parsed")
        if parsed is not None and not understood["repeated"] and (
                understood["reading"] != "correction" or understood["update"] != TurnUpdate()
                or understood["unmatched"] or understood["instead"]):
            avoided = set(getattr(parsed, "avoided", []))
            english = getattr(parsed, "english", {})
            wanted = [word for word in understood["unmatched"] if word not in avoided]
            wishes.append(Wish(text=understood["wish"][:MAX_TEXT], wanted=wanted[:10],
                               avoided=[word for word in understood["unmatched"] if word in avoided][:10],
                               english=[english[word] for word in wanted if word in english][:10]))
        return wishes[-MAX_WISHES:]

    def select(self, candidates: list[Candidate], state: ChatState, wishes: list[Wish], first: bool) -> list[str]:
        """The selector's picks. `first`: the conditions are only what this one wish said, so it speaks for them."""
        info = self.game_info([candidate.appid for candidate in candidates])
        views = [candidate_view(c, state, self.catalog, self.names, info, "ja") for c in candidates]
        conditions = [] if first else self.conditions(
            state.model_copy(update={"anchors": []}), ChatState(), "ja") + [
            RELATION_WORDS[state.relation or "similar"].format(name=self.names.game(a)["name"]) for a in state.anchors]
        return self.selector.select(views, wishes, conditions)

    def read(self, text: str, last: LastTurn, state: ChatState) -> Reading:
        """The typed text against the last turn, in Japanese as the parser's prompts are."""
        if self.reader is None:
            return Reading()
        question = None
        if last.question and ATTRIBUTE_KEY.match(last.question):
            label = self.names.attribute(last.question, "ja")["label"]
            kind = attribute_kind(last.question)
            question = (f"「{last.instead}」の代わりに、「{label}」のゲームを探しますか？" if last.instead
                        else f"予算は {label} 以下がよいですか？" if kind == "price"
                        else f"開発元「{label}」のゲームが欲しいですか？" if kind == "studio"
                        else f"「{label}」のゲームが欲しいですか？")
        understood = "、".join(self.last_conditions(state, last, "ja"))
        if last.instead and not last.covered:
            understood = "、".join(filter(None, [understood, f"「{last.instead}」は条件にできなかった"]))
        understood = understood or "条件は読み取れなかった"
        return self.reader.read(text, last.said, understood, question)

    def updates(self, request: DialogueRequest, state: ChatState) -> tuple[ChatState, list[TurnUpdate], dict]:
        """The state to update (the last turn's conditions taken back on a correction), the request's updates in
        the order to apply, and what was understood (for the screen). In a request with both, a button comes after
        the text, so it wins; an answer read from the text comes before the rest of the text."""
        updates: list[TurnUpdate] = []
        understood: dict = {"text": None, "unmatched": [], "instead": [], "answer": request.answer, "undone": None,
                            "reading": None, "covered": [], "repeated": False}
        text = (request.text or "").strip()
        if text:
            if self.parse is None:
                raise ParserUnavailable()
            understood["text"] = text
            wish = text
            if request.last is not None and request.answer is None:
                reading = self.read(text, request.last, state)
                understood["reading"] = reading.kind
                if reading.kind in ("yes", "no", "any"):
                    answer: Answer = "no_preference" if reading.kind == "any" else reading.kind
                    understood["answer"] = AnswerInput(key=request.last.question, answer=answer)
                    updates.append(answer_update(request.last.question, answer, request.last))
                    wish = reading.rest
            if wish:
                parsed = self.parse(wish)
                update = TurnUpdate(**parsed.model_dump(include=set(TurnUpdate.model_fields)))
                understood.update(parsed=parsed, wish=wish, update=update, unmatched=list(getattr(parsed, "unmatched", []) or []),
                                  instead=list(getattr(parsed, "instead", []) or []))
                last = request.last
                kept = [key for key in last.covered if key in state.exclude] if last is not None and last.instead else []
                again = [item for item in understood["instead"] if last is not None and item.word == last.instead]
                if understood["reading"] == "correction" and kept and (
                        again or update == TurnUpdate() and not understood["unmatched"] and AVOIDING.search(text)):
                    understood["repeated"] = True  # the word was read right and its tags are avoided: nothing to undo
                    understood["covered"] = [(last.instead, kept)]
                    understood["unmatched"] = [word for word in understood["unmatched"] if word != last.instead]
                elif understood["reading"] == "correction" and not overrides(update, state):
                    earlier = last.state or ChatState()
                    understood["undone"] = self.last_conditions(state, last, request.lang)
                    state = ChatState(**{**state.model_dump(),
                                         **{field: getattr(earlier, field) for field in CONDITIONS}})
                if not understood["repeated"]:
                    understood["covered"] = self.cover(understood["instead"], update, state)
                words = {word for word, _ in understood["covered"]}
                understood["unmatched"] = [word for word in understood["unmatched"] if word not in words]
                cover = [key for _, keys in understood["covered"] for key in keys]
                updates.append(update.model_copy(update={"tentative": True, "exclude": cover + update.exclude}))
        if request.answer is not None and ATTRIBUTE_KEY.match(request.answer.key):
            updates.append(answer_update(request.answer.key, request.answer.answer, request.last))
        confirm = [key for key in _clean(request.confirm, ATTRIBUTE_KEY, 30) if key in state.tentative]
        if confirm:
            updates.append(TurnUpdate(include=confirm))
        remove = _clean(request.remove, ATTRIBUTE_KEY, 30)
        if remove:
            updates.append(TurnUpdate(no_preference=remove))
        return state, updates, understood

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
        """The whole turn at once, with the reasons on their games."""
        events = self.stream(request)
        response = next(events)
        for event in events:
            for view in response["turn"]["candidates"]:
                view["explanation"] = event["explanations"].get(view["appid"])
        response["turn"]["explaining"] = []
        return response

    def stream(self, request: DialogueRequest) -> Iterator[dict]:
        """The turn, then {"explanations": {appid: reason}} when there are reasons to write. A browser that leaves
        in between closes the generator; the turn is logged all the same."""
        start = time.perf_counter()
        dialogue_id = request.dialogue_id or uuid.uuid4().hex
        before = request.state or ChatState()
        base, updates, understood = self.updates(request, before)
        state = self.apply(base, request, updates)
        found = self.retriever.retrieve(state, POOL if self.selector else LIST_SIZE)
        shown = found[:LIST_SIZE]
        wishes = self.wishes(request, understood)
        beside = ThreadPoolExecutor(max_workers=1)  # the selector starts as early as it can: it is the slowest part
        first = before == ChatState() and len(wishes) == 1
        picking = beside.submit(self.select, found, state, wishes, first) if self.selector and shown else None
        beside.shutdown(wait=False)
        after = record_shown(state, [candidate.appid for candidate in shown])
        pool: list[Candidate] = self.retriever.retrieve(after, POOL_SIZE) if shown else []
        taken = set(after.include) | set(after.exclude) | set(after.asked)
        instead = next((item for item in understood["instead"] if item.key not in taken), None) if shown else None
        last = request.last
        if (understood["undone"] == [] or understood["repeated"]) and last is not None and last.instead and last.question \
                and "update" in understood and understood["update"] == TurnUpdate() and last.question in after.asked:
            instead = Instead(word=last.instead, key=last.question)  # said again, not answered: offer it again
        question = instead.key if instead else self.questioner.choose(after, pool) if pool else None
        entropy = entropy_table(after, pool, self.catalog) if question and not instead else {}
        if question is not None:
            after = record_question(after, question)
        relax = self.relaxations(state) if not shown else []
        seconds = time.perf_counter() - start

        lang = request.lang
        parsed_update: TurnUpdate | None = understood.get("update")
        response = {
            "dialogue_id": dialogue_id,
            "retriever": self.mode,
            "state": None,  # filled in below, with the games: they wait for the selector
            "wishes": [wish.model_dump() for wish in wishes],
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
                    "answer": ({"question": self.names.attribute(understood["answer"].key, lang),
                                "answer": understood["answer"].answer} if understood["answer"] else None),
                    "undone": understood["undone"],
                    "repeated": understood["repeated"],
                },
                "state": state_view(state, self.names, lang),
                "candidates": [],
                "selected": [],  # the games the LLM put first
                "question": self.names.attribute(question, lang) if question else None,
                "instead": instead.word if instead else None,
                "covered": [{"word": word, "tags": [self.names.attribute(key, lang) for key in keys]}
                            for word, keys in understood["covered"]],
                "answer": None,
                "why": question_why(question, pool, entropy, self.catalog, self.names, lang)
                if question and not instead else None,
                "hit_rank": None,
                "relax": [{**option, "attribute": self.names.attribute(option["key"], lang) if option["key"] else None}
                          for option in relax],
                "reply": None,
            },
        }
        explain_start = time.perf_counter()
        actions = self.action_lines(request, lang)
        written = self.explainer.reply(acknowledgement_facts(response["turn"], actions, lang), lang) \
            if self.explainer is not None else None
        picks = picking.result() if picking else []
        by_appid = {candidate.appid: candidate for candidate in found}
        counted = [c.appid for c in shown] + [c.appid for c in pool]
        shown = ([by_appid[appid] for appid in picks] + [c for c in found if c.appid not in picks])[:LIST_SIZE]
        after = after.model_copy(update={"shown": record_shown(state, [c.appid for c in shown]).shown})
        info = self.game_info([candidate.appid for candidate in shown])
        views = [candidate_view(c, state, self.catalog, self.names, info, lang) for c in shown]
        response["state"] = after.model_dump()
        response["turn"].update(candidates=views, selected=picks, explaining=[])
        for view in views:
            view["explanation"] = None
        if self.explainer is not None:
            fully_met = sum(all(self.catalog.has(appid, key) for key in state.tentative) for appid in counted)
            capped = len(pool) >= POOL_SIZE
            response["turn"]["explaining"] = [v["appid"] for v in views[:self.explainer.top] if facts(v, lang)]
            response["turn"]["reply"] = compose(
                written, response["turn"], actions, lang, POOL_SIZE if capped else len(counted),
                fully_met if state.tentative else None, capped, understood["undone"],
                instead.word if instead else None, last.instead if last else None, understood["repeated"],
                considered=bool(picks))
        reply_seconds = time.perf_counter() - explain_start
        reply, explaining = response["turn"]["reply"], bool(response["turn"]["explaining"])
        explanations: dict = {}
        reasons_seconds = 0.0
        try:
            yield response
            if explaining:
                reasons_start = time.perf_counter()
                explanations = self.explainer.explain(views, lang)
                reasons_seconds = time.perf_counter() - reasons_start
        finally:
            self.log(dialogue_id, request, before, state, shown, len(pool), question, seconds, relax,
                     explanations, reply_seconds + reasons_seconds, reply, understood["reading"],
                     understood["covered"], reply_seconds, picks, [c.appid for c in found])
        if explaining:
            yield {"explanations": explanations}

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
            explain_seconds: float = 0.0, reply: dict | None = None, reading: str | None = None,
            covered: list | None = None, reply_seconds: float = 0.0,
            selected: list[str] | None = None, found: list[str] | None = None) -> None:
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
            "reading": reading,
            "covered": covered or [],
            "explain_seconds": round(explain_seconds, 3),  # the reply and the reasons
            "reply_seconds": round(reply_seconds, 3),  # with the selector, which runs beside the reply
            "selected": selected or [],
            "found": found or [],  # what the selector chose from, in the retriever's order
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

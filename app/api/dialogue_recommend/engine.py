"""The dialogue recommender's turn (POST /dialogue/stream, and POST /dialogue/turn for the whole turn at once).

The browser keeps the state (ChatState: graph IDs, the question on screen and the last turns) and sends it back with
each turn, so the server holds no session; the state is validated as untrusted input. One turn:

1. The user's input becomes state updates. A first message (no recent turns and no question on screen) goes through
   the parser (first_message.py), and its include keys and relation are tentative. A later typed message is read with the
   conversation in view (next_message.py): it may add conditions, answer the question on screen, or take back or
   turn round a condition it names; when it cannot be read, nothing changes and the question is asked again.
   Buttons are firm and come after the text: an answer to the question, confirming or removing a tentative
   condition, a card's "something like this" / "same developer" (a new anchor) or "not this" (rejected).
2. The retriever returns the list (LIST_SIZE games), which is recorded as shown, then the pool for the next
   question (POOL_SIZE). When the text has words that no tag was
   found for, the question is instead whether to use another tag in their place, if there is one (offer_tag.py):
   a yes adds the condition, a no changes nothing. When the graph has such a word's opposite ("3D": 2D), the tags that
   go with the word stand for it at once (cover_tags.py: First-Person, FPS ...): a user who avoids it gets no game
   with them, and is asked whether to keep to the opposite; for one who wants it, any one of them will do.
3. The LLM picks the TOP games to show first from the retriever's first POOL (choose_top_games.py; without a selector
   the order is the retriever's). The question and the counts come from the retriever's own list, so they are
   the same whatever the LLM picks.
4. The response carries the new state and what the screen shows (screen_view.py). With an explainer, the LLM
   writes the system's reply (what was read, how many games fit, the next question in plain words) from the turn's
   facts, then the top games' reasons from their graph evidence only (explain_games.py).

A turn takes several seconds, most of them in the LLM, so `DialogueEngine.stream` gives it in parts, each as soon as
it is there: the conditions once the message is read, then the reply and the games, then the next question, then the
reasons. The next message needs nothing from the reasons, so the user can answer while they are being written.

By default (DIALOGUE_RETRIEVER=tier) tentative conditions rank instead of filter, and only the games meeting the
most of them come back. DIALOGUE_RETRIEVER=hard filters by every condition.
"""

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterator
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from app.api.dialogue_recommend.explain_games import Explainer, turn_facts
from app.api.dialogue_recommend.choose_question import POOL_SIZE, EntropyQuestioner, QuestionCatalog, entropy_table, load_catalog
from app.api.dialogue_recommend.conversation_state import (
    ATTRIBUTE_KEY,
    APPID,
    MAX_ANCHORS,
    MAX_ATTRIBUTES,
    MAX_COVERS,
    MAX_KEPT,
    MAX_SEEN_GAMES,
    MAX_WISHES,
    Candidate,
    ChatState,
    Cover,
    Offer,
    RecentAnswer,
    RecentRead,
    RecentTurn,
    Relation,
    Retriever,
    TurnUpdate,
    Wish,
    _clean,
    apply_update,
    attribute_kind,
    attribute_value,
    record_question,
    record_shown,
    tag_key,
)
from app.api.dialogue_recommend.read_message.cover_tags import CoveredNames, Coverer, as_said, as_searched
from app.api.dialogue_recommend.choose_top_games import POOL, TOP, Selector
from app.api.dialogue_recommend.search_games import GraphRetriever
from app.api.dialogue_recommend.screen_view import Names, candidate_view, game_info, question_why, state_view
from app.api.schemas import AnswerInput, DialogueRequest, Lang
from utils.graph_reader import get_graph_reader
from utils.llm import DEFAULT_LLM_MODEL, complete_json, embed, stream_json

if TYPE_CHECKING:  # next_message.py loads first_message.py (numpy, the prompts): imported on first use
    from app.api.dialogue_recommend.read_message.next_message import ContextReading
    from app.api.dialogue_recommend.read_message.offer_tag import Suggestion
    from app.api.dialogue_recommend.read_message.check_tag_meaning import Instead, Unread

LIST_SIZE = 10
RELAX_COUNT_CAP = 100  # "100 or more" is enough to choose what to drop
RETRIEVER_MODE = os.environ.get("DIALOGUE_RETRIEVER", "tier")
LOG_ROOT = Path(os.environ.get("DIALOGUE_LOG_ROOT", "data/files/logs/dialogue"))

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

RELATION_WORDS = {"similar": "「{name}」に似たゲーム", "same_developer": "「{name}」と同じ開発元のゲーム",
                  "co_played": "「{name}」を遊んだ人がよく遊ぶゲーム"}  # for the selector's Japanese prompt


def _update(parsed: TurnUpdate) -> TurnUpdate:
    """The parser's result (a Parse, which adds `unmatched`) as a plain TurnUpdate."""
    return TurnUpdate(**parsed.model_dump(include=set(TurnUpdate.model_fields)))


def _with_answer(read: RecentRead, answer: AnswerInput | None) -> RecentRead:
    """`read` with the effect of a button's answer, which comes after the text: yes puts its key in include (a price
    band: max_price), no in exclude (min_price), and the key leaves the other side; no preference takes it out."""
    if answer is None:
        return read
    if attribute_kind(answer.key) == "price":
        if answer.answer == "no_preference":
            return read
        price = "max_price" if answer.answer == "yes" else "min_price"
        return RecentRead(**{**read.model_dump(), price: float(attribute_value(answer.key))})
    include = [key for key in read.include if key != answer.key] + ([answer.key] if answer.answer == "yes" else [])
    exclude = [key for key in read.exclude if key != answer.key] + ([answer.key] if answer.answer == "no" else [])
    return RecentRead(**{**read.model_dump(), "include": include, "exclude": exclude})


Parse = Callable[[str], TurnUpdate]
# a later message read in context (next_message.ContextReader.read): (state, question on screen, text, lang)
Context = Callable[[ChatState, "str | None", str, Lang], "ContextReading"]
# what to do about the words no tag was found for (offer_tag.Suggester): (state after the text, turn.user, words, lang)
Suggest = Callable[[ChatState, dict, list[str], Lang], "Suggestion"]


class DialogueEngine:
    """One turn of the dialogue, with the graph parts passed in (tests give fakes)."""

    def __init__(self, retriever: Retriever, catalog: QuestionCatalog, names: Names,
                 game_info: Callable[[list[str]], dict[str, dict]], parse: Parse | None,
                 mode: str = RETRIEVER_MODE, log_root: Path | None = LOG_ROOT,
                 explainer: Explainer | None = None, context: Context | None = None,
                 suggest: Suggest | None = None, coverer: Coverer | None = None,
                 selector: Selector | None = None) -> None:
        self.retriever = retriever
        self.catalog = catalog
        self.questioner = EntropyQuestioner(catalog)
        self.names = names
        self.game_info = game_info
        self.parse = parse
        self.mode = mode
        self.log_root = log_root
        self.explainer = explainer
        self.context = context
        self.suggest = suggest
        self.coverer = coverer
        self.selector = selector

    def button_updates(self, request: DialogueRequest, state: ChatState) -> list[TurnUpdate]:
        """The request's button updates, which come after its text so that a button wins: the answer to the
        question, then the tentative keys the user confirmed and the keys the user took off."""
        updates: list[TurnUpdate] = []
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
        return updates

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

    def cover(self, items: "list[Instead]", update: TurnUpdate, state: ChatState) -> "tuple[ChatState, list[Cover], list[Instead]]":
        """The state with the tags that go with each word also avoided, or any of them wanted (tentatively), those
        covers (new ones, one said again, and one now on the other side), and the items they serve. What the user
        wants or avoids by name is left out."""
        found, served = [], []
        for item in items if self.coverer is not None else []:
            same = self.coverer.cover(item.word, item.key)
            held = next((c for c in state.covers if c.word == item.word or set(c.keys) & set(same)), None)
            if held is None and len(state.covers) >= MAX_COVERS:
                continue
            if held is not None and held.keys and (held.id in state.include) != item.avoided:  # said again
                found += [held] if held not in found else []
                served.append(item)
                continue
            turned = set(held.keys) if held is not None and not item.avoided else set()  # avoided until now
            exclude = [key for key in state.exclude if key not in turned]
            wanted, avoided = set(state.include) | set(update.include), set(exclude) | set(update.exclude)
            if item.avoided:
                keys = [key for key in same if key not in wanted | avoided][:max(MAX_ATTRIBUTES - len(avoided), 0)]
            else:
                keys = [key for key in same if key not in avoided]
            if not keys:
                continue
            cover = Cover(id=held.id if held is not None else f"tag:covered_{len(state.covers)}", word=item.word, keys=keys)
            include, tentative = ([key for key in getattr(state, name) if key != cover.id] for name in ("include", "tentative"))
            state = state.model_copy(update={
                "covers": [cover if c.id == cover.id else c for c in state.covers] + ([cover] if held is None else []),
                "include": include if item.avoided else [*include, cover.id],
                "tentative": tentative if item.avoided else [*tentative, cover.id],
                "exclude": exclude + keys if item.avoided else exclude})
            found = [c for c in found if c.id != cover.id] + [cover]
            served.append(item)
        return state, found, served

    def wishes(self, before: ChatState, text: str, reading: "ContextReading | None", user: dict,
               unread: "list[Unread]") -> list[Wish]:
        """The typed wishes, this message's last. A first message counts even when nothing was read in it
        ("something cheap"); a later one when it changes something or has words without a tag, so that a change of
        mind stands after what it takes back. One that only answers the question, or says nothing new, does not."""
        if reading is not None:
            changes = reading.changes
            if reading.fallback:
                return before.wishes
            said = any(changes["added"].values()) or changes["max_price"] is not None or changes["min_price"] is not None \
                or any(changes[name] for name in ("removed", "reversed", "dropped_anchors", "cleared"))
            if not said and not user["unmatched"]:
                return before.wishes
        left = [word for word in unread if word.word in user["unmatched"]]
        wanted = [word for word in left if not word.avoided]
        wish = Wish(text=text, wanted=[word.word for word in wanted][:10],
                    avoided=[word.word for word in left if word.avoided][:10],
                    english=[word.english for word in wanted if word.english][:10])
        return [*before.wishes, wish][-MAX_WISHES:]

    def select(self, found: list[Candidate], state: ChatState, first: bool) -> list[str]:
        """The selector's picks. `first`: the conditions are only what this one wish said, so it speaks for them."""
        if self.selector is None or not found:
            return []
        info = self.game_info([candidate.appid for candidate in found])
        names = CoveredNames(self.names, state.covers)
        views = [candidate_view(c, state, self.catalog, names, info, "ja") for c in found]
        return self.selector.select(views, state.wishes, [] if first else self.conditions(state))

    def conditions(self, state: ChatState) -> list[str]:
        """The conditions in words, for the selector's Japanese prompt."""
        names, said = CoveredNames(self.names, state.covers), as_said(state)
        words = [f"「{names.attribute(key, 'ja')['label']}」が欲しい" for key in said.include]
        words += [f"「{names.attribute(key, 'ja')['label']}」を避けたい" for key in said.exclude]
        words += [RELATION_WORDS[state.relation or "similar"].format(name=names.game(a)["name"]) for a in state.anchors]
        if state.max_price is not None:
            words.append(f"予算は ${state.max_price:g} まで")
        if state.min_price is not None:
            words.append(f"${state.min_price:g} より高いもの")
        return words

    def offer(self, state: ChatState, after: ChatState, user: dict, unread: list[str], lang: Lang,
              suggestion: "Suggestion | None" = None) -> "tuple[Offer | None, list[str], Suggestion | None]":
        """A condition to offer for the words no tag was found for, the words that stay unread, and what the LLM
        made of them. Words that ask for nothing new, or for a condition this message set or took back, are not
        unread. A condition is offered once, and only if games would be left (`after` has the shown ones)."""
        if self.suggest is None or not unread:
            return None, unread, None
        suggestion = suggestion or self.suggest(state, user, unread, lang)
        settled = {"include": set(state.include), "exclude": set(state.exclude)}
        handled = {item["key"] for name in ("removed", "reversed", "kept") for item in user[name]}
        idle, chosen = set(suggestion.idle), None
        for offer in suggestion.offers:
            if offer.key in handled or offer.key in settled[offer.side]:
                idle.add(offer.words)
            elif chosen is None and offer.key not in state.include + state.exclude + state.asked:
                tried = apply_update(after, TurnUpdate(**{offer.side: [offer.key]}))
                chosen = offer if self.retriever.retrieve(tried, 1) else None
        return chosen, [word for word in unread if word not in idle], suggestion

    def turn(self, request: DialogueRequest) -> dict:
        """The whole turn at once: the response of `stream`, with what came after it filled in."""
        response: dict = {}
        for event in self.stream(request):
            if event["event"] == "turn":
                response = event["response"]
            elif event["event"] == "ask":
                response["turn"]["reply"]["ask"] = event["ask"]
            elif event["event"] == "reason":
                view = next(view for view in response["turn"]["candidates"] if view["appid"] == event["appid"])
                view["explanation"] = event["explanation"]
        return response

    def stream(self, request: DialogueRequest) -> Generator[dict, None, None]:
        """The turn in parts, each given as soon as it is there:

        - {"event": "read", "state"}: the conditions as the screen shows them, once the message is read
        - {"event": "turn", "response", "asking", "writing"}: the reply, the games and the next question, with what the
          LLM is still writing: the question's words (`asking`; the reply's "ask" is None here) and the reasons of the
          games in `writing` (every explanation is None here)
        - {"event": "ask", "ask"}: the question's words, or None for the screen's own; only when `asking`
        - {"event": "reason", "appid", "explanation"}: for each game of `writing` that the LLM gave a reason for

        ParserUnavailable is raised before the first part. The turn is logged when it ends, also when it is closed
        after the second part (the user went on without waiting for the rest).
        """
        start = time.perf_counter()
        sent = request
        dialogue_id = request.dialogue_id or uuid.uuid4().hex
        before = request.state or ChatState()
        if before.offer is not None and request.answer is not None and request.answer.key == before.offer.key:
            # yes / no to the offer, as an answer about its key (a no does not say that the user avoids it)
            answer = AnswerInput(key=request.answer.key, answer=before.offer.answer(request.answer.answer))
            request = request.model_copy(update={"answer": answer})
        text = (request.text or "").strip()
        lang = request.lang
        button = request.answer if request.answer is not None and ATTRIBUTE_KEY.match(request.answer.key) else None
        # an older screen sends a button with the text it split it from: the button is the answer, and the text does
        # not answer the same question again
        pending = before.pending if button is None or button.key != before.pending else None
        parsed: TurnUpdate | None = None
        reading: ContextReading | None = None
        unmatched: list[str] = []
        instead: list[Instead] = []  # the avoided words of which the graph has only the opposite
        unread: list[Unread] = []
        suggestion: Suggestion | None = None
        covered: list[Cover] = []
        base, said_before = before, as_said(before)
        over = False  # the user starts over: what was said before is not looked back at
        names = CoveredNames(self.names, before.covers)
        if text and (before.recent or before.pending):  # a later message: read with the conversation in view
            if self.context is None:
                raise ParserUnavailable()
            reading = self.context(said_before, pending, text, lang)
            base, unmatched = as_searched(reading.state), list(reading.unmatched)
            over = reading.info.get("path") == "start_over"
            for cover in before.covers:  # one the user now wants, or wants no more, is a condition: not unread
                if cover.id in base.include:
                    if not any(item.word == cover.word and item.avoided for item in reading.info.get("instead", [])):
                        unmatched = [word for word in unmatched if word != cover.word]
                    covered += [c for c in base.covers if c.id == cover.id and cover.id not in before.include]
                elif cover.id in reading.state.include:  # but the user avoids each of its tags by name
                    unmatched = list(dict.fromkeys(unmatched + [cover.word]))
                    reading.read.include = [key for key in reading.read.include if key != cover.id]
                    reading.changes["reversed"] = [key for key in reading.changes["reversed"] if key != cover.id]
                    reading.changes["removed"] = list(dict.fromkeys(reading.changes["removed"] + [cover.id]))
            # "3Dが嫌だなんて言ってないよ" took it back; a mention on the other side ("やっぱり3Dは避けたい") still counts
            back = {cover.word: cover.id not in before.include for cover, now in zip(before.covers, base.covers)
                    if cover.keys and not now.keys and cover.id not in reading.state.include}
            # a wish must be in the message's own words: "？苦手ですよ、遊ばないよ" was read as 3D wanted
            supplied = reading.changes.get("ungrounded") or []
            instead = [item for item in reading.info.get("instead", []) if back.get(item.word) != item.avoided
                       and (item.avoided or item.word not in supplied)]
            unmatched = [word for word in unmatched if word not in back or any(item.word == word for item in instead)]
            instead = [item for item in instead if item.word in unmatched]
            unread = reading.info.get("unread", [])
            updates = self.button_updates(request, before)
        elif text:  # a first message (or an older client's state): the parser alone
            if self.parse is None:
                raise ParserUnavailable()
            result = self.parse(text)
            unmatched = list(getattr(result, "unmatched", []) or [])
            instead, unread = list(getattr(result, "instead", [])), list(getattr(result, "unread", []))
            parsed = _update(result)
            updates = [parsed.model_copy(update={"tentative": True})] + self.button_updates(request, before)
        else:
            updates = self.button_updates(request, before)
        user = self.user_view(said_before, text, parsed, reading, button, pending, unmatched, lang, names)
        if instead and reading is not None and self.suggest is not None:  # "3Dが嫌だなんて言った？" avoids nothing
            suggestion = self.suggest(base, user, unmatched, lang)
            instead = [item for item in instead if item.word not in suggestion.idle]
            unmatched = [word for word in unmatched if word not in back or word not in suggestion.idle]
        if instead:
            base, newly, instead = self.cover(instead, parsed or TurnUpdate(), base)
            unmatched = [word for word in unmatched if word not in {item.word for item in instead}]
            names = CoveredNames(self.names, base.covers)
            for cover in newly:
                item, side = names.attribute(cover.id, lang), "include" if cover.id in base.include else "exclude"
                if cover.id in getattr(said_before, side):
                    if all(kept["key"] != cover.id for kept in user["kept"]):
                        user["kept"].append({**item, "side": side})
                elif all(said["key"] != cover.id for said in user[side]):
                    user[side].append(item)
                    if any(said["key"] == cover.id for said in user["removed"]):  # taken back on one side, set on the other
                        user["removed"] = [said for said in user["removed"] if said["key"] != cover.id]
                        user["reversed"].append({**item, "now": side})
            covered = [c for c in covered if c.id not in {n.id for n in newly}] + newly
            user["unmatched"] = unmatched
        state = self.apply(base, request, updates)
        # a tag of an avoided cover that a button took off, or that the user now wants, is no longer held; nor are
        # those of a wanted cover that a button took off
        state = state.model_copy(update={"covers": [
            cover.model_copy(update={"keys": [key for key in cover.keys if key in state.exclude]
                                     if cover.id not in base.include
                                     else [key for key in cover.keys if key not in state.exclude]
                                     if cover.id in state.include else []})
            for cover in state.covers]})
        yield {"event": "read", "state": state_view(state, names, lang)}
        found = self.retriever.retrieve(state, POOL if self.selector is not None else LIST_SIZE)
        shown = found[:LIST_SIZE]
        after = record_shown(state, [candidate.appid for candidate in shown])
        pool: list[Candidate] = self.retriever.retrieve(after, POOL_SIZE) if shown else []
        offer = None
        if reading is not None and reading.fallback is not None and pending:
            question, offer = pending, before.offer  # it could not be read: the question on screen is asked again
        else:
            if shown:
                offer, unmatched, suggestion = self.offer(state, after, user, unmatched, lang, suggestion)
                user["unmatched"] = unmatched
                taken = state.include + state.exclude + state.asked
                opposite = next((item for item in instead if item.avoided and item.key not in taken), None)
                if opposite is not None:
                    tried = apply_update(after, TurnUpdate(include=[opposite.key]))
                    if self.retriever.retrieve(tried, 1):
                        offer = Offer(key=opposite.key, side="include", words=opposite.word)
            question = offer.key if offer else self.questioner.choose(after, pool) if pool else None
        entropy = entropy_table(after, pool, self.catalog) if question and not offer else {}
        if question is not None:
            after = record_question(after, question)
        after = after.model_copy(update={"pending": question, "offer": offer})
        if text or button is not None:  # the turns the next message is read with (not those of other buttons)
            if reading is not None:
                read = reading.read
            elif parsed is not None:
                read = RecentRead(include=parsed.include, exclude=parsed.exclude, anchors=parsed.anchors,
                                  relation=parsed.relation, max_price=parsed.max_price,
                                  min_price=parsed.min_price)
            else:
                read = RecentRead()
            answered = RecentAnswer(key=button.key, answer=button.answer) if button is not None \
                else reading.answered if reading is not None else None
            for side in ("include", "exclude"):  # the covers that this message brought, or turned round
                new = [cover.id for cover in covered if (cover.id in base.include) == (side == "include")
                       and cover.id not in getattr(said_before, side) + getattr(read, side)]
                read = read.model_copy(update={side: getattr(read, side) + new})
            entry = RecentTurn(user=text or None, button=answered, read=_with_answer(read, button), asked=question,
                               offer=offer)
            after = after.model_copy(update={"recent": ([*([] if over else before.recent), entry])[-MAX_KEPT:]})
        if request.clear_budget and after.recent:  # no turn of its own: a later message must not bring the limits back
            last = after.recent[-1]
            read = last.read.model_copy(update={"dropped": ["max_price", "min_price"]})
            after = after.model_copy(update={"recent": [*after.recent[:-1], last.model_copy(update={"read": read})]})
        relax = self.relaxations(state) if not shown else []
        if text:
            wishes = [] if over else self.wishes(before, text, reading, user, unread)
            state, after = (s.model_copy(update={"wishes": wishes}) for s in (state, after))
        counted = [c.appid for c in shown] + [c.appid for c in pool]
        picks = self.select(found, state, first=before == ChatState() and bool(text))
        if picks:
            by_appid = {candidate.appid: candidate for candidate in found}
            shown = ([by_appid[appid] for appid in picks] + [c for c in found if c.appid not in picks])[:LIST_SIZE]
            after = after.model_copy(update={"shown": record_shown(state, [c.appid for c in shown]).shown})
        seconds = time.perf_counter() - start

        info = self.game_info([candidate.appid for candidate in shown])
        views = [candidate_view(c, state, self.catalog, names, info, lang) for c in shown]
        response = {
            "dialogue_id": dialogue_id,
            "retriever": self.mode,
            "state": after.model_dump(),
            "turn": {
                "turn": state.turn,
                "user": user,
                "state": state_view(state, names, lang),
                "candidates": views,
                "selected": picks,  # the games the LLM put first
                # the words without a tag that the picks still took into account
                "weighed": [word for word in user["unmatched"]
                            if picks and any(word in wish.wanted + wish.avoided for wish in state.wishes)],
                "covered": [{"word": cover.word, "side": "include" if cover.id in base.include else "exclude",
                             "tags": [self.names.attribute(key, lang) for key in cover.keys]} for cover in covered],
                "question": self.names.attribute(question, lang) if question else None,
                "offer": {"side": offer.side, "words": offer.words} if offer else None,
                "why": question_why(question, pool, entropy, self.catalog, self.names, lang)
                if question and not offer else None,
                "relax": [{**option, "attribute": names.attribute(option["key"], lang) if option["key"] else None}
                          for option in relax],
                "reply": None,
            },
        }
        for view in views:
            view["explanation"] = None
        reply, parts, asking = None, None, False
        writing: list[str] = []
        write_start = time.perf_counter()
        if self.explainer is not None:
            fully_met = sum(all(self.catalog.meets(appid, key, state) for key in state.tentative) for appid in counted)
            told = {**response["turn"], "state": state_view(as_said(state), names, lang)}  # "3D", not the tags for it
            capped = len(pool) >= POOL_SIZE
            lines = turn_facts(told, self.action_lines(request, lang, names), lang,
                               POOL_SIZE if capped else len(counted), fully_met if state.tentative else None, capped)
            parts = self.explainer.reply_parts(lines, lang, len(views),
                                               [item["label"] for item in told["state"]["exclude"]])
            reply = next(parts, None)
            asking = reply is not None and question is not None and offer is None  # the screen words an offer itself
            if not asking:
                parts.close()  # the model need not write the rest
            response["turn"]["reply"] = reply
            writing = [candidate["appid"] for candidate, _ in self.explainer.told(views, lang)]
        context = None
        if reading is not None:
            context = {"path": reading.info.get("path", "review"), "meaning": reading.info.get("meaning"),
                       "raw": reading.info.get("raw"), "links": reading.info.get("links"),
                       "confirm": reading.info.get("confirm"), "confirm_failed": reading.info.get("confirm_failed"),
                       "reread": reading.info.get("reread"), "misread": reading.info.get("misread"),
                       "objects": reading.info.get("objects"), "sides": reading.info.get("sides"),
                       "address": reading.info.get("address"), "tone": reading.info.get("tone"),
                       "agreed": reading.info.get("agreed"), "money": reading.info.get("money"),
                       "limit": reading.info.get("limit"), "amount": reading.info.get("amount"),
                       "about": reading.info.get("about"), "earlier": reading.info.get("earlier"),
                       "decided_by": reading.info.get("decided_by"), "dear": reading.info.get("dear"),
                       "not_meant": reading.info.get("not_meant"),
                       "offer_reply": reading.info.get("offer_reply"),
                       "changes": reading.changes,
                       "unmatched": reading.unmatched, "fallback": reading.fallback,
                       "prompt_chars": reading.info.get("prompt_chars"), "calls": reading.info.get("calls", [])}
        elif text:
            context = {"path": "first", "unmatched": unmatched}
        if suggestion is not None:
            context["offer"] = {**suggestion.info, "offered": offer.model_dump() if offer else None,
                                "idle": suggestion.idle}
        explanations: dict = {}
        try:
            yield {"event": "turn", "response": response, "asking": asking, "writing": writing}
            if asking:
                reply = next(parts, reply)
                parts.close()
                yield {"event": "ask", "ask": reply["ask"]}
            if writing:
                for appid, explanation in self.explainer.explain_parts(views, lang):
                    explanations[appid] = explanation
                    yield {"event": "reason", "appid": appid, "explanation": explanation}
        finally:
            self.log(dialogue_id, sent, before, state, shown, len(pool), question, seconds, relax,
                     explanations, time.perf_counter() - write_start, reply, context, picks, [c.appid for c in found])

    def user_view(self, before: ChatState, text: str, parsed: TurnUpdate | None, reading: "ContextReading | None",
                  button: AnswerInput | None, pending: str | None, unmatched: list[str], lang: Lang,
                  names: Names) -> dict:
        """The response's turn.user: what the turn read from the text and did with it (app/web/src/types/dialogue.ts
        UserTurn, and turn_facts for the reply). A first message gives what the parser read. A later one gives in
        include / exclude / anchors and the prices what it added (new conditions, the keys it turned round, the
        amounts it stated), its answer to the question in `answer` (typed), and what it took back apart: removed
        (with the side each was on), reversed (with the side each is on now), dropped_anchors, cleared_budget. `kept`
        has the conditions it spoke for that were there before (with their side): said again, or defended in a
        protest; `kept_budget`: the message complained about the budget, which stays as it was. `unanswered` is the question on screen when the message did not answer it, `fallback` whether it
        could not be read (nothing changed)."""
        attribute = lambda key: names.attribute(key, lang)  # noqa: E731
        user = {"text": text or None, "include": [], "exclude": [], "anchors": [], "relation": None, "max_price": None,
                "min_price": None, "unmatched": unmatched, "removed": [], "kept": [], "reversed": [],
                "dropped_anchors": [], "cleared_budget": False, "kept_budget": False, "answer": None, "unanswered": None, "fallback": False}
        if parsed is not None:
            user.update(include=[attribute(k) for k in parsed.include], exclude=[attribute(k) for k in parsed.exclude],
                        anchors=[self.names.game(a) for a in parsed.anchors], relation=parsed.relation,
                        max_price=parsed.max_price, min_price=parsed.min_price)
        elif reading is not None and reading.fallback is not None:
            user["fallback"] = True
        elif reading is not None:
            changes = reading.changes
            added, turned = changes["added"], changes["reversed"]
            on_side = lambda k: {**attribute(k), "side": "include" if k in before.include else "exclude"}  # noqa: E731
            again = [k for side in ("include", "exclude") for k in added[side] if k in getattr(before, side)]
            added = {**added, **{side: [k for k in added[side] if k not in again] for side in ("include", "exclude")}}
            # a key turned round is usually also a new mention (the review restates it on its new side): once
            include = dict.fromkeys(added["include"] + [k for k in turned if k in before.exclude])
            exclude = dict.fromkeys(added["exclude"] + [k for k in turned if k in before.include])
            user.update(
                include=[attribute(k) for k in include], exclude=[attribute(k) for k in exclude],
                anchors=[self.names.game(a) for a in added["anchors"]], relation=changes.get("relation"),
                max_price=changes["max_price"], min_price=changes["min_price"],
                removed=[on_side(k) for k in changes["removed"]],
                kept=[on_side(k) for k in dict.fromkeys(changes["kept"] + again)],
                reversed=[{**attribute(k), "now": "include" if k in before.exclude else "exclude"} for k in turned],
                dropped_anchors=[self.names.game(a) for a in changes["dropped_anchors"]],
                cleared_budget=bool(changes["cleared"]), kept_budget=bool(changes.get("kept_budget")),
                unanswered=attribute(pending) if pending and reading.answered is None else None)
        if button is not None:
            user["answer"] = {"question": attribute(button.key), "answer": button.answer, "typed": False}
        elif reading is not None and reading.answered is not None:
            user["answer"] = {"question": attribute(reading.answered.key), "answer": reading.answered.answer,
                              "typed": True}
        if user["answer"] and before.offer is not None and before.offer.key == user["answer"]["question"]["key"]:
            user["answer"]["offer"] = True  # it took the offer, or declined it ("no_preference")
        return user

    def action_lines(self, request: DialogueRequest, lang: Lang, names: Names) -> list[str]:
        """The user's button actions of this request in words, for the reply (the response does not carry them)."""
        words = ACTION_WORDS[lang]
        lines = []
        if request.card is not None and APPID.match(request.card.appid):
            lines.append(words[request.card.action].format(name=self.names.game(request.card.appid)["name"]))
        for key in _clean(request.confirm, ATTRIBUTE_KEY, 30):
            lines.append(words["confirm"].format(label=names.attribute(key, lang)["label"]))
        for key in _clean(request.remove, ATTRIBUTE_KEY, 30):
            lines.append(words["remove"].format(label=names.attribute(key, lang)["label"]))
        lines += [words[flag] for flag in ("confirm_relation", "clear_budget", "clear_anchor") if getattr(request, flag)]
        return lines

    def log(self, dialogue_id: str, request: DialogueRequest, before: ChatState, state: ChatState,
            shown: list[Candidate], pool_size: int, question: str | None, seconds: float,
            relax: list[dict] | None = None, explanations: dict | None = None,
            explain_seconds: float = 0.0, reply: dict | None = None, context: dict | None = None,
            selected: list[str] | None = None, found: list[str] | None = None) -> None:
        """One JSON line per turn, to see later how often the tier mode falls back to a lower tier on real input, and
        what the LLM wrote as reasons from which facts. `context` is how the text was read (None without
        text): path "first" (the parser), "review" or "fallback" (next_message.py), and for those two the review's
        meaning, its raw output, the links, the changes, the unread words, why it fell back, the prompt's length
        and each LLM call's timings, enough to replay the reading without the LLM."""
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
            "unmet_tentative": {c.appid: [k for k in state.tentative if not self.catalog.meets(c.appid, k, state)]
                                for c in shown},
            "pool_size": pool_size,
            "relax": relax or [],
            "question": question,
            "seconds": round(seconds, 3),
            "explanations": explanations or {},
            "reply": reply,
            "explain_seconds": round(explain_seconds, 3),
            "context": context,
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
    """Free text came in, but the parser (Ollama) could not be loaded, or no reader of later messages was given."""


# ---- the engine the API uses: each step's model, and the parts put together ----

# A first message is read by the parser alone.
FIRST_MODEL = os.environ.get("NLU_MODEL") or DEFAULT_LLM_MODEL
FIRST_MAX_TOKENS = 1024  # an output takes up to about 150 tokens; the model now and then never ends one

_parser_lock = threading.Lock()
_parser_box: dict = {}


def _first_complete(messages: list[dict], schema: dict) -> dict:
    """The parser's LLM calls for a first message."""
    return complete_json(messages, schema, model=FIRST_MODEL, max_tokens=FIRST_MAX_TOKENS)


def _load_parser():
    """The Japanese parser (first_message.py), loaded on the first free text: it embeds the graph's names via Ollama."""
    from app.api.dialogue_recommend.read_message.first_message import load_parser
    from app.api.dialogue_recommend.read_message.check_tag_meaning import CheckedParser

    with _parser_lock:
        if "parser" not in _parser_box:
            try:
                _parser_box["parser"] = CheckedParser(load_parser(get_graph_reader(), _first_complete), _first_complete)
            except (OSError, RuntimeError) as error:  # Ollama is not reachable, or lacks the model
                raise ParserUnavailable() from error
        return _parser_box["parser"]


def _parse(text: str):
    """A first message, read by the parser alone. The parser gives any amount as the most to pay; whether "10ドル以上" means
    the least is asked apart (next_message.with_limit)."""
    from app.api.dialogue_recommend.read_message.next_message import with_limit

    parser = _load_parser()
    try:
        return with_limit(text, parser.parse(text), _context_complete)
    except OSError as error:
        raise ParserUnavailable() from error


# A later message is read in the context of the conversation (next_message.py). Past the timeout the message is not read
# (nothing changes).
CONTEXT_MODEL = os.environ.get("DIALOGUE_CONTEXT_MODEL") or DEFAULT_LLM_MODEL
CONTEXT_TIMEOUT = float(os.environ.get("DIALOGUE_CONTEXT_TIMEOUT", "60"))
CONTEXT_MAX_TOKENS = 512  # a review takes 60-180 tokens; one in 200 never ended before the timeout


def _context_complete(messages: list[dict], schema: dict) -> dict:
    """The review's and its link's LLM call, with each call's time kept for the turn's log."""
    from app.api.dialogue_recommend.read_message.next_message import TIMINGS

    start = time.perf_counter()
    answer = complete_json(messages, schema, model=CONTEXT_MODEL, timeout=CONTEXT_TIMEOUT, max_tokens=CONTEXT_MAX_TOKENS)
    calls = TIMINGS.get()
    if calls is not None:
        calls.append({"model": CONTEXT_MODEL, "seconds": round(time.perf_counter() - start, 3)})
    return answer


def _read_in_context(state, pending, text, lang):
    """A later message, read with the conversation in view; the reader shares the parser's name indexes (nothing is
    embedded again) and the engine's names, with the words of the conversation's covers."""
    from app.api.dialogue_recommend.read_message.next_message import ContextReader
    from app.api.dialogue_recommend.read_message.check_tag_meaning import CheckedParser

    parser = CheckedParser(_load_parser(), _context_complete)
    names = CoveredNames(get_names(), state.covers)
    return ContextReader(parser, names, _context_complete).read(state, pending, text, lang)


def _suggest(state, user, unread, lang):
    """What to offer for the words of a message that no tag was found for (offer_tag.py), on the context's model."""
    from app.api.dialogue_recommend.read_message.offer_tag import Suggester, Suggestion, japanese_index

    parser, names = _load_parser(), get_names()
    with _parser_lock:
        if "suggester" not in _parser_box:
            try:
                japanese = japanese_index(names, embed)
            except (OSError, RuntimeError) as error:
                return Suggestion(info={"failed": repr(error)})
            _parser_box["suggester"] = Suggester(parser, names, _context_complete, japanese)
    return _parser_box["suggester"](state, user, unread, lang)


EXPLAIN_MODEL = os.environ.get("DIALOGUE_EXPLAIN_MODEL") or DEFAULT_LLM_MODEL
# The games wait for the reply, which takes 1-2 s: past the timeout the screen shows its own sentences.
EXPLAIN_TIMEOUT = float(os.environ.get("DIALOGUE_EXPLAIN_TIMEOUT", "20"))
EXPLAIN_MAX_TOKENS = 1024  # five reasons take about 400
EXPLAIN_CALL = {"model": EXPLAIN_MODEL, "timeout": EXPLAIN_TIMEOUT, "max_tokens": EXPLAIN_MAX_TOKENS}


def _explain_complete(messages: list[dict], schema: dict) -> dict:
    """The reply's and reasons' LLM call."""
    return complete_json(messages, schema, **EXPLAIN_CALL)


def _explain_stream(messages: list[dict], schema: dict) -> Iterator[str]:
    """The same call, its output in pieces."""
    return stream_json(messages, schema, **EXPLAIN_CALL)


# "llm": the LLM picks the first games among the retriever's 20 (choose_top_games.py); "formula": the retriever's order
SELECT_MODE = os.environ.get("DIALOGUE_SELECT", "llm")
EXPLAIN = os.environ.get("DIALOGUE_EXPLAIN", "1") != "0"
_engine_lock = threading.Lock()


@cache
def get_names() -> Names:
    return Names(get_graph_reader())


def build_engine(retriever: Retriever, explain: bool, select: bool, log_root: Path | None) -> DialogueEngine:
    """The engine with every LLM call it needs. The evaluation builds it with other retrievers."""
    reader, names = get_graph_reader(), get_names()
    catalog = load_catalog(reader)
    kinds: dict[str, set[str]] = {}
    for tag_id in names.tag_by_id:
        kinds.setdefault(tag_key(tag_id), set()).add(tag_id.split(":", 1)[0])
    features = frozenset(key for key, kind in kinds.items() if kind == {"feature"})
    explainer = None
    if explain:
        explainer = Explainer(_explain_complete, top=TOP, stream=_explain_stream)
    selector = None
    if select:
        selector = Selector(reader, _context_complete)
    return DialogueEngine(
        retriever, catalog, names, lambda appids: game_info(reader, appids), _parse, mode=RETRIEVER_MODE,
        log_root=log_root, explainer=explainer, context=_read_in_context, suggest=_suggest,
        coverer=Coverer(catalog, names.tag, _context_complete, features), selector=selector,
    )


@cache
def _load_engine() -> DialogueEngine:
    retriever = GraphRetriever(get_graph_reader(), tier=RETRIEVER_MODE == "tier")
    return build_engine(retriever, explain=EXPLAIN, select=SELECT_MODE == "llm", log_root=LOG_ROOT)


def get_dialogue_engine() -> DialogueEngine:
    with _engine_lock:  # a request during the warm-up waits for it instead of loading everything again
        return _load_engine()


WARM_TRIES = 12
WARM_WAIT = 5.0  # seconds; Neo4j may still be starting


def warm_up() -> None:
    """Load what the first dialogue turn needs (graph names, indexes, the Ollama models), so that it need not wait.
    DIALOGUE_WARM=0 turns it off; when it fails, the first turn loads them as before."""
    for attempt in range(WARM_TRIES):
        try:
            get_dialogue_engine().retriever.retrieve(ChatState(), POOL_SIZE)
            _parse("ホラーゲームがやりたい")
            return
        except Exception as error:  # the graph or Ollama is not up (yet)
            logging.getLogger("uvicorn.error").info("dialogue warm-up %d: %s", attempt + 1, type(error).__name__)
            time.sleep(WARM_WAIT)

"""Validate a file of context-understanding cases (the format of eval/dialogue_context/cases.jsonl).

usage (from the repo folder, with the project's venv; it only reads the graph, through GraphReader):
    python eval/dialogue_context/check_cases.py CASES.jsonl [--min-per-category N] [--graph ucsd]

Every line must be one case:
  id, category, lang ("ja" | "en"), history, state, pending_question, message, expect, ambiguous, why
  history turn: user (typed text or null), button (null or {"key", "answer"}), read, reply, asked
  read: include, exclude, anchors, relation, max_price, min_price -- what the system took from the turn: the
        text's reading plus the button's effect (yes to a tag or studio = the key in include, no = in exclude; yes to
        price:N = max_price N, no = min_price N; either = nothing)

What is checked:
- format: the fields above and their types; the id's prefix names the category (one prefix per category in a
  file); the message fits one turn
- history: each button answers the question on screen (the previous turn's asked) and its effect is in read; each
  question is in the live question catalog and could be asked then (not settled or asked before, a price band
  that still narrows, before MAX_TURNS)
- state: ChatState keeps every value as given; it equals the replay of the history through the work tree's
  apply_update / record_question (the text's reading first and tentative, then the button, one turn each);
  turn = number of earlier turns; pending_question = the last question asked
- expect: known fields, well-formed keys, no contradictions, every outcome can be met, every outcome states
  max_price and min_price, and each alternative checks every field the main outcome checks (score.py warns
  otherwise), no outcome given twice
- graph: every tag key, studio key and appid exists
- gold sanity by category: question_or_chat passes with nothing changed; a pushback, correction, change of mind or
  dropped condition fails with nothing changed; a restatement keeps every condition of the state, and reported
  speech every include, exclude and anchor; a typed yes needs the pending key in include, a typed no never has
  it there, a typed "either" and a message that ignores the question leave the pending key (or the budget)
  alone; a message naming 3D but not 2D never excludes 2D and never uses 3D Vision
Prints counts by category and language and the cases that already pass with nothing changed; exits 1 on any
problem.
"""

import argparse
import json
import math
import os
import sys
import unicodedata
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.environ.setdefault("GRAPH", "ucsd")

from app.api.chat_questioner import MAX_TURNS, PRICE_BANDS, load_catalog, price_key  # noqa: E402
from app.api.chat_state import (  # noqa: E402
    APPID, ATTRIBUTE_KEY, MAX_TURN_TEXT, ChatState, TurnUpdate, apply_update, record_question)
from utils.graph_reader import GraphReader  # noqa: E402

CATEGORIES = {  # category -> the id prefixes it may use (one per file)
    "direct_want": ("want",), "direct_avoid": ("avoid",), "indirect_want": ("iwant",), "indirect_avoid": ("iavoid",),
    "double_negative": ("dneg",), "rhetorical_pushback": ("pushback",), "explicit_correction": ("correct",),
    "restatement": ("restate",), "reported_speech": ("reported",), "free_answer_yes": ("fyes",),
    "free_answer_no": ("fno",), "free_answer_either": ("feither",), "price_answer": ("price",),
    "ignores_question": ("ignore",), "change_of_mind": ("mind",), "drop_condition": ("drop",),
    "question_or_chat": ("chat",), "complaint": ("complaint", "complain"), "number_words": ("number",),
    "first_message": ("first",),
}
CASE_FIELDS = {"id", "category", "lang", "history", "state", "pending_question", "message", "expect", "ambiguous",
               "why"}
TURN_FIELDS = {"user", "button", "read", "reply", "asked"}
READ_FIELDS = {"include", "exclude", "anchors", "relation", "max_price", "min_price"}
STATE_FIELDS = {"include", "exclude", "tentative", "anchors", "relation", "max_price", "min_price", "asked", "turn"}
SETS = ("include", "exclude", "anchors")
LIST_FIELDS = {f"{base}{suffix}" for base in SETS for suffix in ("", "_has", "_not")}
PRICES = ("max_price", "min_price")
OUTCOME_FIELDS = LIST_FIELDS | set(PRICES)
ANSWERS = {"yes", "no", "no_preference"}
RELATIONS = {None, "similar", "same_developer", "co_played"}
PRICE_KEYS = {price_key(band) for band in PRICE_BANDS}
UNCHANGED_PASSES = {"question_or_chat"}
UNCHANGED_FAILS = {"rhetorical_pushback", "explicit_correction", "change_of_mind", "drop_condition"}

problems: list[str] = []


def fail(case_id: str, message: str) -> None:
    problems.append(f"{case_id}: {message}")


# ---- outcomes ----

def same_price(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), abs_tol=1e-6)


def holds(outcome: dict, after: dict, before: dict) -> bool:
    """Whether one outcome (the main expect or an alternative) holds for the conditions `after`, as score.py."""
    for base in SETS:
        got = {str(v) for v in after.get(base) or []}
        if base in outcome and got != set(outcome[base]):
            return False
        if not set(outcome.get(f"{base}_has", [])) <= got or set(outcome.get(f"{base}_not", [])) & got:
            return False
    for field in PRICES:
        if field in outcome:
            wanted = before.get(field) if outcome[field] == "same" else outcome[field]
            if not same_price(after.get(field), wanted):
                return False
    return True


def outcomes(expect: dict) -> list[dict]:
    main = {k: v for k, v in expect.items() if k != "alternatives"}
    return [main] + list(expect.get("alternatives") or [])


def passes(expect: dict, after: dict, before: dict) -> bool:
    return any(holds(outcome, after, before) for outcome in outcomes(expect))


def conditions(state: dict) -> dict:
    return {field: state.get(field) for field in SETS + PRICES}


def witness(outcome: dict, before: dict) -> dict:
    """The smallest conditions the outcome asks for, to show that it can be met."""
    after = {base: list(outcome.get(base, outcome.get(f"{base}_has", []))) for base in SETS}
    for field in PRICES:
        value = outcome.get(field, before.get(field))
        after[field] = before.get(field) if value == "same" else value
    return after


def requires(outcome: dict, base: str, item: str) -> bool:
    """Every result the outcome accepts has `item` in `base`."""
    return item in outcome.get(base, []) or item in outcome.get(f"{base}_has", [])


def forbids(outcome: dict, base: str, item: str) -> bool:
    """No result the outcome accepts has `item` in `base` (a key never sits in both include and exclude)."""
    if base in outcome and item not in outcome[base]:
        return True
    if item in outcome.get(f"{base}_not", []):
        return True
    other = {"include": "exclude", "exclude": "include"}.get(base)
    return other is not None and requires(outcome, other, item)


def keeps_price(outcome: dict, field: str, before: dict) -> bool:
    value = outcome.get(field)
    return value == "same" or (field in outcome and value != "same" and same_price(value, before.get(field)))


# ---- format ----

def check_keys(case_id: str, where: str, values, allow_price: bool = False) -> None:
    if not isinstance(values, list):
        fail(case_id, f"{where} is not a list")
        return
    for value in values:
        if not isinstance(value, str) or not ATTRIBUTE_KEY.match(value):
            fail(case_id, f"{where}: malformed key {value!r}")
        elif value.startswith("price:") and not allow_price:
            fail(case_id, f"{where}: price key {value} where only tag and studio keys belong")
    if isinstance(values, list) and len(set(map(str, values))) != len(values):
        fail(case_id, f"{where}: a key given twice")


def check_anchors(case_id: str, where: str, values) -> None:
    if not isinstance(values, list) or not all(isinstance(v, str) and APPID.match(v) for v in values):
        fail(case_id, f"{where}: anchors must be appid strings, got {values!r}")


def check_price(case_id: str, where: str, value, allow_same: bool) -> None:
    if value is None or (allow_same and value == "same"):
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        fail(case_id, f"{where}: bad price {value!r}")


def button_update(button: dict) -> TurnUpdate:
    key, answer = button["key"], button["answer"]
    return (TurnUpdate(include=[key]) if answer == "yes" else TurnUpdate(exclude=[key]) if answer == "no"
            else TurnUpdate(no_preference=[key]))


def text_part(turn: dict) -> dict:
    """The parser's reading of a history turn: its read without the button's effect."""
    read = turn["read"]
    part = {"include": list(read["include"]), "exclude": list(read["exclude"]), "anchors": list(read["anchors"]),
            "relation": read["relation"], "max_price": read["max_price"], "min_price": read["min_price"]}
    button = turn.get("button")
    if button:
        key, answer = button["key"], button["answer"]
        if key.startswith("price:"):
            side = {"yes": "max_price", "no": "min_price"}.get(answer)
            if side and same_price(part[side], float(key.split(":", 1)[1])):
                part[side] = None
        elif answer == "yes" and key in part["include"]:
            part["include"].remove(key)
        elif answer == "no" and key in part["exclude"]:
            part["exclude"].remove(key)
    return part


def check_turn(case_id: str, i: int, turn: dict, previous_asked) -> bool:
    if not isinstance(turn, dict) or set(turn) != TURN_FIELDS:
        fail(case_id, f"history[{i}] fields {sorted(turn) if isinstance(turn, dict) else turn!r}")
        return False
    user, button, read = turn["user"], turn["button"], turn["read"]
    if user is not None and (not isinstance(user, str) or not user.strip() or len(user) > MAX_TURN_TEXT):
        fail(case_id, f"history[{i}].user must be null or a message of 1 to {MAX_TURN_TEXT} characters")
    if not isinstance(turn["reply"], str):
        fail(case_id, f"history[{i}].reply must be a string")
    if user is None and button is None:
        fail(case_id, f"history[{i}]: neither text nor button")
    if not isinstance(read, dict) or set(read) != READ_FIELDS:
        fail(case_id, f"history[{i}].read fields {sorted(read) if isinstance(read, dict) else read!r}")
        return False
    check_keys(case_id, f"history[{i}].read.include", read["include"])
    check_keys(case_id, f"history[{i}].read.exclude", read["exclude"])
    check_anchors(case_id, f"history[{i}].read.anchors", read["anchors"])
    check_price(case_id, f"history[{i}].read.max_price", read["max_price"], allow_same=False)
    check_price(case_id, f"history[{i}].read.min_price", read["min_price"], allow_same=False)
    if read["relation"] not in RELATIONS or (read["relation"] is None) != (not read["anchors"]):
        fail(case_id, f"history[{i}].read: relation {read['relation']!r} must be set exactly when there are anchors")
    if set(read["include"]) & set(read["exclude"]):
        fail(case_id, f"history[{i}].read: a key in both include and exclude")
    if button is not None:
        if not isinstance(button, dict) or set(button) != {"key", "answer"} or button["answer"] not in ANSWERS:
            fail(case_id, f"history[{i}]: bad button {button!r}")
            return False
        check_keys(case_id, f"history[{i}].button", [button["key"]], allow_price=True)
        if button["key"] != previous_asked:
            fail(case_id, f"history[{i}]: the button answers {button['key']}, but the question on screen was "
                          f"{previous_asked}")
        key, answer = button["key"], button["answer"]
        if key.startswith("price:"):
            amount = float(key.split(":", 1)[1])
            if answer == "yes" and not same_price(read["max_price"], amount):
                fail(case_id, f"history[{i}]: yes to {key} but read.max_price is {read['max_price']}")
            if answer == "no" and not same_price(read["min_price"], amount):
                fail(case_id, f"history[{i}]: no to {key} but read.min_price is {read['min_price']}")
            if answer != "no" and read["min_price"] is not None and user is None:
                fail(case_id, f"history[{i}]: read.min_price without a no to a price question")
        else:
            if answer == "yes" and key not in read["include"]:
                fail(case_id, f"history[{i}]: yes to {key} but it is not in read.include")
            if answer == "no" and key not in read["exclude"]:
                fail(case_id, f"history[{i}]: no to {key} but it is not in read.exclude")
    band = previous_asked if (previous_asked or "").startswith("price:") else None
    if button is None and band and same_price(read["min_price"], float(band.split(":", 1)[1])):
        fail(case_id, f"history[{i}]: read.min_price is the amount of {band}, but no answer to it is recorded")
    if user is None:
        part = text_part(turn)
        if part["include"] or part["exclude"] or part["anchors"] or any(part[side] is not None for side in PRICES):
            fail(case_id, f"history[{i}]: a reading of text, but no text was typed")
    if turn["asked"] is not None:
        check_keys(case_id, f"history[{i}].asked", [turn["asked"]], allow_price=True)
        if str(turn["asked"]).startswith("price:") and turn["asked"] not in PRICE_KEYS:
            fail(case_id, f"history[{i}]: {turn['asked']} is not one of the price bands {sorted(PRICE_KEYS)}")
    return True


def replay(case_id: str, history: list[dict], catalog_keys: set[str]) -> ChatState:
    """The state after the history, as DialogueEngine holds it, checking each question as it is asked."""
    state = ChatState()
    for i, turn in enumerate(history):
        number = state.turn + 1
        if turn["user"] is not None:
            part = text_part(turn)
            least, most = part["min_price"], part["max_price"]
            if least is not None and state.max_price is not None and least >= state.max_price:  # it replaces the other
                state = state.model_copy(update={"max_price": None})
            if most is not None and state.min_price is not None and most <= state.min_price:
                state = state.model_copy(update={"min_price": None})
            state = apply_update(state, TurnUpdate(include=part["include"], exclude=part["exclude"],
                                                   anchors=part["anchors"], relation=part["relation"],
                                                   max_price=part["max_price"], min_price=part["min_price"],
                                                   tentative=True))
        if turn["button"]:
            state = apply_update(state, button_update(turn["button"]))
        state = ChatState(**{**state.model_dump(), "turn": number})
        if None not in (state.min_price, state.max_price) and state.min_price >= state.max_price:
            fail(case_id, f"history[{i}]: no game is above {state.min_price} and at most {state.max_price}")
        asked = turn["asked"]
        if asked:
            if asked not in catalog_keys:
                fail(case_id, f"history[{i}]: asked {asked}, which is not in the question catalog")
            if asked in state.include or asked in state.exclude or asked in state.asked:
                fail(case_id, f"history[{i}]: asked {asked}, which is already settled or asked")
            if asked.startswith("price:"):
                band = float(asked.split(":", 1)[1])
                if (state.max_price is not None and band >= state.max_price) or \
                        (state.min_price is not None and band <= state.min_price):
                    fail(case_id, f"history[{i}]: the price question {asked} cannot narrow this state")
            if state.turn >= MAX_TURNS:
                fail(case_id, f"history[{i}]: a question after turn {state.turn} (the questioner stops at "
                              f"{MAX_TURNS})")
            state = record_question(state, asked)
    return state


def check_outcome(case_id: str, outcome, where: str, top: bool, before: dict) -> bool:
    if not isinstance(outcome, dict) or not outcome:
        fail(case_id, f"{where} is empty or not an object")
        return False
    unknown = set(outcome) - OUTCOME_FIELDS - ({"alternatives"} if top else set())
    if unknown:
        fail(case_id, f"{where}: unknown fields {sorted(unknown)}")
        return False
    ok = True
    for field in sorted(LIST_FIELDS & set(outcome)):
        known = len(problems)
        if field.startswith("anchors"):
            check_anchors(case_id, f"{where}.{field}", outcome[field])
        else:
            check_keys(case_id, f"{where}.{field}", outcome[field])
        ok = ok and len(problems) == known
    for field in PRICES:
        if field not in outcome:
            fail(case_id, f"{where}: {field} is not given (a number, null or \"same\")")
            ok = False
        else:
            known = len(problems)
            check_price(case_id, f"{where}.{field}", outcome[field], allow_same=True)
            ok = ok and len(problems) == known
    if not ok:
        return False
    for base in SETS:
        exact, has, nots = (set(outcome.get(f"{base}{s}", [])) for s in ("", "_has", "_not"))
        if (has | exact) & nots:
            fail(case_id, f"{where}: {base} keys both required and forbidden: {sorted((has | exact) & nots)}")
            ok = False
        if base in outcome and not has <= exact:
            fail(case_id, f"{where}: {base}_has {sorted(has - exact)} outside the exact {base}")
            ok = False
    inc = set(outcome.get("include", [])) | set(outcome.get("include_has", []))
    exc = set(outcome.get("exclude", [])) | set(outcome.get("exclude_has", []))
    if inc & exc:
        fail(case_id, f"{where}: keys required in both include and exclude: {sorted(inc & exc)}")
        ok = False
    main = {k: v for k, v in outcome.items() if k != "alternatives"}
    if ok and not holds(main, witness(main, before), before):
        fail(case_id, f"{where} cannot be met")
        ok = False
    return ok


def check_case(case: dict, catalog_keys: set[str]) -> None:
    case_id = str(case.get("id", "?"))
    missing, extra = CASE_FIELDS - set(case), set(case) - CASE_FIELDS
    if missing or extra:
        fail(case_id, f"fields missing {sorted(missing)} / unknown {sorted(extra)}")
        return
    category = case["category"]
    if category not in CATEGORIES:
        fail(case_id, f"unknown category {category!r}")
    elif not isinstance(case["id"], str) or case["id"].rsplit("-", 1)[0] not in CATEGORIES[category] \
            or not case["id"].rsplit("-", 1)[-1].isdigit():
        fail(case_id, f"the id should be {' or '.join(CATEGORIES[category])}-<number> for {category}")
    if case["lang"] not in ("ja", "en"):
        fail(case_id, f"lang {case['lang']!r}")
    message = case["message"]
    if not isinstance(message, str) or not message.strip() or len(message) > MAX_TURN_TEXT:
        fail(case_id, f"the message must be 1 to {MAX_TURN_TEXT} characters (one turn)")
    if not isinstance(case["ambiguous"], bool):
        fail(case_id, "ambiguous must be true or false")
    if not isinstance(case["why"], str) or not case["why"].strip():
        fail(case_id, "why must be a sentence")
    history = case["history"]
    if not isinstance(history, list):
        fail(case_id, "history must be a list")
        return
    previous = None
    for i, turn in enumerate(history):
        if not check_turn(case_id, i, turn, previous):
            return
        previous = turn["asked"]
    if case["pending_question"] != previous:
        fail(case_id, f"pending_question {case['pending_question']!r} is not the last question asked ({previous!r})")
    if category == "first_message" and history:
        fail(case_id, "a first message has no history")

    state = case["state"]
    if not isinstance(state, dict) or set(state) != STATE_FIELDS:
        fail(case_id, f"state fields {sorted(state) if isinstance(state, dict) else state!r}")
        return
    try:
        validated = ChatState.model_validate(state).model_dump()
    except Exception as error:  # noqa: BLE001 -- any validation error is a problem of the case
        fail(case_id, f"ChatState rejects the state: {error}")
        return
    for field in sorted(STATE_FIELDS):
        given, kept = state[field], validated[field]
        if not (same_price(given, kept) if field in PRICES else given == kept):
            fail(case_id, f"ChatState changes state.{field}: {given!r} -> {kept!r}")
    if state["turn"] != len(history):
        fail(case_id, f"state.turn is {state['turn']} but there are {len(history)} earlier turns")
    replayed = replay(case_id, history, catalog_keys).model_dump()
    for field in sorted(STATE_FIELDS):
        given, again = state[field], replayed[field]
        if not (same_price(given, again) if field in PRICES else given == again):
            fail(case_id, f"state.{field} is {given!r}, but the history gives {again!r}")

    expect = case["expect"]
    before = conditions(state)
    if not isinstance(expect, dict):
        fail(case_id, "expect must be an object")
        return
    alternatives = expect.get("alternatives", [])
    if not isinstance(alternatives, list):
        fail(case_id, "expect.alternatives must be a list")
        return
    ok = check_outcome(case_id, expect, "expect", True, before)
    for i, alternative in enumerate(alternatives, 1):
        ok = check_outcome(case_id, alternative, f"expect.alternatives[{i}]", False, before) and ok
    if not ok:
        return
    main = outcomes(expect)[0]
    for i, alternative in enumerate(alternatives, 1):
        open_fields = sorted(field for field in set(main) - set(alternative)
                             if not (field.endswith(("_has", "_not")) and field.rsplit("_", 1)[0] in alternative))
        if open_fields:
            fail(case_id, f"expect.alternatives[{i}] does not check {', '.join(open_fields)}, which the expect does")
    normalized = [json.dumps({k: sorted(v) if isinstance(v, list) else v for k, v in sorted(o.items())})
                  for o in outcomes(expect)]
    if len(set(normalized)) != len(normalized):
        fail(case_id, "an outcome is given twice")
    category_rules(case, before)


def mentions(text: str, word: str) -> bool:
    return word in unicodedata.normalize("NFKC", text).lower()


def category_rules(case: dict, before: dict) -> None:
    """Gold sanity: what the category itself says about the outcome (see the module docstring)."""
    case_id, category, expect, state = case["id"], case["category"], case["expect"], case["state"]
    pending = case["pending_question"]
    options = outcomes(expect)
    unchanged = passes(expect, before, before)
    if category in UNCHANGED_PASSES and not unchanged:
        fail(case_id, f"{category}: changing nothing should pass, but the expect asks for a change")
    if category in UNCHANGED_FAILS and unchanged:
        fail(case_id, f"{category}: changing nothing should fail, but the expect accepts it")
    if category == "restatement":
        for n, outcome in enumerate(options):
            lost = [k for k in state["include"] if not requires(outcome, "include", k)] + \
                   [k for k in state["exclude"] if not requires(outcome, "exclude", k)] + \
                   [a for a in state["anchors"] if not requires(outcome, "anchors", a)] + \
                   [p for p in PRICES if not keeps_price(outcome, p, before)]
            if lost:
                fail(case_id, f"restatement: outcome {n} does not keep {lost} from the state")
    if category == "reported_speech":
        for n, outcome in enumerate(options):
            lost = [k for k in state["include"] if not requires(outcome, "include", k)] + \
                   [k for k in state["exclude"] if not requires(outcome, "exclude", k)] + \
                   [a for a in state["anchors"] if not requires(outcome, "anchors", a)]
            if lost:
                fail(case_id, f"reported_speech corrects nothing, but outcome {n} does not keep {lost}")
    tag_question = isinstance(pending, str) and not pending.startswith("price:")
    if category.startswith("free_answer_") and not tag_question:
        fail(case_id, f"{category} answers a pending tag or studio question, but it is {pending!r}")
    if category == "price_answer" and not (isinstance(pending, str) and pending.startswith("price:")):
        fail(case_id, f"price_answer answers a pending price question, but it is {pending!r}")
    if category == "ignores_question" and pending is None:
        fail(case_id, "ignores_question needs a pending question")
    for n, outcome in enumerate(options):
        if tag_question and category == "free_answer_yes" and not requires(outcome, "include", pending):
            fail(case_id, f"free_answer_yes: outcome {n} does not put {pending} in include")
        if tag_question and category == "free_answer_no" and not forbids(outcome, "include", pending):
            fail(case_id, f"free_answer_no: outcome {n} lets {pending} into include")
        if tag_question and category in ("free_answer_either", "ignores_question"):
            for base in ("include", "exclude"):
                if not forbids(outcome, base, pending):
                    fail(case_id, f"{category}: outcome {n} lets the pending {pending} into {base}")
        if category == "ignores_question" and isinstance(pending, str) and pending.startswith("price:"):
            if not all(keeps_price(outcome, p, before) for p in PRICES):
                fail(case_id, f"ignores_question: outcome {n} changes the budget the pending {pending} asks about")
        if mentions(case["message"], "3d") and not mentions(case["message"], "2d"):
            if not forbids(outcome, "exclude", "tag:2d"):
                fail(case_id, f"the message names 3D, not 2D, but outcome {n} lets tag:2d into exclude")
            for base in ("include", "exclude"):
                if not forbids(outcome, base, "tag:3d_vision"):
                    fail(case_id, f"the message names 3D, but outcome {n} lets tag:3d_vision (stereo glasses) "
                                  f"into {base}")


# ---- graph ----

def graph_ids(cases: list[dict]) -> tuple[set[str], set[str], set[str]]:
    """The tag keys, studio keys and appids the cases use."""
    tags, studios, appids = set(), set(), set()

    def add(values):
        for value in values or []:
            if isinstance(value, str) and value.startswith("tag:"):
                tags.add(value)
            elif isinstance(value, str) and value.startswith("studio:"):
                studios.add(value)

    for case in cases:
        for turn in case.get("history") or []:
            if not isinstance(turn, dict):
                continue
            read = turn.get("read") or {}
            add((read.get("include") or []) + (read.get("exclude") or []))
            add([turn.get("asked")] + [(turn.get("button") or {}).get("key")])
            appids.update(str(a) for a in read.get("anchors") or [])
        state = case.get("state") or {}
        add((state.get("include") or []) + (state.get("exclude") or []) + (state.get("tentative") or [])
            + (state.get("asked") or []) + [case.get("pending_question")])
        appids.update(str(a) for a in state.get("anchors") or [])
        expect = case.get("expect") if isinstance(case.get("expect"), dict) else {}
        for outcome in outcomes(expect):
            if not isinstance(outcome, dict):
                continue
            for field in LIST_FIELDS & set(outcome):
                if field.startswith("anchors"):
                    appids.update(str(a) for a in outcome[field] or [])
                else:
                    add(outcome[field])
    return tags, studios, appids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cases", help="the cases file (JSON Lines)")
    parser.add_argument("--min-per-category", type=int, default=4, help="fewest cases a category may have")
    parser.add_argument("--graph", default=os.environ["GRAPH"], help="the graph to check keys against")
    args = parser.parse_args()

    cases = []
    for number, line in enumerate(Path(args.cases).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as error:
            fail(f"line {number}", f"not JSON ({error})")
            continue
        if not isinstance(case, dict):
            fail(f"line {number}", "not a JSON object")
            continue
        cases.append(case)
    for case_id, n in Counter(case.get("id") for case in cases).items():
        if n > 1:
            fail(str(case_id), f"the id is used {n} times")
    prefixes: dict[str, set[str]] = {}
    for case in cases:
        if isinstance(case.get("id"), str):
            prefixes.setdefault(str(case.get("category")), set()).add(case["id"].rsplit("-", 1)[0])
    for category, used in sorted(prefixes.items()):
        if len(used) > 1:
            fail("set", f"{category} uses more than one id prefix: {sorted(used)}")

    reader = GraphReader(args.graph)
    try:
        catalog_keys = set(load_catalog(reader).keys)
        tags, studios, appids = graph_ids(cases)
        known_tags = {"tag:" + row["tag_id"].split(":", 1)[1]
                      for row in reader.query("MATCH (t:Tag) RETURN t.tag_id AS tag_id")}
        known_studios = {"studio:" + row["id"] for row in reader.query(
            "MATCH (s:Studio) WHERE s.studio_id IN $ids RETURN s.studio_id AS id",
            ids=sorted(s.split(":", 1)[1] for s in studios))}
        known_games = {row["appid"]: row["name"] for row in reader.query(
            "MATCH (g:Game) WHERE g.appid IN $ids RETURN g.appid AS appid, g.name AS name", ids=sorted(appids))}
    finally:
        reader.close()
    for key in sorted(tags - known_tags):
        fail("graph", f"tag key {key} does not exist")
    for key in sorted(studios - known_studios):
        fail("graph", f"studio key {key} does not exist")
    for appid in sorted(appids - set(known_games)):
        fail("graph", f"appid {appid} does not exist")

    for case in cases:
        check_case(case, catalog_keys)

    by_category = Counter(case.get("category") for case in cases)
    by_lang = Counter(case.get("lang") for case in cases)
    for category in CATEGORIES:
        if by_category[category] < args.min_per_category:
            fail("set", f"{category} has {by_category[category]} cases (at least {args.min_per_category})")
    unchanged = [case["id"] for case in cases if isinstance(case.get("expect"), dict) and isinstance(
        case.get("state"), dict) and passes(case["expect"], conditions(case["state"]), conditions(case["state"]))]
    total = max(len(cases), 1)
    print(f"{args.cases}: {len(cases)} cases")
    print("by category:", ", ".join(f"{c} {by_category[c]}" for c in CATEGORIES))
    print("by language:", ", ".join(f"{lang} {n} ({n / total:.0%})" for lang, n in sorted(by_lang.items())))
    print("earlier turns:", dict(sorted(Counter(len(case.get("history") or []) for case in cases).items())),
          "  with alternatives:", sum(1 for case in cases if (case.get("expect") or {}).get("alternatives")),
          "  ambiguous:", sum(1 for case in cases if case.get("ambiguous") is True))
    print(f"graph: {len(tags)} tag keys, {len(studios)} studio keys, {len(appids)} appids checked")
    print(f"changing nothing passes {len(unchanged)}/{len(cases)}: {' '.join(unchanged)}")
    if problems:
        print(f"\n{len(problems)} problems:")
        for problem in problems:
            print("  " + problem)
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()

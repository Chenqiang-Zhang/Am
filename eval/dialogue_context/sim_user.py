"""The simulated user of the typed-dialogue evaluation: it types every turn in natural Japanese.

E1 (eval/crs/E1_PLAN.md) answers the system's questions with buttons, the B layer (B_PLAN.md) types only the
first message, and E2 tests single sentences. This user types every turn, so a dialogue measures whether the
system understands what is said to it over several turns: answers that do not name the attribute, wishes said
through a feeling, and the user's own corrections of what the screen shows it understood.

What the user knows, and nothing else:
- its hidden target's A* (eval/crs/simulator.py Target: known, any_rank_tags, price), never the target's title;
- its anchor (the similar layer: a game it names in the opening);
- the phrase bank (phrases_ja.json, format below);
- what the screen shows after each turn: the shown games, the pending question (key, label, kind) and the
  understood conditions (the response's state, with the system's own labels in response.turn.state).
It never sees the parser's internals. Users, targets, A*, opening tags and anchors come from the E1 code on the
DEV split (load_population); every choice is made by SHA-256 of fixed strings that hold the seed, the player, the
turn and the key (as simulator.hash_value), so the same inputs always give the same texts and the same user runs
against any version: its texts change only where the system's own output (its question, its reading) changes.

Turn 1 (both modes): the opening states the two opening tags (simulator.opening_tags) and, in the similar layer,
the anchor's title. A frame is picked by hash among noun frames (the bank's and the B layer's templates of
eval/crs/utterance.py) and clause frames; noun frames take the tags' noun forms (tidy() drops a doubled suffix,
"音ゲーゲーム"), clause frames whole want phrases (direct or indirect, by hash). Intended: both tags included; the
anchor with relation similar.

Later turns:
- button mode (the reference): the true answer Target.answer(key) to the pending question, as the button sends
  it ({"answer": {"key", "answer"}}); no text, no corrections; nothing pending: an empty request (the next list).
- typed mode: first the corrections (below). Then the true answer in words: a tag question gets a generic reply,
  the tag's direct phrase or its indirect phrase, one third each where the lists exist ("either": generic or the
  tag's either phrase); an offer to use the tag in place of words the graph has no tag for ("offer" in the
  response) is agreed to when it is true of the target, and else declined, which says nothing about the tag, or
  answered with what is true of it (offer_reply); a price question the price phrases with {n} (the band in dollars; for $0 a phrase
  without {n} when there is one); a studio question the studio phrases with {name} (the question's label, the
  studio's name from the graph) or a generic reply. With probability EXTRA_SHARE a second wish follows
  (bank "extras"): a want phrase of another whitelisted tag of A* not yet stated, not asked on the screen (the
  questions this user saw, never the state's own "asked") and not already among the shown conditions, which
  joins the intended state. Nothing pending and nothing to correct: a "more" phrase (bank "more", else MORE),
  which may carry the extra wish too. "Free to play" is said as "free" ("タダで遊べるの") only when the target's
  price is 0, and then a max_price of 0 counts as a right reading (Intent.free_reading).
- Corrections (typed mode only): before replying, the user compares the understood conditions with its target
  and what it has said. Misreads that matter to it: a min_price at or above the target's price or a max_price
  below it (any bound it never stated when the price is unknown); an excluded key the target has (in known or
  any_rank_tags); an anchor it never named; an included key the target lacks (in neither) that it never asked
  for. Only the first, in that order (prices and exclusions that rule the target out, then anchors, then
  includes), is corrected per turn, with a correction phrase (rhetorical or explicit by hash) filled with the
  item's label as the screen shows it; with probability FOLLOW_SHARE the answer to the pending question
  follows, otherwise the correction stands alone. An item is corrected at most MAX_TRIES times. The intended
  state drops what was corrected (a wrong exclusion or inclusion, an anchor). A misread max_price is corrected
  by restating the user's own budget when it stated one (a price "yes" phrase with {n}, style "restate"; the
  bank's wrong_max_price phrases all say it never set a budget), and then its max stays required; otherwise by
  a bank phrase, after which its own max (if any) is optional (see Intent).

The text goes through the version's screen (run_dialogue's screen callable) when a question is pending, else
as {"text": text}. A dialogue stops at the first list holding the target, or after MAX_TURNS turns.

After each turn the user also judges the system's understanding (understanding(): the whole state against
everything said so far; reply_verdict(): whether this one message was read right, i.e. no problem the turn
added and none left about what the message spoke about) and, with the graph facts, whether the state rules its
target out (lost()) and which shown games contradict what it said (violations()). Each turn records the screen's
labels (view), so replay() can re-make every message from the recorded responses alone.

Phrase bank (UTF-8 JSON): {"version": 1, "tags": {key: {"label", "noun", "want_direct", "want_indirect",
"avoid_direct", "avoid_indirect", "either"}}, "answers": {"yes", "no", "either"}, "price": {...}, "studio":
{...}, "openings": {"noun_frames": {"none", "similar"}, "clause_frames": {"none", "similar"}}, "extras": [...],
"corrections": {kind: {"rhetorical": [...], "explicit": [...]}}}, optionally "more": [...]. A tag the bank lacks
gets plain phrases from its Japanese name (marked in the dialogue's fallback_tags); check_bank lists the gaps.
"""

import hashlib
import json
import re
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from eval.crs.constraints import GameFacts, check
from eval.crs.simulator import MAX_TURNS, Target, hash_value, is_dev, opening_tags
from eval.crs.utterance import TEMPLATES, clean_title

HERE = Path(__file__).resolve().parent
DEFAULT_BANK = HERE / "phrases_ja.json"
TAG_NAMES_PATH = HERE.parent / "crs" / "tag_names_ja.json"

LAYERS = ("none", "similar")
MODES = ("typed", "button")
EXTRA_SHARE = 0.25  # a typed answer carries a second wish
FOLLOW_SHARE = 0.5  # a correction is followed by the answer to the pending question
MAX_TRIES = 2  # corrections of one item
BANK_ANSWER = {"yes": "yes", "no": "no", "no_preference": "either"}
CORRECTION_KINDS = ("wrong_min_price", "wrong_max_price", "wrong_exclude", "wrong_anchor", "wrong_include")
STYLES = ("rhetorical", "explicit")
# nothing pending and nothing to correct: the user asks for more games
MORE = ("ほかには？", "他のも見たい", "うーん、他にある？", "もうちょっと見せて", "別のやつある？", "次のお願いします")
# used only when the bank lacks a list altogether (each use is recorded as a fallback)
FALLBACK_ANSWERS = {"yes": ("うん",), "no": ("いらない",), "either": ("どっちでもいい",)}
FALLBACK_PRICE = {"yes": ("{n}ドル以下がいい",), "no": ("{n}ドルより高くてもいい",), "either": ("値段は気にしない",)}
FALLBACK_STUDIO = {"yes": ("{name}のゲームがいい",), "no": ("{name}以外がいい",), "either": ("開発元はこだわらない",)}
FALLBACK_EXTRAS = ("、あと{W}",)
FALLBACK_CORRECTIONS = {
    "wrong_exclude": "{x}は避けなくていいです", "wrong_include": "{x}はいらないです",
    "wrong_min_price": "安いのでもいいです", "wrong_max_price": "予算は気にしないで",
    "wrong_anchor": "{name}は関係ないです",
}
SENTENCE_END = tuple("。．.!！?？…~〜♪笑w")
PUNCTUATION = tuple("、，,。．.")
PLACEHOLDER = re.compile(r"\{(a|b|A|B|game|W|n|name|x)\}")
FREE_TO_PLAY = "tag:free_to_play"
# a "free to play" wish in these words also says "free" (price 0): see Intent.free_reading. "基本無料" does not.
FREE_WORDS = re.compile(r"タダ|お金|(?<!基本)無料|0円|課金なし")
# price phrases that open with agreement ("うん、…") answer a question; a restated budget leaves them out
AGREEMENT = re.compile(r"^(うん|はい|そう|ええ)")


# ---- choices by hash ----

def _hash(parts: Iterable[Any]) -> int:
    return hash_value("dlg-sim:" + ":".join(str(part) for part in parts))


def pick(options: Sequence, *parts: Any):
    """One of `options`, by SHA-256 of the parts (as utterance.choose)."""
    if not options:
        raise ValueError(f"nothing to pick from ({':'.join(map(str, parts))})")
    return options[_hash(parts) % len(options)]


def chance(share: float, *parts: Any) -> bool:
    return _hash(parts) < share * 2**256


def fill(template: str, values: dict[str, str]) -> str:
    """The template with its known placeholders filled; unknown ones stay as written."""
    return PLACEHOLDER.sub(lambda match: values.get(match.group(1), match.group(0)), template)


def join(first: str, second: str, *parts: Any) -> str:
    """Two phrases as one message: after a sentence end a space or nothing, else "。", "、" or a space."""
    first = first.rstrip()
    if first.endswith(SENTENCE_END):
        return first + pick(("", " "), "join", *parts) + second
    if first.endswith(PUNCTUATION):
        return first + second
    return first + pick(("。", "、", " "), "join", *parts) + second


def attach(text: str, frame: str, wish: str) -> str:
    """`text` with an extras frame ("、あと{W}") filled with `wish`."""
    tail = fill(frame, {"W": wish})
    if tail.startswith(PUNCTUATION) and text.rstrip().endswith(SENTENCE_END + PUNCTUATION):
        text = text.rstrip()
        return text + ("" if text.endswith(PUNCTUATION) else " ") + tail[1:].lstrip()
    return text + tail


def fitting_nouns(nouns: Sequence[str], frame: str, slot: str) -> list[str]:
    """The noun forms that read naturally in the slot: none ending in "ゲーム" or "ゲー" before "ゲーム" / "のゲーム"
    ("ホラーゲームのゲーム", "音ゲーゲーム"), none ending in "系" before "系"; all of them if none fit (tidy() then
    drops the doubled suffix)."""
    after = frame.split(slot, 1)[1] if slot in frame else ""

    def clashes(noun: str) -> bool:
        return (after.startswith(("ゲーム", "のゲーム")) and noun.endswith(("ゲーム", "ゲー"))
                or after.startswith("系") and noun.endswith("系"))

    return [noun for noun in nouns if not clashes(noun)] or list(nouns)


DOUBLED_GAME = re.compile(r"(ゲーム|ゲー)(の)?ゲーム")


def tidy(text: str) -> str:
    """A filled noun frame without a doubled suffix: "勉強系系で" -> "勉強系で", "格ゲーのゲーム" -> "格ゲー" (for a tag
    whose noun forms all end in the suffix the frame adds)."""
    return DOUBLED_GAME.sub(r"\1", text).replace("系系", "系")


def kind_of(key: str) -> str:
    return key.split(":", 1)[0]


def value_of(key: str) -> str:
    return key.split(":", 1)[1] if ":" in key else key


def money(value: float) -> str:
    return f"{float(value):g}"


# ---- the phrase bank ----

def load_tag_names(path: Path = TAG_NAMES_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    return {key: names.get("ja") or names.get("en") or "" for key, names in
            json.loads(path.read_text("utf-8")).items()}


class Bank:
    """The phrase bank, with plain phrases for what it lacks (each use is recorded by the user)."""

    def __init__(self, data: dict, path: str = "", sha256: str = "") -> None:
        self.data = data
        self.path = path
        self.sha256 = sha256 or hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.tags: dict[str, dict] = data.get("tags") or {}
        self.answers: dict[str, list[str]] = data.get("answers") or {}
        self.price: dict[str, list[str]] = data.get("price") or {}
        self.studio: dict[str, list[str]] = data.get("studio") or {}
        self.openings: dict[str, dict] = data.get("openings") or {}
        self.extras: list[str] = list(data.get("extras") or [])
        self.corrections: dict[str, dict] = data.get("corrections") or {}
        self.more: list[str] = list(data.get("more") or MORE)
        self.tag_names = load_tag_names()

    @classmethod
    def load(cls, path: str | Path) -> "Bank":
        raw = Path(path).read_bytes()
        return cls(json.loads(raw.decode("utf-8")), str(path), hashlib.sha256(raw).hexdigest())

    def label(self, key: str) -> str:
        entry = self.tags.get(key) or {}
        return entry.get("label") or self.tag_names.get(key) or value_of(key).replace("_", " ")

    def tag(self, key: str) -> tuple[dict, bool]:
        """The tag's entry and whether it is a fallback (the bank has no entry, or one without nouns or wants)."""
        entry = self.tags.get(key)
        if entry and entry.get("noun") and entry.get("want_direct"):
            return entry, False
        label = self.label(key)
        made = {"label": label, "noun": [label, f"{label}系"], "want_direct": [f"{label}がいい", f"{label}のゲームがいい"],
                "want_indirect": [], "avoid_direct": [f"{label}はいらない", f"{label}は無しで"], "avoid_indirect": [],
                "either": [f"{label}はどっちでもいい"]}
        return {**made, **{k: v for k, v in (entry or {}).items() if v}}, True

    def frames(self, group: str, relation: str) -> list[str]:
        return list((self.openings.get(group) or {}).get(relation) or [])


def check_bank(bank: Bank, whitelist: Iterable[str]) -> list[str]:
    """What the bank lacks against the format's rules (warnings; a run goes on with fallbacks)."""
    problems = []
    if bank.data.get("version") != 1:
        problems.append(f"version is {bank.data.get('version')!r}, not 1")
    tags = [key for key in whitelist if kind_of(key) == "tag"]
    missing = [key for key in tags if key not in bank.tags]
    if missing:
        problems.append(f"{len(missing)} whitelisted tags have no entry: {', '.join(missing[:12])}"
                        + (" ..." if len(missing) > 12 else ""))
    for key, entry in bank.tags.items():
        for name, least in (("noun", 2), ("want_direct", 2), ("avoid_direct", 2), ("either", 1)):
            if len(entry.get(name) or []) < least:
                problems.append(f"{key}: {name} has {len(entry.get(name) or [])} phrases (needs {least})")
    for group in ("answers", "price", "studio"):
        for answer in ("yes", "no", "either"):
            count = len((bank.data.get(group) or {}).get(answer) or [])
            if count < 12:
                problems.append(f"{group}.{answer} has {count} phrases (needs 12)")
    for kind in CORRECTION_KINDS:
        for style in STYLES:
            count = len((bank.corrections.get(kind) or {}).get(style) or [])
            if count < 6:
                problems.append(f"corrections.{kind}.{style} has {count} phrases (needs 6)")
    for group, slots in (("noun_frames", ("{a}", "{b}")), ("clause_frames", ("{A}",))):
        for relation in LAYERS:
            frames = bank.frames(group, relation)
            usable = [f for f in frames if all(s in f for s in slots) and (("{game}" in f) == (relation == "similar"))]
            if len(usable) < len(frames):
                problems.append(f"openings.{group}.{relation}: {len(frames) - len(usable)} frames lack a slot or "
                                f"misplace {{game}}")
    if not bank.extras:
        problems.append("extras is empty")
    return problems


# ---- the user ----

@dataclass(frozen=True)
class UserProfile:
    """One DEV user of E1: the target as the user knows it, and the anchor of the layer."""

    player_id: str
    target: Target
    title: str = ""  # the target's title, for transcripts only: the user never says it
    anchor: str | None = None  # appid of the anchor named in the opening (similar layer)
    anchor_title: str | None = None
    relation: str | None = None


@dataclass
class Intent:
    """What the user has said so far, item by item.

    stance: "include" / "exclude" (a wish or an answer yes / no), "neutral" (said it does not care), and after a
    correction of a key it had no stance on, "not_exclude" (a wrong exclusion it took back: being included is
    fine) or "not_include" (a wrong inclusion: being excluded is fine). Prices: the bounds it stated, as the
    buttons put them (an answer yes to band N gives max_price N, no gives min_price N). A min_price is optional:
    "no" to "N or less?" says the user would pay more, not that it refuses cheap games, so a state without it is
    right too. A max_price is required. A user that stated one corrects a misread max by restating it, and it
    stays required; a user that stated none says it set no budget (max_loose, set only when no {n} phrase is
    there to restate with, for a stated max): then a state without a max is as right as one with the user's own
    (only a misread max is corrected, never the user's own bound, which is at or above the target's price, while
    a misread one is below it).
    free_reading: "free to play" said in words that also mean "free" (FREE_WORDS: "タダで遊べる", "お金かけずに"): a
    max_price of 0 is then as right a reading as the tag, so max_price 0 is accepted and stands in for the tag.
    anchors: the games it named, with their relation; not_anchors: anchors it said it never meant.
    """

    stance: dict[str, str] = field(default_factory=dict)
    max_price: float | None = None
    min_price: float | None = None
    max_loose: bool = False
    free_reading: bool = False
    anchors: list[str] = field(default_factory=list)
    relation: str | None = None
    not_anchors: list[str] = field(default_factory=list)

    def declined(self) -> set[str]:
        return {key for key, stance in self.stance.items() if stance == "exclude"}

    def snapshot(self) -> dict:
        by = {name: [key for key, stance in self.stance.items() if stance == name]
              for name in ("include", "exclude", "neutral", "not_include", "not_exclude")}
        return {**by, "anchors": list(self.anchors), "relation": self.relation, "not_anchors": list(self.not_anchors),
                "max_price": self.max_price, "min_price": self.min_price, "max_price_optional": self.max_loose,
                "free_reading": self.free_reading}


@dataclass(frozen=True)
class Misread:
    kind: str  # one of CORRECTION_KINDS
    item: str  # what MAX_TRIES counts: "min_price", "max_price", "exclude:<key>", "anchor:<appid>", "include:<key>"
    key: str | None
    label: str
    value: float | None = None


@dataclass
class Message:
    text: str | None = None  # typed text (None: a button, or nothing)
    button: dict | None = None  # {"key", "answer"} in button mode
    parts: dict = field(default_factory=dict)  # what went into it, for the transcript


def state_of(response: dict | None) -> dict:
    return (response or {}).get("state") or {}


def question_of(response: dict | None) -> dict | None:
    """The pending question as the screen shows it: {"key", "label", "kind"} (a bare key is accepted too), with "offer"
    when it offers the tag in place of words the graph has no tag for."""
    turn = (response or {}).get("turn") or {}
    question = turn.get("question")
    if isinstance(question, str):
        return {"key": question, "label": value_of(question), "kind": kind_of(question)}
    if isinstance(question, dict) and question.get("key"):
        return {"key": question["key"], "label": question.get("label") or value_of(question["key"]),
                "kind": question.get("kind") or kind_of(question["key"]),
                **({"offer": turn["offer"]} if turn.get("offer") else {})}
    return None


def offer_reply(offer: dict, answer: str) -> str:
    """The button's answer to an offer ("only the games with it?" / "without it?"), from the true answer about its
    tag: yes when what it would do with the tag is true of the target, else no."""
    return "yes" if answer == {"include": "yes", "exclude": "no"}[offer["side"]] else "no"


def shown_of(response: dict | None) -> list[str]:
    candidates = ((response or {}).get("turn") or {}).get("candidates") or []
    return [str(c.get("appid") if isinstance(c, dict) else c) for c in candidates]


class SimulatedUser:
    """One dialogue's user: its intended state, the corrections it has made, and what it types next."""

    def __init__(self, profile: UserProfile, seed: int, mode: str, bank: Bank, whitelist: Sequence[str],
                 layer: str = "none") -> None:
        if mode not in MODES:
            raise ValueError(f"mode {mode!r}")
        if layer not in LAYERS:
            raise ValueError(f"layer {layer!r}")
        if layer == "similar" and profile.anchor is None:
            raise ValueError(f"{profile.player_id} has no anchor for the similar layer")
        self.profile = profile
        self.target = profile.target
        self.seed = seed
        self.mode = mode
        self.layer = layer
        self.bank = bank
        self.whitelist = tuple(whitelist)
        self.opening_keys = opening_tags(self.target, self.whitelist, seed)
        if len(self.opening_keys) < 2:
            raise ValueError(f"{profile.player_id} has fewer than 2 whitelisted tags")
        self.intent = Intent()
        self.tries: dict[str, int] = {}
        self.ever_right: set[str] = set()  # intended items the state has held since they were said
        self.fallbacks: set[str] = set()
        self.seen_questions: set[str] = set()  # the questions the screen has put to it (never the state's "asked")

    # -- hashing with the dialogue's identity --

    def _pick(self, options: Sequence, turn: int, purpose: str, key: str = ""):
        return pick(options, purpose, self.seed, self.profile.player_id, turn, key)

    def _chance(self, share: float, turn: int, purpose: str, key: str = "") -> bool:
        return chance(share, purpose, self.seed, self.profile.player_id, turn, key)

    def _entry(self, key: str) -> dict:
        entry, fallback = self.bank.tag(key)
        if fallback:
            self.fallbacks.add(key)
        return entry

    def _list(self, lists: dict, name: str, fallback: Sequence[str], what: str) -> list[str]:
        options = list(lists.get(name) or [])
        if not options:
            self.fallbacks.add(what)
            options = list(fallback)
        return options

    def want_phrase(self, turn: int, key: str, purpose: str) -> tuple[str, str]:
        """A whole want phrase of the tag, direct or indirect (indirect only where the bank has some)."""
        entry = self._entry(key)
        forms = [(form, self.true_of_target(key, entry.get(name)))
                 for form, name in (("direct", "want_direct"), ("indirect", "want_indirect"))]
        forms = [(form, options) for form, options in forms if options] or [("direct", entry["want_direct"])]
        form, options = self._pick(forms, turn, purpose + "-form", key)
        phrase = self._pick(options, turn, purpose, key)
        self.note_free(key, phrase)
        return phrase, form

    def true_of_target(self, key: str, options: Sequence[str] | None) -> list[str]:
        """The want phrases the target bears out: "free to play" said as "free" ("タダで遊べるの") only for a target
        whose price is 0 (a sixth of the free-to-play games in the graph have a price or none recorded)."""
        options = list(options or [])
        if key == FREE_TO_PLAY and self.target.price != 0:
            options = [phrase for phrase in options if not FREE_WORDS.search(phrase)]
        return options

    def note_free(self, key: str, phrase: str) -> None:
        """A "free to play" wish worded as "free" also licenses max_price 0 (Intent.free_reading)."""
        if key == FREE_TO_PLAY and FREE_WORDS.search(phrase):
            self.intent.free_reading = True

    # -- turn 1 --

    def opening(self) -> Message:
        a_key, b_key = self.opening_keys[:2]
        similar = self.layer == "similar"
        relation = "similar" if similar else "none"

        def fits(frame: str, slots: tuple[str, ...]) -> bool:
            return all(slot in frame for slot in slots) and ("{game}" in frame) == similar

        nouns = [f for f in self.bank.frames("noun_frames", relation) + list(TEMPLATES["similar" if similar else None])
                 if fits(f, ("{a}", "{b}"))]
        clauses = [f for f in self.bank.frames("clause_frames", relation) if fits(f, ("{A}",))]
        kind = self._pick(["noun", "clause"] if clauses else ["noun"], 1, "open-kind")
        values = {"game": clean_title(self.profile.anchor_title or "")}
        detail: dict = {"kind": kind, "tags": [a_key, b_key]}
        if kind == "noun":
            frame = self._pick(nouns, 1, "open-frame")
            values["a"] = self._pick(fitting_nouns(self._entry(a_key)["noun"], frame, "{a}"), 1, "open-noun", a_key)
            values["b"] = self._pick(fitting_nouns(self._entry(b_key)["noun"], frame, "{b}"), 1, "open-noun", b_key)
            text = tidy(fill(frame, {**values, "game": "{game}"})).replace("{game}", values["game"])
        else:
            frame = self._pick(clauses, 1, "open-frame")
            values["A"], form_a = self.want_phrase(1, a_key, "open-want")
            values["B"], form_b = self.want_phrase(1, b_key, "open-want")
            detail["forms"] = [form_a, form_b]
            text = fill(frame, values)
            if "{B}" not in frame:  # a frame with one clause: the second wish follows as an extra
                extra = self._pick(self.bank.extras or list(FALLBACK_EXTRAS), 1, "open-extra")
                text = attach(text, extra, values["B"])
        detail["frame"] = frame
        self.intent.stance[a_key] = "include"
        self.intent.stance[b_key] = "include"
        if similar:
            self.intent.anchors = [self.profile.anchor]
            self.intent.relation = "similar"
            detail["anchor"] = self.profile.anchor
        return Message(text=text, parts={"opening": detail})

    # -- later turns --

    def reply(self, turn: int, response: dict) -> Message:
        question = question_of(response)
        state = state_of(response)
        if question is not None:
            self.seen_questions.add(question["key"])
        if self.mode == "button":
            if question is None:
                return Message(parts={"nothing": True})
            answer = self.target.answer(question["key"])
            if question.get("offer"):
                reply = offer_reply(question["offer"], answer)
                self.learn(question["key"], answer if reply == "yes" else "no_preference")
                return Message(button={"key": question["key"], "answer": reply},
                               parts={"answer": {"key": question["key"], "answer": answer, "form": "button",
                                                 "offer": reply}})
            self.learn(question["key"], answer)
            return Message(button={"key": question["key"], "answer": answer},
                           parts={"answer": {"key": question["key"], "answer": answer, "form": "button"}})
        parts: dict = {}
        misread = next(iter(self.misreads(response)), None)
        if misread is not None:
            correction = self.correct(turn, misread, parts)
            if question is not None and self._chance(FOLLOW_SHARE, turn, "follow"):
                text = join(correction, self.answer_text(turn, question, state, parts), turn, self.seed,
                            self.profile.player_id)
            else:
                text = correction
        elif question is not None:
            text = self.answer_text(turn, question, state, parts)
        else:
            phrase = self._pick(self.bank.more, turn, "more")
            parts["more"] = phrase
            text = self.with_extra(turn, phrase, state, None, parts)
        return Message(text=text, parts=parts)

    def learn(self, key: str, answer: str) -> None:
        """The answer joins the intended state as the button would put it."""
        if kind_of(key) == "price":
            band = float(value_of(key))
            if answer == "yes":
                self.intent.max_price = band if self.intent.max_price is None else min(self.intent.max_price, band)
                self.intent.max_loose = False  # stated again
            elif answer == "no":
                self.intent.min_price = band if self.intent.min_price is None else max(self.intent.min_price, band)
            return
        self.intent.stance[key] = {"yes": "include", "no": "exclude"}.get(answer, "neutral")

    def answer_text(self, turn: int, question: dict, state: dict, parts: dict) -> str:
        key = question["key"]
        kind = kind_of(key)
        answer = self.target.answer(key)
        said = BANK_ANSWER[answer]
        if kind == "price":
            band = float(value_of(key))
            options = self._list(self.bank.price, said, FALLBACK_PRICE[said], f"price.{said}")
            if band == 0:  # "$0" is "free": "0ドル以下" is not how anyone says it
                options = [p for p in options if "{n}" not in p] or options
            form, template = "price", self._pick(options, turn, "price", key)
            phrase = fill(template, {"n": money(band)})
        elif kind == "studio":
            forms = [("studio", self._list(self.bank.studio, said, FALLBACK_STUDIO[said], f"studio.{said}")),
                     ("generic", self._list(self.bank.answers, said, FALLBACK_ANSWERS[said], f"answers.{said}"))]
            form, options = self._pick(forms, turn, "answer-form", key)
            template = self._pick(options, turn, "answer", key)
            phrase = fill(template, {"name": question.get("label") or value_of(key)})
        else:
            entry = self._entry(key)
            generic = self._list(self.bank.answers, said, FALLBACK_ANSWERS[said], f"answers.{said}")
            if answer == "yes":
                forms = [("generic", generic), ("direct", self.true_of_target(key, entry.get("want_direct"))),
                         ("indirect", self.true_of_target(key, entry.get("want_indirect")))]
            elif answer == "no":
                forms = [("generic", generic), ("direct", entry.get("avoid_direct")),
                         ("indirect", entry.get("avoid_indirect"))]
            else:
                forms = [("generic", generic), ("either", entry.get("either"))]
            if question.get("offer"):  # "without it?" is agreed to in the words of a yes, though the tag is not wanted
                offered = offer_reply(question["offer"], answer)
                if (offered == "yes") != (answer == "yes"):
                    forms[0] = ("generic", self._list(self.bank.answers, BANK_ANSWER[offered],
                                                      FALLBACK_ANSWERS[BANK_ANSWER[offered]], f"answers.{offered}"))
            forms = [(form, options) for form, options in forms if options]
            form, options = self._pick(forms, turn, "answer-form", key)
            template = self._pick(options, turn, "answer", key)
            phrase = fill(template, {"x": question.get("label") or self.bank.label(key)})
            if answer == "yes":
                self.note_free(key, phrase)
        parts["answer"] = {"key": key, "answer": answer, "form": form, "phrase": phrase}
        if question.get("offer"):
            parts["answer"]["offer"] = offer_reply(question["offer"], answer)
            if form == "generic" and parts["answer"]["offer"] == "no":
                answer = "no_preference"  # a declined offer leaves the tag out of the conditions
        self.learn(key, answer)
        return self.with_extra(turn, phrase, state, key, parts)

    def with_extra(self, turn: int, text: str, state: dict, question_key: str | None, parts: dict) -> str:
        """`text`, with probability EXTRA_SHARE followed by a wish for another whitelisted tag of A* that the user
        has not stated, the screen has not asked about (questions it saw, not the state's "asked", which a version
        may fill otherwise) and the screen does not already show among the conditions."""
        if not self._chance(EXTRA_SHARE, turn, "extra"):
            return text
        asked = self.seen_questions | ({question_key} if question_key else set())
        shown = set(state.get("include") or []) | set(state.get("exclude") or [])
        candidates = [key for key in self.whitelist if kind_of(key) == "tag" and key in self.target.known
                      and key not in self.intent.stance and key not in asked and key not in shown]
        if not candidates:
            return text
        key = self._pick(candidates, turn, "extra-key")
        wish, form = self.want_phrase(turn, key, "extra-want")
        frame = self._pick(self.bank.extras or list(FALLBACK_EXTRAS), turn, "extra-frame")
        self.intent.stance[key] = "include"
        parts["extra"] = {"key": key, "form": form, "phrase": wish}
        return attach(text, frame, wish)

    # -- corrections --

    def label(self, key: str, response: dict) -> str:
        """The key's label as the screen shows it (the response's state view, or its question), else the bank's."""
        view = ((response or {}).get("turn") or {}).get("state") or {}
        for item in (view.get("include") or []) + (view.get("exclude") or []):
            if isinstance(item, dict) and item.get("key") == key and item.get("label"):
                return item["label"]
        question = question_of(response)
        if question and question["key"] == key:
            return question["label"]
        return self.bank.label(key)

    def game_name(self, appid: str, response: dict) -> str:
        view = ((response or {}).get("turn") or {}).get("state") or {}
        for item in view.get("anchors") or []:
            if isinstance(item, dict) and str(item.get("appid")) == appid and item.get("name"):
                return clean_title(item["name"])
        return appid

    def misreads(self, response: dict) -> list[Misread]:
        """The misreads that matter to this user, in the order it corrects them, less the items it gave up on."""
        state, target = state_of(response), self.target
        found: list[Misread] = []
        low, high = state.get("min_price"), state.get("max_price")
        if low is not None and (target.price is not None and low >= target.price
                                or target.price is None and self.intent.min_price is None):
            found.append(Misread("wrong_min_price", "min_price", None, f"${money(low)}", float(low)))
        if high is not None and (target.price is not None and high < target.price
                                 or target.price is None and self.intent.max_price is None):
            found.append(Misread("wrong_max_price", "max_price", None, f"${money(high)}", float(high)))
        excluded = [key for key in state.get("exclude") or [] if key in target.known or key in target.any_rank_tags]
        excluded.sort(key=lambda key: key not in target.known)  # those that rule the target out first
        found += [Misread("wrong_exclude", f"exclude:{key}", key, self.label(key, response)) for key in excluded]
        found += [Misread("wrong_anchor", f"anchor:{appid}", str(appid), self.game_name(str(appid), response))
                  for appid in state.get("anchors") or [] if str(appid) not in self.intent.anchors]
        found += [Misread("wrong_include", f"include:{key}", key, self.label(key, response))
                  for key in state.get("include") or []
                  if key not in target.known and key not in target.any_rank_tags
                  and self.intent.stance.get(key) != "include"]
        return [misread for misread in found if self.tries.get(misread.item, 0) < MAX_TRIES]

    def restated_budget(self, turn: int) -> str | None:
        """The user's own budget said again (a price "yes" phrase with {n}, not one opening with "うん"), for a
        misread max_price below the target's price when the user had stated a max itself: the bank's wrong_max_price
        phrases all say it never set a budget ("予算の話はしてないけど"), which it did."""
        if self.intent.max_price is None or self.intent.max_loose:
            return None
        options = [p for p in self.bank.price.get("yes") or [] if "{n}" in p and not AGREEMENT.match(p)]
        if not options:
            return None
        return fill(self._pick(options, turn, "restate", "max_price"), {"n": money(self.intent.max_price)})

    def correct(self, turn: int, misread: Misread, parts: dict) -> str:
        styles = self.bank.corrections.get(misread.kind) or {}
        available = [style for style in STYLES if styles.get(style)]
        restated = self.restated_budget(turn) if misread.kind == "wrong_max_price" else None
        if restated is not None:
            style, text = "restate", restated
        else:
            if available:
                style = self._pick(available, turn, "correction-style", misread.item)
                template = self._pick(styles[style], turn, "correction", misread.item)
            else:
                self.fallbacks.add(f"corrections.{misread.kind}")
                style, template = "explicit", FALLBACK_CORRECTIONS[misread.kind]
            values = {"x": misread.label, "name": misread.label}
            if misread.value is not None:
                values["n"] = money(misread.value)
            text = fill(template, values)
        self.tries[misread.item] = self.tries.get(misread.item, 0) + 1
        if misread.kind == "wrong_exclude" and misread.key not in self.intent.stance:
            self.intent.stance[misread.key] = "not_exclude"
        elif misread.kind == "wrong_include" and misread.key not in self.intent.stance:
            self.intent.stance[misread.key] = "not_include"
        elif misread.kind == "wrong_max_price" and restated is None:
            self.intent.max_loose = True  # "no cap" and its own earlier bound are both right now
        elif misread.kind == "wrong_anchor" and misread.key not in self.intent.not_anchors:
            self.intent.not_anchors.append(misread.key)
        parts["correction"] = {"kind": misread.kind, "item": misread.item, "label": misread.label, "style": style,
                               "try": self.tries[misread.item], "phrase": text}
        return text

    # -- judging the turn --

    def judge(self, response: dict) -> dict:
        state = state_of(response)
        verdict = understanding(state, self.intent, self.ever_right)
        include, exclude = set(state.get("include") or []), set(state.get("exclude") or [])
        if free_read_as_zero(state, self.intent):
            include.add(FREE_TO_PLAY)
        for key, stance in self.intent.stance.items():
            if stance == "include" and key in include or stance == "exclude" and key in exclude:
                self.ever_right.add(key)
        anchors = {str(appid) for appid in state.get("anchors") or []}
        self.ever_right |= {f"anchor:{appid}" for appid in self.intent.anchors if appid in anchors}
        return verdict


def understanding(state: dict, intent: Intent, ever_right: set[str] | frozenset = frozenset()) -> dict:
    """Whether the state holds what the user said, item by item.

    missed: an included or excluded key, or a named anchor, the state does not hold and never held since it was
    said; wrong_drop: the same, but the state held it at an earlier turn; wrong_add: a key or anchor the user never
    asked for, a key on the opposite side of what was said ("include:k" for a key said to be excluded), a key said
    to be neutral that is in include or exclude, a corrected item still there, or another relation to the named
    anchor; price: max_price or min_price differing from the stated bound (missing where required, unstated, or
    another value; see Intent for the optional ones). With Intent.free_reading, max_price 0 is right and stands in
    for an unheld "free to play".
    ok when all four are empty.
    """
    include, exclude = list(state.get("include") or []), list(state.get("exclude") or [])
    anchors = [str(appid) for appid in state.get("anchors") or []]
    missed: list[str] = []
    wrong_add: list[str] = []
    wrong_drop: list[str] = []
    price: list[str] = []
    free_zero = free_read_as_zero(state, intent)
    for key, stance in intent.stance.items():
        side = "include" if key in include else "exclude" if key in exclude else None
        if stance in ("include", "exclude"):
            if side == stance or key == FREE_TO_PLAY and stance == "include" and side is None and free_zero:
                continue
            if side is not None:
                wrong_add.append(f"{side}:{key}")
            elif key in ever_right:
                wrong_drop.append(f"{stance}:{key}")
            else:
                missed.append(f"{stance}:{key}")
        elif stance == "neutral" and side is not None or stance == "not_include" and side == "include" \
                or stance == "not_exclude" and side == "exclude":
            wrong_add.append(f"{side}:{key}")
    wrong_add += [f"include:{key}" for key in include if key not in intent.stance]
    wrong_add += [f"exclude:{key}" for key in exclude if key not in intent.stance]
    for appid in intent.anchors:
        if appid not in anchors:
            (wrong_drop if f"anchor:{appid}" in ever_right else missed).append(f"anchor:{appid}")
    wrong_add += [f"anchor:{appid}" for appid in anchors if appid not in intent.anchors]
    if intent.relation and any(appid in anchors for appid in intent.anchors) and state.get("relation") != intent.relation:
        wrong_add.append(f"relation:{state.get('relation')}")
    for bound in ("max_price", "min_price"):
        wanted, got = getattr(intent, bound), state.get(bound)
        optional = bound == "min_price" or intent.max_loose
        if bound == "max_price" and free_zero:
            continue  # "タダで遊べるの" read as "free": right whatever budget was stated (0 is within it)
        if got is None:
            if wanted is not None and not optional:
                price.append(f"{bound}:missed:{money(wanted)}")
        elif wanted is None:
            price.append(f"{bound}:unstated:{money(got)}")
        elif abs(float(got) - wanted) > 1e-9:
            price.append(f"{bound}:{money(got)}_not_{money(wanted)}")
    return {"ok": not (missed or wrong_add or wrong_drop or price), "missed": missed, "wrong_add": wrong_add,
            "wrong_drop": wrong_drop, "price": price}


def free_read_as_zero(state: dict, intent: Intent) -> bool:
    """The user said "free to play" as "free" and the state reads it as a max_price of 0 (Intent.free_reading)."""
    return intent.free_reading and state.get("max_price") is not None and float(state["max_price"]) == 0


def lost(target: GameFacts | None, state: dict) -> dict | None:
    """Whether the state rules the target out by an exclusion or a price bound (constraints.check)."""
    if target is None:
        return None
    result = check(target, SimpleNamespace(include=list(state.get("include") or []),
                                           exclude=list(state.get("exclude") or []),
                                           max_price=state.get("max_price"), min_price=state.get("min_price")))
    return {"lost": not (result.exclude and result.budget), "exclude": not result.exclude, "budget": not result.budget}


def violations(shown: Iterable[str], facts: dict[str, GameFacts], intent: Intent) -> list[dict]:
    """Shown games that contradict what the user said: one with a key it declined (a counted tag or a developer,
    as constraints.check counts them), or a price above the max_price it requires (an unknown price is above)."""
    declined = intent.declined()
    found = []
    for appid in shown:
        game = facts.get(appid)
        if game is None:
            continue
        keys = sorted(declined & game.keys)
        bounds = []
        if intent.max_price is not None and not intent.max_loose and (game.price is None or game.price > intent.max_price):
            bounds.append("max_price")  # a min_price is never a refusal of cheap games (see Intent)
        if keys or bounds:
            found.append({"appid": appid, "keys": keys, "bounds": bounds, "price": game.price})
    return found


RECORDED_STATE = ("include", "exclude", "anchors", "relation", "max_price", "min_price", "tentative",
                  "tentative_relation", "asked")

TurnFn = Callable[[dict | None, dict], dict]  # (state the browser sends back, request fields) -> response
ScreenFn = Callable[[str, dict], tuple[dict, dict | None]]  # (typed text, pending question) -> (fields, info)


def problems_of(verdict: dict) -> set[str]:
    return {item for name in ("missed", "wrong_add", "wrong_drop", "price") for item in verdict.get(name) or []}


def addressed_items(parts: dict) -> set[str]:
    """What a message spoke about: the answered key ("price" for a price band), the extra wish's key, the corrected
    item ("price" for a price bound, the key of an exclusion or inclusion, "anchor:<appid>")."""
    found = set()
    for name in ("answer", "extra"):
        key = (parts.get(name) or {}).get("key")
        if key:
            found.add("price" if kind_of(key) == "price" else key)
    item = (parts.get("correction") or {}).get("item")
    if item:
        found.add("price" if item in ("min_price", "max_price") else item if item.startswith("anchor:")
                  else item.split(":", 1)[1])
    return found


def concerns(problem: str, addressed: set[str]) -> bool:
    if problem.startswith(("max_price", "min_price")):
        return "price" in addressed
    if problem.startswith("anchor:"):
        return problem in addressed
    if problem.startswith("relation:"):
        return any(item.startswith("anchor:") for item in addressed)
    return problem.split(":", 1)[1] in addressed


def reply_verdict(verdict: dict, before: set[str], parts: dict) -> dict:
    """Whether the system read this one message right: no problem the turn added (not there after the previous
    turn), and none about what the message spoke about (addressed_items), even if it was there before (a
    correction or an answer that did not take). Problems carried over from earlier turns and not spoken about do
    not count against the reply, unlike in understanding()."""
    now = problems_of(verdict)
    addressed = addressed_items(parts)
    errors = sorted(p for p in now if p not in before or concerns(p, addressed))
    return {"ok": not errors, "errors": errors}


def view_of(response: dict | None) -> dict:
    """The labels the screen shows for the conditions (recorded so that a dialogue can be replayed)."""
    view = ((response or {}).get("turn") or {}).get("state") or {}
    labels = {item["key"]: item.get("label") for item in (view.get("include") or []) + (view.get("exclude") or [])
              if isinstance(item, dict) and item.get("key")}
    names = {str(item["appid"]): item.get("name") for item in view.get("anchors") or []
             if isinstance(item, dict) and item.get("appid")}
    return {"labels": labels, "anchor_names": names}


def rebuilt_response(entry: dict) -> dict:
    """A recorded turn as the response the user read: state, question, shown games and the conditions' labels."""
    view = entry.get("view") or {}
    labels, names = view.get("labels") or {}, view.get("anchor_names") or {}
    state = dict(entry.get("state") or {})
    return {"state": state, "turn": {
        "question": entry.get("question"), "offer": (entry.get("question") or {}).get("offer"), "candidates": [{"appid": appid} for appid in entry.get("shown") or []],
        "state": {"include": [{"key": key, "label": labels.get(key)} for key in state.get("include") or []],
                  "exclude": [{"key": key, "label": labels.get(key)} for key in state.get("exclude") or []],
                  "anchors": [{"appid": appid, "name": names.get(str(appid))} for appid in state.get("anchors") or []]}}}


def replay(record: dict, profile: UserProfile, bank: Bank, whitelist: Sequence[str]) -> list[str]:
    """Re-make the user's messages from the record's responses alone, and list the turns where one differs from the
    recorded message (empty: the user's side is a function of what the screen showed, with no other input)."""
    user = SimulatedUser(profile, record["seed"], record["mode"], bank, whitelist, record["layer"])
    differ = []
    response = None
    for entry in record["turns"]:
        message = user.opening() if entry["turn"] == 1 else user.reply(entry["turn"], response)
        recorded_button = (entry.get("fields") or {}).get("answer") if entry.get("via") == "button" else None
        if message.text != entry.get("text") or message.button != recorded_button:
            differ.append(f"turn {entry['turn']}: {message.text or message.button!r} != "
                          f"{entry.get('text') or recorded_button!r}")
        if "state" not in entry:
            break
        response = rebuilt_response(entry)
        user.judge(response)
    return differ


def run_dialogue(profile: UserProfile, seed: int, mode: str, layer: str, bank: Bank, whitelist: Sequence[str],
                 turn_fn: TurnFn, screen_fn: ScreenFn, facts: dict[str, GameFacts] | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> dict:
    """One dialogue of up to MAX_TURNS turns; stops at the first list holding the target. An exception ends the
    dialogue and is recorded in it (record["error"]), never raised."""
    user = SimulatedUser(profile, seed, mode, bank, whitelist, layer)
    record: dict = {
        "player": profile.player_id, "target": profile.target.appid, "target_title": profile.title,
        "target_price": profile.target.price, "layer": layer, "seed": seed, "mode": mode,
        "opening_tags": list(user.opening_keys[:2]), "anchor": user.profile.anchor if layer == "similar" else None,
        "anchor_title": user.profile.anchor_title if layer == "similar" else None,
        "turns": [], "success_turn": None, "success_rank": None, "error": None, "fallbacks": [],
    }
    target_facts = (facts or {}).get(profile.target.appid)
    state: dict | None = None
    response: dict | None = None
    before: set[str] = set()  # the problems after the previous turn (reply_verdict)
    for turn in range(1, MAX_TURNS + 1):
        entry: dict = {"turn": turn}
        record["turns"].append(entry)
        try:
            pending = question_of(response) if turn > 1 else None
            message = user.opening() if turn == 1 else user.reply(turn, response)
            entry.update(pending=pending, text=message.text, parts=message.parts)
            screen_info = None
            if message.button is not None:
                fields, via = {"answer": dict(message.button)}, "button"
            elif message.text is None:
                fields, via = {}, "empty"
            elif pending is not None:
                start = clock()
                fields, screen_info = screen_fn(message.text, pending)
                entry["screen_seconds"] = round(clock() - start, 3)
                via = "screen"
            else:
                fields, via = {"text": message.text}, "text"
            entry.update(fields=fields, via=via, screen=screen_info, intended=user.intent.snapshot())
            start = clock()
            response = turn_fn(state, fields)
            entry["seconds"] = round(clock() - start, 3)
            state = state_of(response)
            shown = shown_of(response)
            hit = shown.index(profile.target.appid) + 1 if profile.target.appid in shown else None
            verdict = user.judge(response)
            entry.update(state={key: state.get(key) for key in RECORDED_STATE if key in state},
                         view=view_of(response), question=question_of(response), shown=shown, hit_rank=hit,
                         understanding=verdict, reply=reply_verdict(verdict, before, message.parts),
                         lost=lost(target_facts, state),
                         violations=violations(shown, facts, user.intent) if facts is not None else None)
            before = problems_of(verdict)
        except Exception as error:  # noqa: BLE001 - one dialogue must not stop the run
            entry["error"] = f"{type(error).__name__}: {error}"[:2000]
            record["error"] = f"turn {turn}: {entry['error']}"
            record["traceback"] = traceback.format_exc()[-4000:]
            break
        if hit is not None:
            record["success_turn"], record["success_rank"] = turn, hit
            break
    record["fallbacks"] = sorted(user.fallbacks)
    return record


# ---- the users ----

@dataclass
class Population:
    profiles: list[UserProfile]
    whitelist: tuple[str, ...]
    facts: dict[str, GameFacts]
    selection: dict
    sha256: str  # of the users, their targets, anchors and the whitelist: equal runs ran the same users


def population_sha256(profiles: Sequence[UserProfile], whitelist: Sequence[str]) -> str:
    rows = [[p.player_id, p.target.appid, sorted(p.target.known), sorted(p.target.any_rank_tags), p.target.price,
             p.anchor, p.relation] for p in profiles]
    return hashlib.sha256(json.dumps([rows, list(whitelist)], ensure_ascii=False).encode()).hexdigest()


def load_population(reader, count: int, layer: str) -> Population:
    """The first `count` DEV users of E1 for the layer (run_e1.select_users), with the question catalog's
    whitelist (as run_e1 loads it) and the graph dump of constraints.py. Reads the graph only."""
    from eval.crs import run_e1
    from eval.crs.constraints import dump_games

    if layer not in LAYERS:
        raise ValueError(f"layer {layer!r}")
    catalog = run_e1.load_catalog(reader)
    facts = dump_games(reader)
    titles = {row["appid"]: row["name"] or "" for row in reader.query(run_e1.TITLES_QUERY)}
    users, selection = run_e1.select_users(reader, facts, catalog.keys, count, titles, layer, "dev")
    profiles = []
    for user in users:
        if not is_dev(user.player_id):
            raise RuntimeError(f"{user.player_id} is not a DEV user")
        anchor = run_e1.layer_anchor(user, layer)
        profiles.append(UserProfile(
            player_id=user.player_id, target=user.target, title=titles.get(user.target.appid, ""),
            anchor=anchor.appid if anchor else None,
            anchor_title=clean_title(titles.get(anchor.appid, "")) if anchor else None,
            relation=anchor.relation if anchor else None))
    whitelist = tuple(catalog.keys)
    return Population(profiles, whitelist, facts, selection, population_sha256(profiles, whitelist))

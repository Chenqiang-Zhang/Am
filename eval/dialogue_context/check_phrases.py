"""Check the phrase bank of the typed-dialogue simulation (phrases_ja.json) against its format.

The bank is what sim_user.py's simulated user types (its format is in sim_user.py's docstring). This script reads
it and exits 1 if any of these fails:

- format: the top-level keys (version, tags, answers, price, studio, openings, extras, corrections, and the
  optional "more" that sim_user.py reads), version 1, the six lists and the label of every tag entry, yes / no /
  either in answers, price and studio, none / similar in both frame groups, the five correction kinds with their
  two styles; every phrase a non-empty one-line string without outer spaces, never twice in one list;
- minimum counts: per tag 2 noun, 2 want_direct, 2 avoid_direct and 1 either; 12 per answers, price and studio list;
  6 per correction style; 6 per frame list and in extras; 3 phrases without {n} in each price list (the $0 band
  is answered only with those);
- placeholders: each list uses only its own: {n} in price (written "{n}ドル": {n} is a bare number), {name} in studio
  and wrong_anchor, {x} in wrong_exclude and wrong_include, {a} {b} in noun frames, {A} {B} in clause frames,
  {game} in the similar frames (always) and nowhere else, {W} in extras (once); none in tags, answers, the price
  corrections and "more"; noun frames hold {a} and {b}, clause frames {A}; no placeholder twice in one phrase;
- labels: each tag's label is its "ja" name in eval/crs/tag_names_ja.json;
- whitelist coverage: every tag key of the question catalog has an entry. The catalog is app/api/chat_questioner.
  load_catalog on this repo's graph (GraphReader opens read-only sessions). With --offline, or when the graph
  cannot be reached, FROZEN_TAG_KEYS below (the catalog's 100 tag keys when the bank was frozen) stand in, and the
  output says so; when the graph is reached, a difference from FROZEN_TAG_KEYS is a warning;
- joins: no want phrase ends in 。．.！!？? (clause frames and extras put their own punctuation after it); no bank
  noun frame puts ゲ…, のゲ… or 系 right after {a} or {b} (noun forms such as ホラーゲーム, 音ゲー or ローグライク系
  would double it);
- polarity: no phrase stands on two sides: in a want list and an avoid list (of any tags), in an either list and
  a want or avoid list, or in two of yes / no / either of answers, price or studio.

Warnings only (exit 0): an entry for a tag outside the whitelist, the same phrase under two tags, a bank noun frame
that is an eval/crs/utterance.py template (sim_user.py adds those to the bank's frames itself, so a copy counts
twice), "{a}な" / "{b}な" in a bank noun frame (wrong after most nouns), and phrases over MAX_LENGTH characters.

usage (from the repository root, the project's venv):
  python eval/dialogue_context/check_phrases.py [--bank PATH] [--offline]
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_BANK = HERE / "phrases_ja.json"
TAG_NAMES_PATH = ROOT / "eval" / "crs" / "tag_names_ja.json"

TOP_KEYS = ("version", "tags", "answers", "price", "studio", "openings", "extras", "corrections")
OPTIONAL_TOP_KEYS = ("more",)
TAG_LISTS = ("noun", "want_direct", "want_indirect", "avoid_direct", "avoid_indirect", "either")
TAG_MINIMUM = {"noun": 2, "want_direct": 2, "want_indirect": 0, "avoid_direct": 2, "avoid_indirect": 0, "either": 1}
SIDE = {"want_direct": "want", "want_indirect": "want", "avoid_direct": "avoid", "avoid_indirect": "avoid",
        "either": "either"}
ANSWERS = ("yes", "no", "either")
GENERIC_MINIMUM = 12
PRICE_WITHOUT_N_MINIMUM = 3
CORRECTION_KINDS = ("wrong_exclude", "wrong_include", "wrong_min_price", "wrong_max_price", "wrong_anchor")
STYLES = ("rhetorical", "explicit")
CORRECTION_MINIMUM = 6
CORRECTION_PLACEHOLDERS = {"wrong_exclude": {"x"}, "wrong_include": {"x"}, "wrong_min_price": set(),
                           "wrong_max_price": set(), "wrong_anchor": {"name"}}
FRAME_GROUPS = ("noun_frames", "clause_frames")
RELATIONS = ("none", "similar")
FRAME_MINIMUM = 6
EXTRAS_MINIMUM = 6
FRAME_SLOTS = {"noun_frames": ({"a", "b"}, {"a", "b"}), "clause_frames": ({"A"}, {"A", "B"})}  # (required, allowed)
MAX_LENGTH = 50
PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
SENTENCE_END = tuple("。．.！!？?")
DOUBLED_SUFFIX = re.compile(r"\{[ab]\}(の?ゲ|系)")
NA_AFTER_NOUN = re.compile(r"\{[ab]\}な")
TAG_KEY = re.compile(r"^tag:[a-z0-9_]+$")

# The catalog's tag keys (QUESTION_TAG_COUNT = 100) when the bank was frozen (2026-12-21), without the "tag:" prefix.
FROZEN_TAG_KEYS = tuple("tag:" + name for name in (
    "2d", "4_player_local", "action", "action_rpg", "adventure", "anime", "arcade", "atmospheric", "board_game",
    "building", "bullet_hell", "card_game", "casual", "classic", "co_op", "comedy", "crafting", "cute", "cyberpunk",
    "dark", "difficult", "dungeon_crawler", "early_access", "education", "exploration", "family_friendly", "fantasy",
    "fast_paced", "female_protagonist", "fighting", "first_person", "fps", "free_to_play", "funny", "gore",
    "great_soundtrack", "hack_and_slash", "hidden_object", "historical", "horror", "indie", "isometric", "jrpg",
    "local_co_op", "local_multiplayer", "management", "massively_multiplayer", "memes", "metroidvania", "military",
    "multiplayer", "music", "mystery", "nudity", "online_co_op", "open_world", "physics", "pixel_graphics",
    "platformer", "point_click", "post_apocalyptic", "procedural_generation", "psychological_horror", "puzzle",
    "puzzle_platformer", "racing", "retro", "rogue_like", "rogue_lite", "rpg", "rpgmaker", "rts", "sandbox",
    "sci_fi", "shoot_em_up", "shooter", "short", "side_scroller", "simulation", "singleplayer", "space", "sports",
    "stealth", "story_rich", "strategy", "survival", "survival_horror", "tactical", "third_person",
    "third_person_shooter", "top_down", "tower_defense", "turn_based", "turn_based_strategy", "visual_novel", "vr",
    "walking_simulator", "war", "world_war_ii", "zombies",
))


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def live_tag_keys() -> tuple[list[str] | None, str]:
    """The question catalog's tag keys from this repo's graph (read-only), or None and why not."""
    sys.path.insert(0, str(ROOT))
    try:
        from app.api.chat_questioner import load_catalog
        from app.api.chat_state import attribute_kind
        from utils.graph_reader import GraphReader
    except Exception as error:  # noqa: BLE001 - any import failure means: no live whitelist
        return None, f"cannot import the catalog code ({type(error).__name__}: {error})"
    try:
        reader = GraphReader()
    except Exception as error:  # noqa: BLE001
        return None, f"cannot open the graph ({type(error).__name__})"
    try:
        catalog = load_catalog(reader)
        return sorted(key for key in catalog.keys if attribute_kind(key) == "tag"), "the graph (load_catalog)"
    except Exception as error:  # noqa: BLE001
        return None, f"cannot read the graph ({type(error).__name__})"
    finally:
        reader.close()


def utterance_templates() -> dict[str, tuple[str, ...]]:
    sys.path.insert(0, str(ROOT))
    try:
        from eval.crs.utterance import TEMPLATES
    except Exception:  # noqa: BLE001 - the warning is skipped without them
        return {}
    return {"none": tuple(TEMPLATES[None]), "similar": tuple(TEMPLATES["similar"])}


def check_list(report: Report, where: str, value, minimum: int, allowed: set[str],
               required: set[str] = frozenset()) -> list[str]:
    """A list of phrases: strings, one line, no outer spaces, no repeats, only `allowed` placeholders (each at most
    once), every `required` one present. Returns the valid phrases."""
    if not isinstance(value, list):
        report.error(f"{where}: not a list")
        return []
    phrases = []
    seen = set()
    for index, phrase in enumerate(value):
        label = f"{where}[{index}]"
        if not isinstance(phrase, str) or not phrase.strip():
            report.error(f"{label}: not a non-empty string: {phrase!r}")
            continue
        if phrase != phrase.strip() or "\n" in phrase or "\r" in phrase or "\t" in phrase:
            report.error(f"{label}: outer spaces or a line break: {phrase!r}")
        if phrase in seen:
            report.error(f"{where}: repeated phrase {phrase!r}")
        seen.add(phrase)
        names = PLACEHOLDER.findall(phrase)
        if PLACEHOLDER.sub("", phrase).count("{") or PLACEHOLDER.sub("", phrase).count("}"):
            report.error(f"{label}: unbalanced brace in {phrase!r}")
        unknown = sorted(set(names) - allowed)
        if unknown:
            report.error(f"{label}: placeholder {', '.join('{' + n + '}' for n in unknown)} not allowed here: "
                         f"{phrase!r}")
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            report.error(f"{label}: placeholder used twice: {phrase!r}")
        missing = sorted(required - set(names))
        if missing:
            report.error(f"{label}: lacks {', '.join('{' + n + '}' for n in missing)}: {phrase!r}")
        if len(PLACEHOLDER.sub("", phrase)) > MAX_LENGTH:
            report.warn(f"{label}: {len(phrase)} characters (over {MAX_LENGTH}): {phrase!r}")
        phrases.append(phrase)
    if len(phrases) < minimum:
        report.error(f"{where}: {len(phrases)} phrases (needs {minimum})")
    return phrases


def check_triple(report: Report, bank: dict, group: str, allowed: set[str]) -> dict[str, list[str]]:
    """answers / price / studio: yes, no and either, each with GENERIC_MINIMUM phrases, no phrase in two."""
    section = bank.get(group)
    if not isinstance(section, dict):
        report.error(f"{group}: missing or not an object")
        return {}
    extra = sorted(set(section) - set(ANSWERS))
    if extra:
        report.error(f"{group}: unknown keys {extra}")
    lists = {}
    for answer in ANSWERS:
        if answer not in section:
            report.error(f"{group}.{answer}: missing")
            continue
        lists[answer] = check_list(report, f"{group}.{answer}", section[answer], GENERIC_MINIMUM, allowed)
    owners = defaultdict(set)
    for answer, phrases in lists.items():
        for phrase in phrases:
            owners[phrase].add(answer)
    for phrase, answers in owners.items():
        if len(answers) > 1:
            report.error(f"{group}: {phrase!r} is in {' and '.join(sorted(answers))}")
    return lists


def check_bank(bank: dict, whitelist: list[str], tag_names: dict[str, str], templates: dict[str, tuple[str, ...]],
               report: Report) -> dict:
    """Every rule of the module docstring; returns counts for the summary."""
    counts: dict = {}
    if not isinstance(bank, dict):
        report.error("the bank is not a JSON object")
        return counts
    for key in TOP_KEYS:
        if key not in bank:
            report.error(f"missing top-level key {key!r}")
    unknown = sorted(set(bank) - set(TOP_KEYS) - set(OPTIONAL_TOP_KEYS))
    if unknown:
        report.error(f"unknown top-level keys {unknown}")
    if bank.get("version") != 1:
        report.error(f"version is {bank.get('version')!r}, not 1")

    # -- tags --
    tags = bank.get("tags")
    if not isinstance(tags, dict):
        report.error("tags: missing or not an object")
        tags = {}
    sides: dict[str, set[tuple[str, str]]] = defaultdict(set)  # phrase -> {(side, tag)}
    list_counts = defaultdict(int)
    for key, entry in tags.items():
        if not TAG_KEY.match(key):
            report.error(f"tags: bad key {key!r} (tag:<name>)")
        if not isinstance(entry, dict):
            report.error(f"tags.{key}: not an object")
            continue
        extra = sorted(set(entry) - set(TAG_LISTS) - {"label"})
        if extra:
            report.error(f"tags.{key}: unknown keys {extra}")
        label = entry.get("label")
        if not isinstance(label, str) or not label.strip():
            report.error(f"tags.{key}.label: missing or empty")
        elif key not in tag_names:
            report.error(f"tags.{key}: not in {TAG_NAMES_PATH.name}")
        elif label != tag_names[key]:
            report.error(f"tags.{key}.label is {label!r}, not {TAG_NAMES_PATH.name}'s {tag_names[key]!r}")
        for name in TAG_LISTS:
            if name not in entry:
                report.error(f"tags.{key}.{name}: missing")
                continue
            phrases = check_list(report, f"tags.{key}.{name}", entry[name], TAG_MINIMUM[name], set())
            list_counts[name] += len(phrases)
            for phrase in phrases:
                if name.startswith("want") and phrase.endswith(SENTENCE_END):
                    report.error(f"tags.{key}.{name}: {phrase!r} ends in a sentence mark (frames add their own)")
                if name in SIDE:
                    sides[phrase].add((SIDE[name], key))
    for phrase, owners in sides.items():
        kinds = {side for side, _ in owners}
        keys = sorted({key for _, key in owners})
        if len(kinds) > 1:
            report.error(f"tags: {phrase!r} is on two sides: "
                         + ", ".join(f"{side} of {key}" for side, key in sorted(owners)))
        elif len(keys) > 1:
            report.warn(f"tags: {phrase!r} is under {len(keys)} tags: {', '.join(keys)}")
    missing = [key for key in whitelist if key not in tags]
    if missing:
        report.error(f"{len(missing)} whitelisted tags have no entry: {', '.join(missing)}")
    outside = sorted(set(tags) - set(whitelist))
    if outside:
        report.warn(f"{len(outside)} entries are outside the whitelist: {', '.join(outside)}")
    counts["tags"] = {"entries": len(tags), "covered": len(whitelist) - len(missing), "whitelist": len(whitelist),
                      "phrases": dict(list_counts)}

    # -- answers, price, studio --
    answers = check_triple(report, bank, "answers", set())
    price = check_triple(report, bank, "price", {"n"})
    for answer, phrases in price.items():
        for phrase in phrases:
            if "{n}" in phrase and not re.search(r"\{n\}ドル", phrase):
                report.error(f"price.{answer}: {phrase!r} uses {{n}} without ドル right after it")
        without = [phrase for phrase in phrases if "{n}" not in phrase]
        if len(without) < PRICE_WITHOUT_N_MINIMUM:
            report.error(f"price.{answer}: {len(without)} phrases without {{n}} (needs {PRICE_WITHOUT_N_MINIMUM} "
                         f"for the $0 band)")
    studio = check_triple(report, bank, "studio", {"name"})
    counts["answers"] = {answer: len(phrases) for answer, phrases in answers.items()}
    counts["price"] = {answer: f"{len(phrases)} ({sum('{n}' not in p for p in phrases)} without {{n}})"
                       for answer, phrases in price.items()}
    counts["studio"] = {answer: len(phrases) for answer, phrases in studio.items()}

    # -- openings --
    openings = bank.get("openings")
    counts["openings"] = {}
    if not isinstance(openings, dict):
        report.error("openings: missing or not an object")
        openings = {}
    extra = sorted(set(openings) - set(FRAME_GROUPS))
    if extra:
        report.error(f"openings: unknown keys {extra}")
    for group in FRAME_GROUPS:
        frames = openings.get(group)
        if not isinstance(frames, dict):
            report.error(f"openings.{group}: missing or not an object")
            continue
        extra = sorted(set(frames) - set(RELATIONS))
        if extra:
            report.error(f"openings.{group}: unknown keys {extra}")
        required, allowed = FRAME_SLOTS[group]
        for relation in RELATIONS:
            if relation not in frames:
                report.error(f"openings.{group}.{relation}: missing")
                continue
            game = {"game"} if relation == "similar" else set()
            phrases = check_list(report, f"openings.{group}.{relation}", frames[relation], FRAME_MINIMUM,
                                 allowed | game, required | game)
            counts["openings"][f"{group}.{relation}"] = len(phrases)
            if group != "noun_frames":
                continue
            for phrase in phrases:
                if DOUBLED_SUFFIX.search(phrase):
                    report.error(f"openings.{group}.{relation}: {phrase!r} puts ゲ… or 系 right after a noun slot")
                if NA_AFTER_NOUN.search(phrase):
                    report.warn(f"openings.{group}.{relation}: {phrase!r} puts な after a noun slot")
                if phrase in templates.get(relation, ()):
                    report.warn(f"openings.{group}.{relation}: {phrase!r} is an eval/crs/utterance.py template, "
                                "which sim_user.py adds itself")

    # -- extras, more --
    extras = check_list(report, "extras", bank.get("extras"), EXTRAS_MINIMUM, {"W"}, {"W"})
    counts["extras"] = len(extras)
    if "more" in bank:
        counts["more"] = len(check_list(report, "more", bank["more"], 1, set()))

    # -- corrections --
    corrections = bank.get("corrections")
    counts["corrections"] = {}
    if not isinstance(corrections, dict):
        report.error("corrections: missing or not an object")
        corrections = {}
    extra = sorted(set(corrections) - set(CORRECTION_KINDS))
    if extra:
        report.error(f"corrections: unknown kinds {extra}")
    for kind in CORRECTION_KINDS:
        styles = corrections.get(kind)
        if not isinstance(styles, dict):
            report.error(f"corrections.{kind}: missing or not an object")
            continue
        extra = sorted(set(styles) - set(STYLES))
        if extra:
            report.error(f"corrections.{kind}: unknown styles {extra}")
        for style in STYLES:
            if style not in styles:
                report.error(f"corrections.{kind}.{style}: missing")
                continue
            phrases = check_list(report, f"corrections.{kind}.{style}", styles[style], CORRECTION_MINIMUM,
                                 CORRECTION_PLACEHOLDERS[kind])
            counts["corrections"][f"{kind}.{style}"] = len(phrases)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bank", default=str(DEFAULT_BANK), help="the phrase bank (default: phrases_ja.json here)")
    parser.add_argument("--offline", action="store_true",
                        help="check coverage against FROZEN_TAG_KEYS without reading the graph")
    args = parser.parse_args(argv)

    report = Report()
    path = Path(args.bank)
    try:
        bank = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        print(f"ERROR cannot read {path}: {error}")
        return 1
    tag_names = {key: names.get("ja") for key, names in json.loads(TAG_NAMES_PATH.read_text("utf-8")).items()}

    if args.offline:
        whitelist, source = list(FROZEN_TAG_KEYS), "FROZEN_TAG_KEYS (--offline)"
    else:
        live, why = live_tag_keys()
        if live is None:
            whitelist, source = list(FROZEN_TAG_KEYS), f"FROZEN_TAG_KEYS ({why})"
        else:
            whitelist, source = live, why
            gained, lost = sorted(set(live) - set(FROZEN_TAG_KEYS)), sorted(set(FROZEN_TAG_KEYS) - set(live))
            if gained or lost:
                report.warn(f"the catalog's tag keys differ from FROZEN_TAG_KEYS: new {gained}, gone {lost}")

    counts = check_bank(bank, whitelist, tag_names, utterance_templates(), report)

    print(f"bank: {path}")
    print(f"whitelist: {len(whitelist)} tag keys from {source}")
    tags = counts.get("tags", {})
    print(f"tags: {tags.get('entries', 0)} entries, whitelist covered {tags.get('covered', 0)}/"
          f"{tags.get('whitelist', 0)}; phrases {json.dumps(tags.get('phrases', {}), ensure_ascii=False)}")
    for group in ("answers", "price", "studio", "openings", "corrections"):
        print(f"{group}: {json.dumps(counts.get(group, {}), ensure_ascii=False)}")
    print(f"extras: {counts.get('extras', 0)}" + (f", more: {counts['more']}" if "more" in counts else ""))
    for message in report.warnings:
        print(f"WARNING {message}")
    for message in report.errors:
        print(f"ERROR {message}")
    print(f"{len(report.errors)} errors, {len(report.warnings)} warnings")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())

"""E4: the LLM's reasons for the top cards, against the graph facts they were written from (E4_PLAN.md).

    python -m eval.crs.run_e4 --split dev            dev turns, both models
    python -m eval.crs.run_e4 --freeze               write E4_FREEZE.json (手順 4)
    python -m eval.crs.run_e4 --split test           test turns, both models, once

The turns come from G-tier's recorded dialogues (turns.jsonl of the runs with the parse model qwen3.5:9b, group
G-tier100, seed 0): per layer, the dialogues with the smallest sha256("e4-sample:" + dialogue_id), and in each one
turn that showed games, chosen by sha256("e4-turn:" + dialogue_id). The cards are rebuilt from the recorded state
and evidence as the dialogue API builds them (dialogue_view.candidate_view, Japanese), and both models write the
reasons of the top three with app/api/chat_evidence.Explainer.

Each run writes, under data/eval/e4_pre/<time>/ (dev) or data/eval/e4/<time>/ (test):

- items.jsonl: one line per (turn, game, model), with the facts, the reason, the cited fact ids and the automatic
  check (names and numbers in the reason that are not in its facts).
- judge.jsonl: the reasons to label by hand, without the model, in an order fixed by a hash. The labels go in
  labels.jsonl next to it ({"key", "label": faithful | added | wrong, "used": [fact ids], "note"}).
- manifest.json, when the run finishes.
"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

LAYERS = ("none", "same_developer", "similar", "co_play")
MODELS = ("qwen2.5:7b-instruct", "qwen3.5:9b")
SOURCE_PARSE_MODEL = "qwen3.5:9b"
GROUP = "G-tier100"
SEED = 0
SOURCES = {"dev": Path("data/eval/b_pre"), "test": Path("data/eval/b_tier")}
DIALOGUES = {"dev": 10, "test": 25}  # per layer
OUT_ROOTS = {"dev": Path("data/eval/e4_pre"), "test": Path("data/eval/e4")}
LANG = "ja"
PLAN_PATH = Path("eval/crs/E4_PLAN.md")
FREEZE_PATH = Path("eval/crs/E4_FREEZE.json")
B_TIER_FREEZE_PATH = Path("eval/crs/B_TIER_FREEZE.json")
CODE_FILES = ("app/api/chat_evidence.py", "app/api/dialogue_view.py", "app/api/chat_state.py",
              "app/api/chat_questioner.py", "app/api/chat_nlu.py", "eval/crs/run_e4.py", "eval/crs/report_e4.py",
              "eval/stats.py", "utils/graph_reader.py")
MIN_NAME = 4  # game and studio names shorter than this are too often ordinary words ("Go", "Her")
MIN_TAG = 2
LATIN = re.compile(r"[A-Za-z0-9]")
# tag names that are ordinary words in a reason ("ゲーム" is the Japanese name of the tag Gaming)
GENERIC = {"ゲーム", "体験", "作品", "game", "gaming", "experience"}
# a name with one of these endings says the same as the name without it ("アクションゲーム" for "アクション")
SUFFIXES = ("ゲーム", "系", "もの", "作品", "要素", "games", "game")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---- the turns ----

def source_runs(split: str) -> dict[str, Path]:
    """The run of each layer: the given split, parse model qwen3.5:9b, with G-tier100. Exactly one per layer."""
    runs: dict[str, list[Path]] = {layer: [] for layer in LAYERS}
    for manifest_path in sorted(SOURCES[split].glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("split") == split and manifest.get("parse_model") == SOURCE_PARSE_MODEL
                and GROUP in manifest.get("groups", []) and (manifest_path.parent / "turns.jsonl").exists()):
            runs[manifest.get("layer", "none")].append(manifest_path.parent)
    for layer, found in runs.items():
        if len(found) != 1:
            raise SystemExit(f"{split} {layer}: expected one source run, found {[str(p) for p in found]}")
    return {layer: found[0] for layer, found in runs.items()}


def select_turns(run: Path, count: int) -> list[dict]:
    """`count` dialogues of G-tier100 at seed 0 by hash, and one turn that showed games in each."""
    prefix = f"{GROUP}|"
    showing: dict[str, list[int]] = {}
    with (run / "turns.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.startswith('{"dialogue_id": "' + prefix):
                continue
            record = json.loads(line)
            if record["dialogue_id"].endswith(f"|{SEED}") and record["shown"]:
                showing.setdefault(record["dialogue_id"], []).append(record["turn"])
    chosen = sorted(showing, key=lambda dialogue_id: sha("e4-sample:" + dialogue_id))[:count]
    wanted = {dialogue_id: sorted(showing[dialogue_id])[int(sha("e4-turn:" + dialogue_id), 16)
                                                       % len(showing[dialogue_id])]
              for dialogue_id in chosen}
    turns = []
    with (run / "turns.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.startswith('{"dialogue_id": "' + prefix):
                continue
            record = json.loads(line)
            if wanted.get(record["dialogue_id"]) == record["turn"]:
                turns.append(record)
    turns.sort(key=lambda record: sha("e4-sample:" + record["dialogue_id"]))
    if len(turns) != len(chosen):
        raise SystemExit(f"{run}: found {len(turns)} of {len(chosen)} chosen turns")
    return turns


# ---- the automatic check ----

class Vocabulary:
    """Game, studio and tag names of the graph, to find the ones a reason says."""

    def __init__(self, names) -> None:
        from app.api.chat_state import tag_key

        entries: dict[str, set[tuple[str, str]]] = {}

        def add(term: str | None, kind: str, ident: str, shortest: int) -> None:
            term = (term or "").strip()
            if len(term) >= shortest and term.lower() not in GENERIC:
                entries.setdefault(term.lower(), set()).add((kind, ident))

        for appid, row in names.games.items():
            add(row.get("name"), "game", appid, MIN_NAME)
        for studio_id, name in names.studios.items():
            add(name, "studio", studio_id, MIN_NAME)
        for key, name in names.tags.items():
            add(name, "tag", key, MIN_TAG)
        for key, name in names.tags_ja.items():
            add(name, "tag", key, MIN_TAG)
        for tag_id, name in names.tag_by_id.items():
            add(name, "tag", tag_key(tag_id), MIN_TAG)
        self.entries = entries

    def find(self, text: str) -> list[tuple[int, int, str, set[tuple[str, str]]]]:
        """(start, end, term, ids) of the names in `text`, longest first where they overlap."""
        lower = text.lower()
        found = []
        for term, ids in self.entries.items():
            if term not in lower:
                continue
            start = lower.find(term)
            while start >= 0:
                end = start + len(term)
                bounded = ((not LATIN.match(term[0]) or start == 0 or not LATIN.match(lower[start - 1]))
                           and (not LATIN.match(term[-1]) or end == len(lower) or not LATIN.match(lower[end])))
                if bounded:
                    found.append((start, end, term, ids))
                start = lower.find(term, start + 1)
        found.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
        kept: list[tuple[int, int, str, set[tuple[str, str]]]] = []
        for item in found:
            if not any(item[0] >= other[0] and item[1] <= other[1] for other in kept):
                kept.append(item)
        return sorted(kept)


def numbers(text: str) -> set[str]:
    return {match.replace(",", "") for match in NUMBER.findall(text)}


def auto_check(text: str, game: dict, game_facts: list[dict], vocabulary: Vocabulary) -> dict:
    """Names and numbers in the reason that its facts do not have.

    A name is allowed when one of its graph IDs is named in the facts (in any of its names, so a tag the facts give
    in English may be said in Japanese), when its words are in the facts as they are ("BGM" in "BGMが良い"), with or
    without an ending such as "ゲーム", or when it is the recommended game itself. Numbers inside names are not
    counted.
    """
    facts_text = "\n".join(fact["text"] for fact in game_facts)
    facts_lower = facts_text.lower()

    def in_facts(term: str) -> bool:
        term = term.lower()
        stems = [term] + [term[:-len(end)].strip() for end in SUFFIXES if term.endswith(end) and len(term) > len(end)]
        return any(stem and stem in facts_lower for stem in stems)

    allowed = {("game", game["appid"])}
    for _, _, _, ids in vocabulary.find(facts_text):
        allowed |= ids
    names_out, masked = [], text
    for start, end, term, ids in vocabulary.find(text):
        masked = masked[:start] + " " * (end - start) + masked[end:]
        if not ids & allowed and not in_facts(text[start:end]):
            names_out.append({"term": text[start:end], "kinds": sorted({kind for kind, _ in ids})})
    numbers_out = sorted(numbers(masked) - numbers(facts_text) - numbers(game.get("name") or ""))
    return {"names": names_out, "numbers": numbers_out, "error": bool(names_out or numbers_out)}


# ---- one run ----

def build_cards(reader, turns_by_layer: dict[str, list[dict]]):
    from app.api.chat_questioner import load_catalog
    from app.api.chat_state import Candidate, ChatState
    from app.api.dialogue_view import Names, candidate_view

    catalog = load_catalog(reader)
    names = Names(reader)
    cards = []
    for layer, turns in turns_by_layer.items():
        for record in turns:
            state = ChatState(**record["state_after"])
            shown = [Candidate(**candidate) for candidate in record["shown"]]
            views = [candidate_view(c, state, catalog, names, {}, LANG) for c in shown]
            cards.append({"turn_key": f"{record['dialogue_id']}|{record['turn']}", "layer": layer, "views": views})
    return cards, names


def run(split: str, reader, models: tuple[str, ...], freeze: dict | None) -> Path:
    from app.api.chat_evidence import EXPLAIN_TOP, Explainer, facts
    from app.api.chat_nlu import ollama_complete

    runs = source_runs(split)
    turns_by_layer = {layer: select_turns(runs[layer], DIALOGUES[split]) for layer in LAYERS}
    cards, names = build_cards(reader, turns_by_layer)
    vocabulary = Vocabulary(names)
    out = OUT_ROOTS[split] / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    rows = []
    with (out / "items.jsonl").open("w", encoding="utf-8") as file:
        for model in models:
            explainer = Explainer(partial(ollama_complete, model=model), top=EXPLAIN_TOP)
            for card in cards:
                start = time.perf_counter()
                explanations = explainer.explain(card["views"], LANG)
                seconds = time.perf_counter() - start
                for rank, view in enumerate(card["views"][:EXPLAIN_TOP], 1):
                    game_facts = facts(view, LANG)
                    if not game_facts:
                        continue
                    answer = explanations.get(view["appid"])
                    text = answer["text"] if answer else None
                    row = {"item": f"{card['turn_key']}|{view['appid']}|{model}", "turn_key": card["turn_key"],
                           "layer": card["layer"], "rank": rank, "appid": view["appid"], "name": view["name"],
                           "model": model, "facts": game_facts, "text": text,
                           "cited": answer["facts"] if answer else [],
                           "auto": auto_check(text, view, game_facts, vocabulary) if text else None,
                           "call_seconds": round(seconds, 2)}
                    rows.append(row)
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{model}: {sum(r['model'] == model for r in rows)} items", flush=True)
    judge = sorted(({"key": sha("e4-judge:" + row["item"])[:12], "game": row["name"],
                     "facts": [f"{fact['id']}: {fact['text']}" for fact in row["facts"]], "text": row["text"]}
                    for row in rows if row["text"]), key=lambda item: item["key"])
    with (out / "judge.jsonl").open("w", encoding="utf-8") as file:
        for item in judge:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest = {"experiment": "E4" if split == "test" else "E4-pre", "split": split, "models": list(models),
                "lang": LANG, "sources": {layer: str(path) for layer, path in runs.items()},
                "turns": {layer: len(turns) for layer, turns in turns_by_layer.items()},
                "items": len(rows), "reasons": len(judge), "git_commit": git_commit(),
                "code_sha256": code_sha256(), "freeze": freeze, "made": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out}: {len(rows)} items, {len(judge)} reasons to label")
    return out


# ---- freezing ----

def code_sha256() -> dict[str, str]:
    return {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in CODE_FILES if Path(path).exists()}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_sha256(reader) -> str:
    from eval.crs.constraints import dump_games
    from eval.crs.run_e1 import graph_identity

    return graph_identity(reader, dump_games(reader))["games_tags_studios_sha256"]


def freeze_record(reader) -> dict:
    from app.api.chat_nlu import model_digest
    from eval.crs.run_e2 import names_sha256
    from eval.crs.utterance import TAG_NAMES_PATH

    return {"code_sha256": code_sha256(), "plan_sha256": hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest(),
            "graph_sha256": graph_sha256(reader), "names_sha256": names_sha256(reader),
            "tag_names_sha256": hashlib.sha256(TAG_NAMES_PATH.read_bytes()).hexdigest(),
            "turns_sha256": {layer: file_sha256(path / "turns.jsonl") for layer, path in source_runs("test").items()},
            "model_digests": {name: model_digest(name) for name in MODELS}}


def freeze_mismatches(frozen: dict, current: dict) -> list[str]:
    problems = [f"code changed: {path}" for path in sorted(set(frozen["code_sha256"]) | set(current["code_sha256"]))
                if frozen["code_sha256"].get(path) != current["code_sha256"].get(path)]
    problems += [f"{key} changed" for key in ("plan_sha256", "graph_sha256", "names_sha256", "tag_names_sha256",
                                              "turns_sha256", "model_digests") if frozen.get(key) != current.get(key)]
    return problems


def check_graph(reader) -> None:
    """The facts' names and checks come from the graph G-tier was frozen with (E4_PLAN.md, 評価に使うターン)."""
    expected = json.loads(B_TIER_FREEZE_PATH.read_text())["graph_sha256"]
    if graph_sha256(reader) != expected:
        raise SystemExit("the graph is not the one G-tier was frozen with (B_TIER_FREEZE.json graph_sha256)")


def git_commit() -> str | None:
    from eval.crs.run_e2 import git_commit as read_head

    return read_head()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--model", choices=MODELS, action="append", help="dev: only these models")
    parser.add_argument("--freeze", action="store_true", help="write E4_FREEZE.json and stop")
    args = parser.parse_args()

    from utils.graph_reader import GraphReader

    reader = GraphReader()
    check_graph(reader)
    if args.freeze:
        record = {**freeze_record(reader), "frozen_at": datetime.now(timezone.utc).isoformat(),
                  "git_commit": git_commit()}
        FREEZE_PATH.write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {FREEZE_PATH}")
        return
    if args.split == "dev":
        run("dev", reader, tuple(args.model or MODELS), None)
        return

    if args.model:
        raise SystemExit("the test split runs both models")
    if list(OUT_ROOTS["test"].glob("*/manifest.json")):
        raise SystemExit("the test split has already run (E4_PLAN.md, 手順 5): it is not run again")
    if not FREEZE_PATH.exists():
        raise SystemExit(f"{FREEZE_PATH} is missing: freeze the plan first (E4_PLAN.md, 手順 4)")
    frozen = json.loads(FREEZE_PATH.read_text())
    problems = freeze_mismatches(frozen, freeze_record(reader))
    if problems:
        raise SystemExit("the frozen plan does not match:\n  " + "\n  ".join(problems))
    print(f"frozen plan matches ({frozen['frozen_at']}, commit {str(frozen.get('git_commit'))[:12]})")
    run("test", reader, MODELS, {"frozen_at": frozen["frozen_at"]})


if __name__ == "__main__":
    main()

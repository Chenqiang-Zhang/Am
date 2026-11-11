"""Parser v3 against v2 on new hand-written questions and on B-layer template openings (PARSER_V3_PLAN.md).

    python -m eval.crs.run_parser --version v3 --model qwen2.5:7b-instruct --set hand [--only id,id]
    python -m eval.crs.run_parser --version v3 --model qwen2.5:7b-instruct --set template [--layer similar]
    python -m eval.crs.run_parser --freeze           write PARSER_V3_FREEZE.json (本実験の手順 3)
    python -m eval.crs.run_parser --split test       every version, model and set once

v2 is eval/crs/nlu_v2.py, a byte-for-byte copy of app/api/chat_nlu.py at tag b-tier-frozen; v3 is
app/api/chat_nlu.py. The dev hand set is the 20 dev questions of parser_v3_questions.jsonl plus all 60 E2
questions (E2 is reported, so its test questions may tune v3); the test hand set is the 40 test questions. The
template set is each layer's first TEMPLATE_USERS users at seed 0 (test: after the B layer's and G-tier's 600).

Each run writes parses.jsonl and, when it finishes, manifest.json under data/eval/parser_v3_pre/ (dev) or
data/eval/parser_v3/ (test). The test split runs only when everything matches PARSER_V3_FREEZE.json, and never
twice for a version, model and set.
"""

import argparse
import hashlib
import importlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from eval.crs.e2 import QUESTIONS_PATH as E2_QUESTIONS_PATH
from eval.crs.e2 import load_questions, questions_sha256, score, split_of, summarize

HAND_PATH = Path("eval/crs/parser_v3_questions.jsonl")
SALT = "parser-v3-split"
VERSIONS = {"v2": "eval.crs.nlu_v2", "v3": "app.api.chat_nlu"}
# sha256 of `git show b-tier-frozen:app/api/chat_nlu.py` (git is not in the api container)
V2_SHA256 = "066c5a8e08fe712dfdea7c00dceb2741ea2d772e266ad78cb3b6ab114eaf5cb2"
MODELS = ("qwen2.5:7b-instruct", "qwen3.5:9b")
SETS = ("hand", "template")
LAYERS = ("none", "same_developer", "similar", "co_play")
TEMPLATE_USERS = 100
TEMPLATE_TEST_OFFSET = 600  # the B layer used each layer's first 300 test users and G-tier the next 300
WORKERS = 2
OUT_ROOTS = {"dev": Path("data/eval/parser_v3_pre"), "test": Path("data/eval/parser_v3")}
FREEZE_PATH = Path("eval/crs/PARSER_V3_FREEZE.json")
PLAN_PATH = Path("eval/crs/PARSER_V3_PLAN.md")
CODE_FILES = ("app/api/chat_nlu.py", "app/api/chat_state.py", "eval/crs/nlu_v2.py", "eval/crs/e2.py",
              "eval/crs/run_parser.py", "eval/crs/report_parser.py", "eval/crs/utterance.py", "eval/crs/run_e1.py",
              "eval/crs/simulator.py", "eval/stats.py", "utils/graph_reader.py")


def make_parser(version: str, model: str, reader):
    module = importlib.import_module(VERSIONS[version])
    return module.load_parser(reader, complete=partial(module.ollama_complete, model=model)).parse


# ---- the items ----

def hand_items(split: str) -> list[dict]:
    questions = load_questions(HAND_PATH)
    split_ids = split_of(questions, SALT)
    chosen = [q for q in questions if split_ids[q["id"]] == split]
    if split == "dev":
        chosen += load_questions(E2_QUESTIONS_PATH)
    return [{"id": q["id"], "category": q["category"], "text": q["text"], "question": q} for q in chosen]


def template_items(reader, split: str, layers: tuple[str, ...]) -> tuple[list[dict], dict]:
    """B-layer openings at seed 0, with what they were meant to say (run_e1.parse_openings)."""
    from app.api.chat_questioner import load_catalog
    from eval.crs.constraints import dump_games
    from eval.crs.run_e1 import TITLES_QUERY, layer_anchor, select_users
    from eval.crs.simulator import opening_tags
    from eval.crs.utterance import load_tag_names, opening_text

    catalog = load_catalog(reader)
    facts = dump_games(reader)
    titles = {row["appid"]: row["name"] or "" for row in reader.query(TITLES_QUERY)}
    names = load_tag_names()
    offset = TEMPLATE_TEST_OFFSET if split == "test" else 0
    items, selections = [], {}
    for layer in layers:
        users, selection = select_users(reader, facts, catalog.keys, TEMPLATE_USERS, titles, layer, split, offset)
        selections[layer] = selection
        for user in users:
            anchor = layer_anchor(user, layer)
            tags = opening_tags(user.target, catalog.keys, 0)
            text = opening_text(user.player_id, 0, tags, names, titles.get(anchor.appid) if anchor else None,
                                anchor.relation if anchor else None)
            items.append({"id": f"{layer}:{user.player_id}", "category": layer, "text": text,
                          "intended": {"include": tags, "anchors": [anchor.appid] if anchor else [],
                                       "relation": anchor.relation if anchor else None}})
    return items, selections


def intended_exact(parsed: dict, intended: dict) -> bool:
    """The B layer's "parsed exactly" (run_e1.parse_openings)."""
    return bool(set(parsed.get("include", [])) == set(intended["include"]) and not parsed.get("exclude")
                and parsed.get("anchors", []) == intended["anchors"]
                and (parsed.get("relation") or ("similar" if parsed.get("anchors") else None)) == intended["relation"]
                and parsed.get("max_price") is None)


def template_summary(rows: list[dict]) -> dict:
    by_layer: dict[str, list[bool]] = {}
    for row in rows:
        by_layer.setdefault(row["category"], []).append(row["exact"])
    return {"items": len(rows), "exact": sum(r["exact"] for r in rows) / len(rows) if rows else None,
            "by_layer": {layer: sum(v) / len(v) for layer, v in by_layer.items()}}


# ---- the freeze ----

def code_sha256() -> dict[str, str]:
    return {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in CODE_FILES if Path(path).exists()}


def v2_is_frozen_copy() -> bool:
    return hashlib.sha256(Path("eval/crs/nlu_v2.py").read_bytes()).hexdigest() == V2_SHA256


def freeze_record(reader) -> dict:
    from eval.crs.run_e2 import names_sha256
    from eval.crs.utterance import TAG_NAMES_PATH
    from app.api.chat_nlu import EMBED_MODEL, model_digest

    return {"code_sha256": code_sha256(), "plan_sha256": hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest(),
            "questions_sha256": {"hand": questions_sha256(HAND_PATH), "e2": questions_sha256(E2_QUESTIONS_PATH)},
            "names_sha256": names_sha256(reader),
            "tag_names_sha256": hashlib.sha256(TAG_NAMES_PATH.read_bytes()).hexdigest(),
            "model_digests": {name: model_digest(name) for name in (*MODELS, EMBED_MODEL)}}


def freeze_mismatches(frozen: dict, current: dict) -> list[str]:
    problems = [f"code changed: {path}" for path in sorted(set(frozen["code_sha256"]) | set(current["code_sha256"]))
                if frozen["code_sha256"].get(path) != current["code_sha256"].get(path)]
    problems += [f"{key} changed" for key in ("plan_sha256", "questions_sha256", "names_sha256", "tag_names_sha256",
                                              "model_digests") if frozen.get(key) != current.get(key)]
    return problems


def finished_test_runs(version: str, model: str, item_set: str) -> list[Path]:
    runs = []
    for manifest in sorted(OUT_ROOTS["test"].glob("*/manifest.json")):
        record = json.loads(manifest.read_text())
        if (record.get("split"), record.get("version"), record.get("model"), record.get("set")) == \
                ("test", version, model, item_set):
            runs.append(manifest.parent)
    return runs


def git_commit() -> str | None:
    from eval.crs.run_e2 import git_commit as read_head

    return read_head()


# ---- one run ----

def run(version: str, model: str, item_set: str, split: str, items: list[dict], reader, freeze: dict | None,
        extra: dict, verbose: bool) -> Path:
    parse = make_parser(version, model, reader)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = OUT_ROOTS[split] / f"{stamp}_{item_set}_{version}_{model.replace(':', '_')}"
    out.mkdir(parents=True, exist_ok=True)

    def one(item):
        started = time.monotonic()
        try:
            result = parse(item["text"])
            return result.model_dump(), None, time.monotonic() - started
        except Exception as exc:  # a failed parse scores as an empty one
            return {}, repr(exc), time.monotonic() - started

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(one, items))
    rows, errors = [], 0
    with (out / "parses.jsonl").open("w", encoding="utf-8") as file:
        for item, (parsed, error, seconds) in zip(items, results):
            errors += error is not None
            row = {"id": item["id"], "category": item["category"], "text": item["text"], "parse": parsed,
                   "seconds": round(seconds, 2), "error": error}
            if item_set == "hand":
                row["score"] = score(item["question"], parsed)
                row["exact"] = row["score"]["exact"]
            else:
                row["intended"] = item["intended"]
                row["exact"] = intended_exact(parsed, item["intended"])
            rows.append(row)
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            if verbose and not row["exact"]:
                print(f"-- {item['id']:28s} {item['text']}\n     parse "
                      f"{json.dumps({k: v for k, v in parsed.items() if v}, ensure_ascii=False)}")
    summary = summarize([r["score"] for r in rows]) if item_set == "hand" else template_summary(rows)
    manifest = {"experiment": "parser-v3" if split == "test" else "parser-v3-pre", "split": split,
                "version": version, "model": model, "set": item_set, "items": len(items), "errors": errors,
                "git_commit": git_commit(), "code_sha256": code_sha256(), "freeze": freeze,
                "made": datetime.now(timezone.utc).isoformat(), "summary": summary, **extra}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"{item_set} {version} {model}: exact {summary['exact']:.3f}"
          + (f"  micro F1 {summary['micro_f1']:.3f}" if item_set == "hand" else f"  {summary['by_layer']}")
          + f"  errors {errors}  wrote {out}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=tuple(VERSIONS), default="v3")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--set", dest="item_set", choices=SETS, default="hand")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--only", help="dev, hand: comma-separated question ids")
    parser.add_argument("--layer", choices=LAYERS, help="dev, template: one layer only")
    parser.add_argument("--freeze", action="store_true", help="write PARSER_V3_FREEZE.json and stop")
    args = parser.parse_args()

    from utils.graph_reader import GraphReader

    reader = GraphReader()
    if args.freeze:
        if not v2_is_frozen_copy():
            raise SystemExit("eval/crs/nlu_v2.py is not the b-tier-frozen chat_nlu.py")
        record = {**freeze_record(reader), "frozen_at": datetime.now(timezone.utc).isoformat(),
                  "git_commit": git_commit()}
        FREEZE_PATH.write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {FREEZE_PATH}")
        return

    if args.split == "dev":
        if args.item_set == "hand":
            items = hand_items("dev")
            if args.only:
                wanted = set(args.only.split(","))
                items = [item for item in items if item["id"] in wanted]
            extra = {}
        else:
            items, selections = template_items(reader, "dev", (args.layer,) if args.layer else LAYERS)
            extra = {"selection": selections}
        run(args.version, args.model, args.item_set, "dev", items, reader, None, extra, verbose=True)
        return

    if args.only or args.layer:
        raise SystemExit("the test split runs every version, model and set on every test item")
    if not FREEZE_PATH.exists():
        raise SystemExit(f"{FREEZE_PATH} is missing: freeze the plan first (PARSER_V3_PLAN.md, 本実験の手順)")
    if not v2_is_frozen_copy():
        raise SystemExit("eval/crs/nlu_v2.py is not the b-tier-frozen chat_nlu.py")
    frozen = json.loads(FREEZE_PATH.read_text())
    problems = freeze_mismatches(frozen, freeze_record(reader))
    if problems:
        raise SystemExit("the frozen plan does not match:\n  " + "\n  ".join(problems))
    print(f"frozen plan matches ({frozen['frozen_at']}, commit {str(frozen.get('git_commit'))[:12]})")
    hand = hand_items("test")
    template, selections = template_items(reader, "test", LAYERS)
    print(f"test items: hand {len(hand)}, template {len(template)} {selections}", flush=True)
    for item_set, items, extra in (("hand", hand, {}), ("template", template, {"selection": selections})):
        for model in MODELS:
            for version in VERSIONS:
                if finished_test_runs(version, model, item_set):
                    print(f"already run: {item_set} {version} {model}")
                    continue
                run(version, model, item_set, "test", items, reader, {"frozen_at": frozen["frozen_at"]}, extra,
                    verbose=False)


if __name__ == "__main__":
    main()

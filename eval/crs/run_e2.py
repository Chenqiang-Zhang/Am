"""Run a parser over the E2 questions of one split and score it (E2_PLAN.md).

    python -m eval.crs.run_e2 --system N --model qwen2.5:7b-instruct [--split dev] [--only id,id]
    python -m eval.crs.run_e2 --freeze                  write E2_FREEZE.json (本実験の手順 3)
    python -m eval.crs.run_e2 --split test              every system with every model, each once

Each run writes parses.jsonl (per question: the parse, its score and the time it took) and, when it finishes,
manifest.json, under data/eval/e2_pre/ (dev) or data/eval/e2/ (test). The test split runs only when the code,
plan, questions, graph names and models match E2_FREEZE.json, and never twice for a system and model.
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from eval.crs.e2 import QUESTIONS_PATH, load_questions, questions_sha256, score, split_of, summarize

OUT_ROOTS = {"dev": Path("data/eval/e2_pre"), "test": Path("data/eval/e2")}
SYSTEMS = ("N", "L", "C")
MODELS = ("qwen2.5:7b-instruct", "qwen3.5:9b")
FREEZE_PATH = Path("eval/crs/E2_FREEZE.json")
PLAN_PATH = Path("eval/crs/E2_PLAN.md")
CODE_FILES = ("app/api/chat_nlu.py", "app/api/chat_state.py", "app/api/chat_prompts.py", "eval/crs/e2.py",
              "eval/crs/e2_baselines.py", "eval/crs/run_e2.py", "eval/crs/report_e2.py", "eval/stats.py",
              "utils/graph_reader.py")


def make_parser(system: str, model: str, reader):
    from app.api.chat_nlu import load_parser, ollama_complete

    complete = partial(ollama_complete, model=model)
    if system == "N":
        return load_parser(reader, complete=complete).parse
    from eval.crs.e2_baselines import CParser, LParser

    return {"L": LParser, "C": CParser}[system](reader, complete=complete).parse


# ---- the freeze ----

def code_sha256() -> dict[str, str]:
    return {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in CODE_FILES if Path(path).exists()}


def names_sha256(reader) -> str:
    """The names the parsers look up: tag groups, studios and games, with their IDs."""
    from app.api.chat_nlu import graph_entries

    digest = hashlib.sha256()
    for kind, entries in sorted(graph_entries(reader).items()):
        for e in entries:
            digest.update(f"{kind}\t{e.id}\t{e.name}\t{e.note}\n".encode())
    return digest.hexdigest()


def model_digests() -> dict[str, str]:
    from app.api.chat_nlu import EMBED_MODEL, model_digest

    return {name: model_digest(name) for name in (*MODELS, EMBED_MODEL)}


def freeze_record(reader) -> dict:
    return {"code_sha256": code_sha256(), "plan_sha256": hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest(),
            "questions_sha256": questions_sha256(QUESTIONS_PATH), "names_sha256": names_sha256(reader),
            "model_digests": model_digests()}


def freeze_mismatches(frozen: dict, current: dict) -> list[str]:
    problems = [f"code changed: {path}" for path in sorted(set(frozen["code_sha256"]) | set(current["code_sha256"]))
                if frozen["code_sha256"].get(path) != current["code_sha256"].get(path)]
    problems += [f"{key} changed" for key in ("plan_sha256", "questions_sha256", "names_sha256", "model_digests")
                 if frozen.get(key) != current.get(key)]
    return problems


def finished_test_runs(root: Path, system: str, model: str) -> list[Path]:
    runs = []
    for manifest in sorted(root.glob("*/manifest.json")):
        record = json.loads(manifest.read_text())
        if record.get("split") == "test" and record.get("system") == system and record.get("model") == model:
            runs.append(manifest.parent)
    return runs


def git_commit() -> str | None:
    head = Path(".git/HEAD")
    if not head.exists():
        return None
    ref = head.read_text().strip()
    if ref.startswith("ref: "):
        path = Path(".git") / ref[5:]
        return path.read_text().strip() if path.exists() else ref
    return ref


# ---- one run ----

def run(system: str, model: str, split: str, questions: list[dict], reader, freeze: dict | None,
        verbose: bool) -> Path:
    parse = make_parser(system, model, reader)
    out = OUT_ROOTS[split] / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{model.replace(':', '_')}_{system}"
    out.mkdir(parents=True, exist_ok=True)
    scores, errors = [], 0
    with (out / "parses.jsonl").open("w", encoding="utf-8") as file:
        for q in questions:
            started = time.monotonic()
            try:
                result = parse(q["text"])
                parsed = result.model_dump() if hasattr(result, "model_dump") else dict(result)
                error = None
            except Exception as exc:  # a failed parse scores as an empty one
                parsed, error = {}, repr(exc)
                errors += 1
            seconds = time.monotonic() - started
            s = score(q, parsed)
            scores.append(s)
            file.write(json.dumps({"id": q["id"], "category": q["category"], "text": q["text"], "parse": parsed,
                                   "score": s, "seconds": round(seconds, 2), "error": error},
                                  ensure_ascii=False) + "\n")
            if verbose:
                print(f"{'ok' if s['exact'] else '--'} {q['id']:9s} F1 {s['f1']:.2f}  {seconds:5.1f}s  {q['text']}")
                if not s["exact"]:
                    print(f"     parse {json.dumps({k: v for k, v in parsed.items() if v}, ensure_ascii=False)}")
    manifest = {"experiment": "E2" if split == "test" else "E2-pre", "split": split, "system": system,
                "model": model, "questions": len(questions), "questions_sha256": questions_sha256(),
                "errors": errors, "git_commit": git_commit(), "code_sha256": code_sha256(), "freeze": freeze,
                "made": datetime.now(timezone.utc).isoformat(), "summary": summarize(scores)}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"{system} {model}: exact {manifest['summary']['exact']:.3f}  micro F1 "
          f"{manifest['summary']['micro_f1']:.3f}  errors {errors}  wrote {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--only", help="comma-separated question ids (dev only)")
    parser.add_argument("--freeze", action="store_true", help="write E2_FREEZE.json and stop")
    args = parser.parse_args()

    from utils.graph_reader import GraphReader

    reader = GraphReader()
    if args.freeze:
        record = {**freeze_record(reader), "frozen_at": datetime.now(timezone.utc).isoformat(),
                  "git_commit": git_commit()}
        FREEZE_PATH.write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {FREEZE_PATH}")
        return

    questions = load_questions()
    split = split_of(questions)
    chosen = [q for q in questions if split[q["id"]] == args.split]
    if args.split == "dev":
        if args.system is None:
            raise SystemExit("--system is required on dev")
        if args.only:
            wanted = set(args.only.split(","))
            chosen = [q for q in chosen if q["id"] in wanted]
        run(args.system, args.model, "dev", chosen, reader, None, verbose=True)
        return

    if args.only or args.system:
        raise SystemExit("the test split runs every system with every model, on every test question")
    if not FREEZE_PATH.exists():
        raise SystemExit(f"{FREEZE_PATH} is missing: freeze the plan first (E2_PLAN.md, 本実験の手順)")
    frozen = json.loads(FREEZE_PATH.read_text())
    problems = freeze_mismatches(frozen, freeze_record(reader))
    if problems:
        raise SystemExit("the frozen plan does not match:\n  " + "\n  ".join(problems))
    print(f"frozen plan matches ({frozen['frozen_at']}, commit {str(frozen.get('git_commit'))[:12]})")
    pending = [(m, s) for m in MODELS for s in SYSTEMS if not finished_test_runs(OUT_ROOTS["test"], s, m)]
    if not pending:
        raise SystemExit("every system and model has already run on test")
    for model, system in pending:
        run(system, model, "test", chosen, reader, {"frozen_at": frozen["frozen_at"]}, verbose=False)


if __name__ == "__main__":
    main()

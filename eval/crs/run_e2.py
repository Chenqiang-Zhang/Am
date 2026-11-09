"""Run a parser over the E2 questions of one split and score it (E2_PLAN.md).

    python -m eval.crs.run_e2 --system N [--split dev] [--only id,id]

Writes parses.jsonl (one line per question: the parse, its score and the time it took) and summary.json under
data/eval/e2_pre/<time>_<system>/. The test split is refused until the plan is frozen.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from eval.crs.e2 import load_questions, questions_sha256, score, split_of, summarize

OUT_ROOT = Path("data/eval/e2_pre")
SYSTEMS = ("N", "L", "C")


def make_parser(system: str, reader):
    if system == "N":
        from app.api.chat_nlu import NLU_MODEL, load_parser

        return load_parser(reader).parse, {"model": NLU_MODEL}
    from eval.crs.e2_baselines import CParser, LParser, info

    parser = {"L": LParser, "C": CParser}[system](reader)
    return parser.parse, info()


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--system", choices=SYSTEMS, required=True)
    args.add_argument("--split", choices=("dev", "test"), default="dev")
    args.add_argument("--only", help="comma-separated question ids")
    args = args.parse_args()
    if args.split == "test":
        raise SystemExit("the test split is used once, after the plan is frozen (E2_PLAN.md, 本実験の手順)")

    from utils.graph_reader import GraphReader

    questions = load_questions()
    split = split_of(questions)
    chosen = [q for q in questions if split[q["id"]] == args.split]
    if args.only:
        wanted = set(args.only.split(","))
        chosen = [q for q in chosen if q["id"] in wanted]
    parse, info = make_parser(args.system, GraphReader())

    out = OUT_ROOT / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{args.system}"
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    with (out / "parses.jsonl").open("w", encoding="utf-8") as file:
        for q in chosen:
            started = time.monotonic()
            try:
                result = parse(q["text"])
                parsed = result.model_dump() if hasattr(result, "model_dump") else dict(result)
                error = None
            except Exception as exc:  # a failed parse scores as an empty one
                parsed, error = {}, repr(exc)
            seconds = time.monotonic() - started
            s = score(q, parsed)
            scores.append(s)
            file.write(json.dumps({"id": q["id"], "text": q["text"], "parse": parsed, "score": s,
                                   "seconds": round(seconds, 2), "error": error}, ensure_ascii=False) + "\n")
            mark = "ok" if s["exact"] else "--"
            print(f"{mark} {q['id']:9s} F1 {s['f1']:.2f}  {seconds:5.1f}s  {q['text']}")
            if not s["exact"]:
                extras = {f: s[f]["extra"] for f in ("include", "exclude", "anchors") if s[f]["extra"]}
                missing = {f: s[f]["fn"] for f in ("include", "exclude", "anchors") if s[f]["fn"]}
                print(f"     parse {json.dumps({k: v for k, v in parsed.items() if v}, ensure_ascii=False)}")
                print(f"     extra {extras} missing {missing} relation_ok {s['relation_ok']} "
                      f"price_ok {s['price_ok']} ask_back {s['ask_back']}")
    summary = {"system": args.system, "split": args.split, **info, "questions_sha256": questions_sha256(),
               "summary": summarize(scores)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

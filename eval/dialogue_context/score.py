"""Score context-understanding predictions against the cases of eval/dialogue_context.

Predictions are JSON Lines, one object per case. run_cases.py writes them, and a prototype may write its own:

  {"id": "pushback-01",
   "state_after": {"include": ["tag:co_op"], "exclude": [], "anchors": ["620"], "relation": "similar",
                   "max_price": null, "min_price": 10.0},
   "sent": {"answer": {"key": "price:10", "answer": "no"}, "text": "遊ばないよ"},
   "seconds": 3.21,
   "error": null}

  id           the case's id.
  state_after  the conditions after the turn. include and exclude are attribute keys ("tag:horror",
               "studio:valve"; a tentative include key counts as included), anchors are Game.appid strings,
               max_price and min_price numbers or null; relation is recorded but not scored. A missing list counts
               as empty and a missing price as null. null when the turn failed.
  sent         what the screen sent besides state and lang: {"text"}, or {"answer": {"key", "answer"}} with or
               without "text" (a prototype may put whatever its request held). Shown in the failure list only.
  seconds      the turn's time in seconds (reported as mean / max over the cases without an error).
  error        null, or a string when the turn failed: the case fails and no harm is counted for it.
  extra        optional, free form. run_cases.py puts there the parser's reading ("after": {"read": ...}), the
               next question and the question the screen was given; the failure list shows the reading.
  An id may appear more than once (run_cases.py --resume appends): its last line counts. A case with no
  prediction fails as "missing".

A case passes when its expect, or any one of expect.alternatives, holds for state_after. Each alternative is an
outcome of its own: a field it leaves out is not checked (score.py warns when an alternative leaves out a field the
main expect checks). The fields of an outcome:
  include, exclude, anchors                     the exact final set, order-free
  include_has, exclude_has, anchors_has         must be present
  include_not, exclude_not, anchors_not         must be absent
  max_price, min_price                          a number, null, or "same" (as in the case's state)
Cases marked "ambiguous": true are scored apart from the rest, overall and per category.

Harms, counted on the failed cases that are not ambiguous. Each counts only when every acceptable outcome (the
expect and each alternative) makes it one, so that a reading some outcome allows is never called a harm:
  lost         a key, anchor or price of the state before the turn that the outcome keeps (in its exact set or
               *_has; for a price, "same" or the same number), but that the run dropped
  wrong_add    an include / exclude key or anchor the run added (not in the state before) that the outcome does not
               allow: outside its exact set, or in its *_not list
  wrong_price  a price the run changed where the outcome says "same", or set to a value other than the outcome's
               (a kept price the run only dropped is "lost")
A failed case can have none of them: a change the run did not make is a miss, not a harm. The tables show for each
harm the number of cases with it, and the number of items in parentheses.

usage:
  python eval/dialogue_context/score.py --cases eval/dialogue_context/cases.jsonl \\
      --pred old=<runs>/old-qwen2.5.jsonl [--pred kw=<runs>/kw-qwen2.5.jsonl ...] [--failures all|none|N] [--json]
--json prints the whole result as one JSON object instead of the text report.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

SETS = ("include", "exclude", "anchors")
PRICES = ("max_price", "min_price")
OUTCOME_FIELDS = {*SETS, *(f"{side}_has" for side in SETS), *(f"{side}_not" for side in SETS), *PRICES}
EXPECT_FIELDS = OUTCOME_FIELDS | {"alternatives"}
HARMS = ("lost", "wrong_add", "wrong_price")


# ---- reading the files ----

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{number}: not JSON ({error})")
    return rows


def price(value):
    """A price as a float, null as None, "same" kept."""
    if value is None or value == "same":
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"not a price: {value!r}")
    return float(value)


def conditions(state: dict | None) -> dict:
    """include / exclude / anchors as sets of strings and the prices, from a case's state or a state_after."""
    state = state or {}
    result = {side: {str(item) for item in state.get(side) or []} for side in SETS}
    for field in PRICES:
        result[field] = price(state.get(field))
    return result


def outcome(raw: dict) -> dict:
    """An expect or an alternative, with sets of strings and float prices."""
    result = {}
    for field, value in raw.items():
        if field in PRICES:
            result[field] = price(value)
        elif field in OUTCOME_FIELDS:
            result[field] = {str(item) for item in value or []}
    return result


def load_cases(path: Path) -> tuple[list[dict], list[str]]:
    cases, warnings, seen = [], [], set()
    for number, case in enumerate(read_jsonl(path), 1):
        name = case.get("id") or f"line {number}"
        if not case.get("id"):
            raise SystemExit(f"{path}: case on line {number} has no id")
        if case["id"] in seen:
            raise SystemExit(f"{path}: id {case['id']} is used twice")
        seen.add(case["id"])
        expect = case.get("expect") or {}
        unknown = sorted(set(expect) - EXPECT_FIELDS)
        if unknown:
            warnings.append(f"{name}: expect fields not scored: {', '.join(unknown)}")
        try:
            main = outcome(expect)
            alternatives = [outcome(alternative) for alternative in expect.get("alternatives") or []]
            before = conditions(case.get("state"))
        except (ValueError, TypeError, AttributeError) as error:
            raise SystemExit(f"{path}: case {name}: {error}")
        if not main:
            warnings.append(f"{name}: the expect checks nothing (the case always passes)")
        for i, alternative in enumerate(expect.get("alternatives") or [], 1):
            unknown = sorted(set(alternative) - OUTCOME_FIELDS)
            if unknown:
                warnings.append(f"{name}: alternative {i} fields not scored: {', '.join(unknown)}")
            open_fields = sorted(field for field in set(main) - set(alternatives[i - 1])
                                 if not (field.endswith(("_has", "_not")) and field.rsplit("_", 1)[0] in alternative))
            if open_fields:
                warnings.append(f"{name}: alternative {i} does not check {', '.join(open_fields)}, which the expect does")
        cases.append({**case, "_outcomes": [main, *alternatives], "_before": before})
    return cases, warnings


def load_predictions(path: Path) -> dict[str, dict]:
    predictions = {}
    for number, record in enumerate(read_jsonl(path), 1):
        if not isinstance(record, dict) or "id" not in record:
            raise SystemExit(f"{path}:{number}: a prediction needs an id")
        predictions[str(record["id"])] = record  # the last line of an id counts
    return predictions


# ---- checking one case ----

def same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, abs_tol=1e-6)


def show_price(value) -> str:
    return "null" if value is None else f"{value:g}"


def show_set(items) -> str:
    return "[" + ", ".join(sorted(items)) + "]"


def violations(want: dict, before: dict, after: dict) -> list[str]:
    """How state_after breaks one outcome (empty: it holds)."""
    found = []
    for side in SETS:
        got = after[side]
        if side in want and got != want[side]:
            missing, extra = want[side] - got, got - want[side]
            found.append(f"{side} should be exactly {show_set(want[side])}: "
                         + "; ".join(part for part in (f"missing {show_set(missing)}" if missing else "",
                                                       f"extra {show_set(extra)}" if extra else "") if part))
        for item in sorted(want.get(f"{side}_has", set()) - got):
            found.append(f"{side} lacks {item}")
        for item in sorted(want.get(f"{side}_not", set()) & got):
            found.append(f"{side} has {item}")
    for field in PRICES:
        if field in want:
            target = before[field] if want[field] == "same" else want[field]
            if not same(after[field], target):
                found.append(f"{field} should be {show_price(target)}{' (same)' if want[field] == 'same' else ''},"
                             f" got {show_price(after[field])}")
    return found


def harms_of(want: dict, before: dict, after: dict) -> dict[str, dict[str, str]]:
    """The harms under one outcome: {harm: {item: description}}."""
    harms: dict[str, dict[str, str]] = {harm: {} for harm in HARMS}
    for side in SETS:
        exact = want.get(side)
        kept = (exact or set()) | want.get(f"{side}_has", set())
        for item in sorted((before[side] & kept) - after[side]):
            harms["lost"][f"{side}:{item}"] = f"{side} lost {item}"
        for item in sorted(after[side] - before[side]):
            if (exact is not None and item not in exact) or item in want.get(f"{side}_not", set()):
                harms["wrong_add"][f"{side}:{item}"] = f"{side} added {item}"
    for field in PRICES:
        if field not in want:
            continue
        old, new = before[field], after[field]
        target = old if want[field] == "same" else want[field]
        if same(new, target) or same(new, old):
            continue
        change = f"{field} {show_price(old)} -> {show_price(new)}"
        if new is None and old is not None and same(target, old):
            harms["lost"][field] = change
        else:
            harms["wrong_price"][field] = change + ("" if want[field] == "same" else f" (gold {show_price(target)})")
    return harms


def judge(case: dict, record: dict | None) -> dict:
    """pass / fail / error / missing for one case and run, with the main expect's violations and the harms."""
    if record is None:
        return {"status": "missing", "violations": [], "harms": {harm: [] for harm in HARMS}}
    if record.get("error") or record.get("state_after") is None:
        return {"status": "error", "error": record.get("error") or "no state_after", "violations": [],
                "harms": {harm: [] for harm in HARMS}}
    try:
        after = conditions(record["state_after"])
    except (ValueError, TypeError, AttributeError) as error:
        return {"status": "error", "error": f"bad state_after: {error}", "violations": [],
                "harms": {harm: [] for harm in HARMS}}
    before = case["_before"]
    broken = [violations(want, before, after) for want in case["_outcomes"]]
    passed = any(not found for found in broken)
    result = {"status": "pass" if passed else "fail", "violations": broken[0],
              "alternatives": broken[1:], "harms": {harm: [] for harm in HARMS}}
    if not passed:
        each = [harms_of(want, before, after) for want in case["_outcomes"]]
        for harm in HARMS:
            items = [item for item in each[0][harm] if all(harmful(other, item) for other in each[1:])]
            result["harms"][harm] = [each[0][harm][item] for item in items]
    return result


def harmful(harms: dict[str, dict[str, str]], item: str) -> bool:
    """Whether `item` is a harm of any kind under an outcome (a price may be "lost" under one, "wrong_price" under
    another)."""
    return any(item in harms[harm] for harm in HARMS)


# ---- the report ----

def summarize(cases: list[dict], results: dict[str, dict[str, dict]], predictions: dict[str, dict]) -> dict:
    counts = {"pass": 0, "total": 0, "failed": 0, "errors": 0, "missing": 0,
              "by_category": defaultdict(lambda: {"pass": 0, "total": 0}),
              "ambiguous": {"pass": 0, "total": 0, "by_category": defaultdict(lambda: {"pass": 0, "total": 0})},
              "harms": {harm: {"cases": 0, "items": 0} for harm in HARMS}}
    seconds = []
    for case in cases:
        result = results[case["id"]]
        group = counts["ambiguous"] if case.get("ambiguous") else counts
        category = case.get("category") or "-"
        passed = result["status"] == "pass"
        for bucket in (group, group["by_category"][category]):
            bucket["total"] += 1
            bucket["pass"] += passed
        if result["status"] == "error":
            counts["errors"] += 1
        elif result["status"] == "missing":
            counts["missing"] += 1
        if not case.get("ambiguous") and not passed:
            counts["failed"] += 1
            for harm in HARMS:
                if result["harms"][harm]:
                    counts["harms"][harm]["cases"] += 1
                    counts["harms"][harm]["items"] += len(result["harms"][harm])
        record = predictions.get(case["id"])
        if record and not record.get("error") and isinstance(record.get("seconds"), (int, float)):
            seconds.append(float(record["seconds"]))
    counts["rate"] = round(counts["pass"] / counts["total"], 4) if counts["total"] else None
    counts["by_category"] = dict(sorted(counts["by_category"].items()))
    counts["ambiguous"]["by_category"] = dict(sorted(counts["ambiguous"]["by_category"].items()))
    counts["seconds"] = {"n": len(seconds), "mean": round(sum(seconds) / len(seconds), 3) if seconds else None,
                         "max": round(max(seconds), 3) if seconds else None}
    known = {case["id"] for case in cases}
    counts["unknown_ids"] = sorted(set(predictions) - known)
    return counts


def ratio(bucket: dict, percent: bool = False) -> str:
    if not bucket["total"]:
        return "-"
    text = f"{bucket['pass']}/{bucket['total']}"
    return text + (f" {100 * bucket['pass'] / bucket['total']:.0f}%" if percent else "")


def table(rows: list[tuple[str, list[str]]], labels: list[str]) -> str:
    head = max(len(name) for name, _ in rows)
    widths = [max([len(label)] + [len(values[i]) for _, values in rows]) for i, label in enumerate(labels)]
    lines = [" " * head + "  " + "  ".join(label.rjust(width) for label, width in zip(labels, widths))]
    for name, values in rows:
        lines.append(name.ljust(head) + "  " + "  ".join(value.rjust(width) for value, width in zip(values, widths)))
    return "\n".join(lines)


def show_sent(sent) -> str:
    if not isinstance(sent, dict) or not sent:
        return "-" if not sent else json.dumps(sent, ensure_ascii=False)
    parts = []
    answer = sent.get("answer")
    if isinstance(answer, dict):
        parts.append(f"answer {answer.get('key')}={answer.get('answer')}")
    if sent.get("text") is not None:
        parts.append(f"text「{sent['text']}」")
    parts += [f"{key} {json.dumps(value, ensure_ascii=False)}" for key, value in sent.items()
              if key not in ("answer", "text")]
    return " + ".join(parts)


def show_conditions(state: dict) -> str:
    parts = [f"{side} {show_set(state[side])}" for side in SETS if state[side]]
    parts += [f"{field} {show_price(state[field])}" for field in PRICES if state[field] is not None]
    return ", ".join(parts) or "(no conditions)"


def show_read(record: dict) -> str | None:
    read = ((record.get("extra") or {}).get("after") or {}).get("read")
    if not isinstance(read, dict):
        return None
    parts = [f"{key} {show_set(read[key])}" for key in ("include", "exclude", "anchors", "retracted",
                                                         "retracted_anchors") if read.get(key)]
    if read.get("max_price") is not None:
        parts.append(f"max_price {show_price(read['max_price'])}")
    if read.get("unmatched"):
        parts.append("unmatched " + ", ".join(f"「{word}」" for word in read["unmatched"]))
    return ", ".join(parts) or "nothing"


def failure_text(case: dict, label: str, result: dict, record: dict | None) -> list[str]:
    tags = [case.get("category") or "-", case.get("lang") or "-"] + (["ambiguous"] if case.get("ambiguous") else [])
    lines = [f"{case['id']}  [{', '.join(tags)}]  {result['status'].upper()}"
             + (f"  (pending {case['pending_question']})" if case.get("pending_question") else "")]
    lines.append(f"  message 「{case.get('message')}」")
    lines.append(f"  before  {show_conditions(case['_before'])}")
    if record is not None:
        lines.append(f"  sent    {show_sent(record.get('sent'))}")
    if result["status"] == "error":
        lines.append(f"  error   {result.get('error')}")
    elif result["status"] == "fail":
        lines.append(f"  after   {show_conditions(conditions(record['state_after']))}")
        read = show_read(record)
        if read is not None:
            lines.append(f"  read    {read}")
        for item in result["violations"]:
            lines.append(f"  - {item}")
        for i, found in enumerate(result.get("alternatives") or [], 1):
            lines.append(f"  - alternative {i}: " + "; ".join(found))
        harms = [f"{harm}: {', '.join(items)}" for harm, items in result["harms"].items() if items]
        if harms and not case.get("ambiguous"):
            lines.append("  harms   " + " | ".join(harms))
    if case.get("why"):
        lines.append(f"  why     {case['why']}")
    return lines


def report(cases_path: Path, cases: list[dict], warnings: list[str], runs: dict, failures: str) -> str:
    labels = list(runs)
    scored = [case for case in cases if not case.get("ambiguous")]
    out = [f"cases: {len(cases)} in {cases_path} ({len(scored)} scored, {len(cases) - len(scored)} ambiguous)"]
    for label, run in runs.items():
        meta = run["meta"] or {}
        about = ", ".join(part for part in (
            f"{meta['repo']} @ {(meta.get('commit') or '?')[:7]}" if meta.get("repo") else "",
            f"screen {meta['screen']}" if meta.get("screen") else ("adapter" if meta.get("adapter") else ""),
            f"model {meta['model']}" if meta.get("model") else "") if part)
        out.append(f"run {label}: {run['path']} ({len(run['predictions'])} predictions{'; ' + about if about else ''})")
        if run["summary"]["unknown_ids"]:
            out.append(f"  predictions for ids not in the cases: {', '.join(run['summary']['unknown_ids'])}")
    for warning in warnings:
        out.append(f"warning: {warning}")

    summaries = [runs[label]["summary"] for label in labels]
    rows = [(f"pass ({len(scored)})", [ratio(s, True) for s in summaries])]
    categories = sorted({case.get("category") or "-" for case in scored})
    for category in categories:
        size = sum(1 for case in scored if (case.get("category") or "-") == category)
        rows.append((f"  {category} ({size})", [ratio(s["by_category"].get(category, {"pass": 0, "total": 0}))
                                                for s in summaries]))
    ambiguous = [case for case in cases if case.get("ambiguous")]
    if ambiguous:
        rows.append((f"ambiguous ({len(ambiguous)})", [ratio(s["ambiguous"], True) for s in summaries]))
        for category in sorted({case.get("category") or "-" for case in ambiguous}):
            size = sum(1 for case in ambiguous if (case.get("category") or "-") == category)
            rows.append((f"  {category} ({size})",
                         [ratio(s["ambiguous"]["by_category"].get(category, {"pass": 0, "total": 0}))
                          for s in summaries]))
    rows.append(("failed, of the scored", [str(s["failed"]) for s in summaries]))
    for harm in HARMS:
        rows.append((f"  {harm}", [f"{s['harms'][harm]['cases']} ({s['harms'][harm]['items']})" for s in summaries]))
    rows.append(("errors / missing", [f"{s['errors']} / {s['missing']}" for s in summaries]))
    rows.append(("seconds mean / max", [f"{s['seconds']['mean']:.1f} / {s['seconds']['max']:.1f}"
                                        if s["seconds"]["n"] else "-" for s in summaries]))
    out += ["", table(rows, labels)]

    if len(labels) > 1:
        differ = [case for case in cases
                  if len({runs[label]["results"][case["id"]]["status"] for label in labels}) > 1]
        out += ["", f"cases where the runs differ: {len(differ)}"]
        if differ:
            width = max(len(case["id"]) for case in differ)
            out.append(" " * width + "  " + "  ".join(f"{label:>7}" for label in labels))
            for case in differ:
                marks = [runs[label]["results"][case["id"]]["status"] for label in labels]
                out.append(case["id"].ljust(width) + "  " + "  ".join(f"{mark:>7}" for mark in marks)
                           + ("  (ambiguous)" if case.get("ambiguous") else ""))

    if failures != "none":
        limit = None if failures == "all" else int(failures)
        for label in labels:
            run = runs[label]
            failed = [case for case in cases if run["results"][case["id"]]["status"] != "pass"]
            out += ["", f"== {label}: {len(failed)} not passed" + (f" (first {limit} shown)" if limit is not None
                                                                     and len(failed) > limit else "")]
            for case in failed[:limit]:
                out += failure_text(case, label, run["results"][case["id"]], run["predictions"].get(case["id"]))
    return "\n".join(out)


def as_json(cases_path: Path, cases: list[dict], warnings: list[str], runs: dict) -> dict:
    return {
        "cases": {"path": str(cases_path), "total": len(cases),
                  "scored": sum(1 for case in cases if not case.get("ambiguous")),
                  "ambiguous": sum(1 for case in cases if case.get("ambiguous")), "warnings": warnings},
        "runs": {label: {"path": str(run["path"]), "meta": run["meta"], **run["summary"]}
                 for label, run in runs.items()},
        "results": [
            {"id": case["id"], "category": case.get("category"), "lang": case.get("lang"),
             "ambiguous": bool(case.get("ambiguous")),
             "runs": {label: {**run["results"][case["id"]],
                              "state_after": (run["predictions"].get(case["id"]) or {}).get("state_after"),
                              "sent": (run["predictions"].get(case["id"]) or {}).get("sent"),
                              "seconds": (run["predictions"].get(case["id"]) or {}).get("seconds")}
                      for label, run in runs.items()}}
            for case in cases],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score context-understanding predictions (see the docstring).")
    parser.add_argument("--cases", required=True, help="cases JSON Lines")
    parser.add_argument("--pred", action="append", required=True, metavar="LABEL=PATH", help="predictions to score")
    parser.add_argument("--failures", default="all", help="failures to list per run: all (default), none or a number")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args()
    if args.failures not in ("all", "none") and not args.failures.isdigit():
        parser.error("--failures wants all, none or a number")

    cases_path = Path(args.cases)
    cases, warnings = load_cases(cases_path)
    runs = {}
    for item in args.pred:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            parser.error(f"--pred wants LABEL=PATH, got {item!r}")
        if label in runs:
            parser.error(f"label {label} is used twice")
        path = Path(path)
        predictions = load_predictions(path)
        meta_path = path.with_name(path.name + ".meta.json")
        meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else None
        results = {case["id"]: judge(case, predictions.get(case["id"])) for case in cases}
        runs[label] = {"path": path, "meta": meta, "predictions": predictions, "results": results,
                       "summary": summarize(cases, results, predictions)}
    if args.json:
        json.dump(as_json(cases_path, cases, warnings, runs), sys.stdout, ensure_ascii=False, indent=1)
        print()
    else:
        print(report(cases_path, cases, warnings, runs, args.failures))
    return 0


if __name__ == "__main__":
    sys.exit(main())

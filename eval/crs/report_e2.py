"""The E2 report: the plan's tests over finished run_e2 outputs (E2_PLAN.md, 統計).

    python -m eval.crs.report_e2 [--root data/eval/e2]

Reads every finished run under the root (one per system and model) and gives:
  - summary: each system and model's exact match, micro F1, per-field F1, relation and price accuracy, ask-back.
  - main: per model, N vs L in exact match (McNemar's exact test) and in per-question F1 (Wilcoxon, with a
    paired bootstrap interval). The four tests are Holm-adjusted together.
  - against C: the same tests for N vs C, for reference (no correction).
  - by category: exact match per system, model and kind of question. Descriptive.
Questions are the unit. Writes the report as JSON under data/eval/e2_reports/ and prints it.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from eval.stats import holm, mcnemar_exact, paired_bootstrap_ci, wilcoxon_signed_rank

OUT_ROOT = Path("data/eval/e2_reports")


def load_runs(root: Path) -> dict[tuple[str, str], dict]:
    """(system, model) -> {"manifest", "rows"}; a pair that ran twice is refused."""
    runs: dict[tuple[str, str], dict] = {}
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        key = (manifest["system"], manifest["model"])
        if key in runs:
            raise SystemExit(f"{key} ran more than once under {root}")
        rows = [json.loads(line) for line in (manifest_path.parent / "parses.jsonl").open(encoding="utf-8")]
        runs[key] = {"manifest": manifest, "rows": rows, "path": str(manifest_path.parent)}
    return runs


def compare(a: list[dict], b: list[dict]) -> dict:
    """Paired tests of system a against system b over the same questions."""
    by_id = {r["id"]: r["score"] for r in b}
    pairs = [(r["score"], by_id[r["id"]]) for r in a if r["id"] in by_id]
    only_a = sum(x["exact"] and not y["exact"] for x, y in pairs)
    only_b = sum(y["exact"] and not x["exact"] for x, y in pairs)
    differences = [x["f1"] - y["f1"] for x, y in pairs]
    _, wilcoxon_p = wilcoxon_signed_rank(differences)
    low, high = paired_bootstrap_ci(differences)
    exact_a = sum(x["exact"] for x, _ in pairs) / len(pairs)
    exact_b = sum(y["exact"] for _, y in pairs) / len(pairs)
    return {
        "questions": len(pairs),
        "exact": {"a": exact_a, "b": exact_b, "difference": exact_a - exact_b, "only_a": only_a, "only_b": only_b,
                  "mcnemar_p": mcnemar_exact(only_a, only_b)},
        "f1": {"difference": sum(differences) / len(differences), "ci95": [low, high], "wilcoxon_p": wilcoxon_p},
    }


def report(runs: dict[tuple[str, str], dict]) -> dict:
    models = sorted({model for _, model in runs})
    result: dict = {"summary": {}, "main": {}, "against_c": {}, "by_category": {}}
    for (system, model), run in sorted(runs.items()):
        result["summary"][f"{system} {model}"] = run["manifest"]["summary"]
        counts: dict[str, list[bool]] = {}
        for row in run["rows"]:
            counts.setdefault(row["category"], []).append(row["score"]["exact"])
        result["by_category"][f"{system} {model}"] = {c: sum(v) / len(v) for c, v in counts.items()}
    p_values = {}
    for model in models:
        if ("N", model) in runs and ("L", model) in runs:
            test = compare(runs[("N", model)]["rows"], runs[("L", model)]["rows"])
            result["main"][model] = test
            p_values[f"{model} exact"] = test["exact"]["mcnemar_p"]
            p_values[f"{model} f1"] = test["f1"]["wilcoxon_p"]
        if ("N", model) in runs and ("C", model) in runs:
            result["against_c"][model] = compare(runs[("N", model)]["rows"], runs[("C", model)]["rows"])
    adjusted = holm(p_values)
    for model, test in result["main"].items():
        test["exact"]["holm_p"] = adjusted[f"{model} exact"]
        test["f1"]["holm_p"] = adjusted[f"{model} f1"]
    return result


def print_report(result: dict) -> None:
    print("summary")
    for name, s in result["summary"].items():
        fields = " ".join(f"{k} {v:.2f}" for k, v in s["by_field_f1"].items())
        rel = "n/a" if s["relation_accuracy"] is None else f"{s['relation_accuracy']:.2f}"
        ask = [("n/a" if s[k] is None else f"{s[k]:.2f}") for k in ("ask_back_recall", "ask_back_precision")]
        print(f"  {name:26s} exact {s['exact']:.3f}  F1 {s['micro_f1']:.3f}  [{fields}]  relation {rel}  "
              f"price {s['price_accuracy']:.2f}  ask-back R {ask[0]} P {ask[1]}")
    for title, key in (("main: N vs L (Holm over the four)", "main"), ("against C (reference)", "against_c")):
        print(f"\n{title}")
        for model, t in result[key].items():
            e, f = t["exact"], t["f1"]
            holm_e = f" Holm {e['holm_p']:.4f}" if "holm_p" in e else ""
            holm_f = f" Holm {f['holm_p']:.4f}" if "holm_p" in f else ""
            print(f"  {model:22s} exact {e['a']:.3f} vs {e['b']:.3f} ({e['only_a']}/{e['only_b']}) "
                  f"McNemar p {e['mcnemar_p']:.4f}{holm_e}")
            print(f"  {'':22s} F1 diff {f['difference']:+.3f} [{f['ci95'][0]:+.3f}, {f['ci95'][1]:+.3f}] "
                  f"Wilcoxon p {f['wilcoxon_p']:.4f}{holm_f}")
    print("\nby category (exact match)")
    for name, cats in result["by_category"].items():
        print(f"  {name:26s} " + " ".join(f"{c} {v:.2f}" for c, v in cats.items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/eval/e2"))
    args = parser.parse_args()
    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"no finished runs under {args.root}")
    splits = {run["manifest"]["split"] for run in runs.values()}
    if len(splits) > 1:
        raise SystemExit(f"runs from different splits: {sorted(splits)}")
    result = report(runs)
    result["inputs"] = {f"{s} {m}": {"run": run["path"], "git_commit": run["manifest"]["git_commit"],
                                     "errors": run["manifest"]["errors"], "freeze": run["manifest"]["freeze"]}
                        for (s, m), run in runs.items()}
    result["made"] = datetime.now(timezone.utc).isoformat()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{splits.pop()}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print_report(result)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

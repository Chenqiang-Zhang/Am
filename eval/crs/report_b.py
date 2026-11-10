"""The B-layer report: the plan's tests over finished B-layer runs of run_e1 (B_PLAN.md, B_TIER_PLAN.md).

    python -m eval.crs.report_b [--root data/eval/b]
    python -m eval.crs.report_b --root data/eval/b_tier     # the G-tier experiment

Reads every finished run under the root (one per layer and parse model) and gives:
  - main: in each run, SR@5 from the parsed opening for each main pair: G vs V-entropy in the B layer, and
    G-tier vs G and G-tier vs V-entropy when the runs have G-tier. All of them are Holm-adjusted together.
  - same opening: the main pairs from the true opening too (descriptive; G-tier should equal G there).
  - cost of parsing: per group, SR@5 from the parsed opening minus SR@5 from the true one (descriptive).
  - parsing: the share of openings parsed exactly as intended, and SR@1, hDCG and the same tests in the
    dialogues whose opening was parsed exactly or not (descriptive).
Users are the unit: each value is a user's mean over seeds, with a paired bootstrap interval and Wilcoxon's p.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from eval.crs.run_e1 import METRICS
from eval.stats import holm, paired_bootstrap_ci, wilcoxon_signed_rank

PAIR = ("G", "V-entropy")
TIER = "G-tier100"
TIER_PAIRS = ((TIER, "G"), (TIER, "V-entropy"))
GROUPS = ("G", "G-static", "V-entropy", "V-static", "P")


def main_pairs(dialogues: list[dict]) -> tuple[tuple[str, str], ...]:
    return TIER_PAIRS if any(d["group"] == TIER for d in dialogues) else (PAIR,)


def pair_name(pair: tuple[str, str]) -> str:
    return f"{pair[0]} vs {pair[1]}"


def user_means(dialogues: list[dict], group: str, metric: str, mode: str) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for d in dialogues:
        if d["group"] == group and d["opening_mode"] == mode:
            values.setdefault(d["player_id"], []).append(METRICS[metric](d))
    return {player: sum(v) / len(v) for player, v in values.items()}


def test(differences: list[float]) -> dict:
    if not differences:
        return {"users": 0, "mean": None, "ci95": None, "wilcoxon_p": None}
    _, p = wilcoxon_signed_rank(differences)
    low, high = paired_bootstrap_ci(differences)
    return {"users": len(differences), "mean": sum(differences) / len(differences), "ci95": [low, high],
            "wilcoxon_p": p}


def paired(a: dict[str, float], b: dict[str, float]) -> dict:
    return test([a[p] - b[p] for p in sorted(a) if p in b])


def run_report(dialogues: list[dict]) -> dict:
    pairs = main_pairs(dialogues)
    result = {"main": {}, "exact_opening": {}, "rates": {}, "cost": {}, "by_parse": {}}
    for a, b in pairs:
        for key, mode in (("main", "parsed"), ("exact_opening", "exact")):
            result[key][pair_name((a, b))] = paired(user_means(dialogues, a, "SR@5", mode),
                                                    user_means(dialogues, b, "SR@5", mode))
    groups = list(GROUPS) + sorted({d["group"] for d in dialogues} - set(GROUPS))
    for group in groups:
        parsed = user_means(dialogues, group, "SR@5", "parsed")
        exact = user_means(dialogues, group, "SR@5", "exact")
        if not parsed:
            continue
        result["rates"][group] = {
            mode: {metric: (sum(m.values()) / len(m)) if m else None
                   for metric in ("SR@1", "SR@5", "hDCG@(5,10)")
                   for m in [user_means(dialogues, group, metric, mode)]}
            for mode in ("parsed", "exact")}
        result["cost"][group] = paired(parsed, exact)
    for name, wanted in (("parsed_exactly", True), ("parsed_wrongly", False)):
        part = [d for d in dialogues if d["opening_mode"] == "parsed" and d["parse_exact"] is wanted]
        result["by_parse"][name] = {"dialogues": sum(d["group"] == pairs[0][0] for d in part)}
        for a, b in pairs:
            result["by_parse"][name][pair_name((a, b)) + " SR@5"] = paired(
                user_means(part, a, "SR@5", "parsed"), user_means(part, b, "SR@5", "parsed"))
    return result


def report(runs: dict[str, dict]) -> dict:
    result = {name: run_report(run["dialogues"]) for name, run in runs.items()}
    adjusted = holm({(name, pair): t["wilcoxon_p"] for name, r in result.items() for pair, t in r["main"].items()
                     if t["wilcoxon_p"] is not None})
    for name, r in result.items():
        for pair, t in r["main"].items():
            t["holm_p"] = adjusted.get((name, pair))
        r["parsing"] = runs[name]["manifest"].get("parsing")
    return result


def load_runs(root: Path) -> dict[str, dict]:
    runs = {}
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        if not manifest.get("parse_model"):
            continue
        name = f"{manifest['layer']} {manifest['parse_model']}"
        if name in runs:
            raise SystemExit(f"{name} ran more than once under {root}")
        dialogues = [json.loads(line) for line in (manifest_path.parent / "dialogues.jsonl").open(encoding="utf-8")]
        runs[name] = {"manifest": manifest, "dialogues": dialogues, "path": str(manifest_path.parent)}
    return runs


def fmt(t: dict) -> str:
    if t["mean"] is None:
        return "n/a"
    holm_p = f" Holm {t['holm_p']:.4f}" if t.get("holm_p") is not None else ""
    return (f"{t['mean']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] p {t['wilcoxon_p']:.4f}{holm_p} "
            f"(n={t['users']})")


def print_report(result: dict) -> None:
    print("main: SR@5 from the parsed opening (Holm over all runs and pairs)")
    for name, r in result.items():
        for pair, t in r["main"].items():
            print(f"  {name:32s} {pair:22s} {fmt(t)}")
    print("same pairs from the true opening (descriptive)")
    for name, r in result.items():
        for pair, t in r["exact_opening"].items():
            print(f"  {name:32s} {pair:22s} {fmt(t)}")
    for name, r in result.items():
        parsing = r.get("parsing") or {}
        print(f"\n[{name}] openings parsed exactly: {parsing.get('exact')}, errors {parsing.get('errors')}")
        for group, rates in r["rates"].items():
            p, e = rates["parsed"], rates["exact"]
            print(f"  {group:10s} SR@5 parsed {p['SR@5']:.3f} exact {e['SR@5']:.3f}  SR@1 {p['SR@1']:.3f}/"
                  f"{e['SR@1']:.3f}  cost {fmt(r['cost'][group])}")
        for part, tests in r["by_parse"].items():
            for key, t in tests.items():
                if key != "dialogues":
                    print(f"  {part:16s} {key:27s} {fmt(t)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/eval/b"))
    args = parser.parse_args()
    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"no finished B-layer runs under {args.root}")
    splits = {run["manifest"]["split"] for run in runs.values()}
    if len(splits) > 1:
        raise SystemExit(f"runs from different splits: {sorted(splits)}")
    result = report(runs)
    inputs = {name: {"run": run["path"], "git_commit": run["manifest"]["git_commit"], "users": run["manifest"]["users"],
                     "seeds": run["manifest"]["seeds"], "freeze": bool(run["manifest"].get("freeze"))}
              for name, run in runs.items()}
    out_root = args.root.parent / f"{args.root.name}_reports"  # data/eval/b -> data/eval/b_reports
    out_root.mkdir(parents=True, exist_ok=True)
    out = out_root / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{splits.pop()}.json"
    out.write_text(json.dumps({"runs": result, "inputs": inputs, "made": datetime.now(timezone.utc).isoformat()},
                              ensure_ascii=False, indent=2))
    print_report(result)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

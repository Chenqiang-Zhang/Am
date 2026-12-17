"""Report parser v3 against v2 (PARSER_V3_PLAN.md, 統計).

    python -m eval.crs.report_parser [--root data/eval/parser_v3]

Main tests, per model: exact match on the hand questions (McNemar), condition F1 on the hand questions
(Wilcoxon, paired bootstrap over questions) and "parsed as intended" on the template openings (McNemar); the
six p-values are Holm-adjusted together. Descriptive: per category and field, ask-back, exclusion F1, the weak
spots the plan names, and parse time. Writes <root>_reports/<time>_<split>.json.
"""

import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

from eval.crs.e2 import summarize
from eval.stats import holm, mcnemar_exact, paired_bootstrap_ci, wilcoxon_signed_rank

VERSIONS = ("v2", "v3")
RELATION_ONLY = re.compile(r"会社|開発元|メーカー|スタジオ|作った|ところ")


def load_runs(root: Path) -> dict[tuple[str, str, str], dict]:
    """The latest finished run of each (set, version, model)."""
    runs: dict[tuple[str, str, str], dict] = {}
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        rows = [json.loads(line) for line in (manifest_path.parent / "parses.jsonl").open(encoding="utf-8")]
        runs[(manifest["set"], manifest["version"], manifest["model"])] = {
            "path": str(manifest_path.parent), "manifest": manifest, "rows": {row["id"]: row for row in rows}}
    return runs


def weak_spots(rows: list[dict]) -> dict:
    """Counts of the errors the plan sets out to fix, from the parses (hand questions only)."""
    studio_for_relation = duplicate_tags = 0
    for row in rows:
        parse, gold = row["parse"], row["score"]
        extra = gold["include"]["extra"]
        if any(key.startswith("studio:") for key in extra) and RELATION_ONLY.search(row["text"]):
            studio_for_relation += 1
        keys = parse.get("include") or []
        if {"tag:single_player", "tag:singleplayer"} <= set(keys) or {"tag:multi_player", "tag:multiplayer"} <= set(keys):
            duplicate_tags += 1
    return {"studio_for_relation_words": studio_for_relation, "duplicate_tag_groups": duplicate_tags}


def compare(a: dict, b: dict, ids: list[str], key) -> dict:
    """b minus a over the same items: paired differences of key(row)."""
    diffs = [float(key(b["rows"][i])) - float(key(a["rows"][i])) for i in ids]
    return {"items": len(ids), "mean": statistics.fmean(diffs) if diffs else 0.0,
            "ci95": list(paired_bootstrap_ci(diffs)), "differences": diffs}


def report(runs: dict) -> dict:
    models = sorted({model for _, _, model in runs})
    tests: dict[str, float] = {}
    result: dict = {"main": {}, "describe": {}}
    for model in models:
        for item_set in ("hand", "template"):
            pair = [runs.get((item_set, version, model)) for version in VERSIONS]
            if None in pair:
                continue
            v2, v3 = pair
            ids = sorted(set(v2["rows"]) & set(v3["rows"]))
            only_v3 = sum(v3["rows"][i]["exact"] and not v2["rows"][i]["exact"] for i in ids)
            only_v2 = sum(v2["rows"][i]["exact"] and not v3["rows"][i]["exact"] for i in ids)
            exact = {"v2": sum(v2["rows"][i]["exact"] for i in ids) / len(ids),
                     "v3": sum(v3["rows"][i]["exact"] for i in ids) / len(ids),
                     "only_v3": only_v3, "only_v2": only_v2, "p": mcnemar_exact(only_v3, only_v2)}
            name = f"{model} {item_set} exact"
            tests[name] = exact["p"]
            result["main"][name] = exact
            describe: dict = {"v2_errors": v2["manifest"]["errors"], "v3_errors": v3["manifest"]["errors"],
                              "seconds": {v: statistics.fmean(r["seconds"] for r in run["rows"].values())
                                          for v, run in (("v2", v2), ("v3", v3))}}
            if item_set == "hand":
                f1 = compare(v2, v3, ids, lambda row: row["score"]["f1"])
                _, f1["p"] = wilcoxon_signed_rank(f1.pop("differences"))
                f1.update(v2=statistics.fmean(v2["rows"][i]["score"]["f1"] for i in ids),
                          v3=statistics.fmean(v3["rows"][i]["score"]["f1"] for i in ids))
                name = f"{model} hand f1"
                tests[name] = f1["p"]
                result["main"][name] = f1
                for version, run in (("v2", v2), ("v3", v3)):
                    rows = [run["rows"][i] for i in ids]
                    categories = sorted({row["category"] for row in rows})
                    describe[version] = {
                        "summary": summarize([row["score"] for row in rows]),
                        "by_category": {c: summarize([row["score"] for row in rows if row["category"] == c])
                                        for c in categories},
                        "weak_spots": weak_spots(rows),
                    }
            else:
                for version, run in (("v2", v2), ("v3", v3)):
                    by_layer: dict[str, list[bool]] = {}
                    for i in ids:
                        by_layer.setdefault(run["rows"][i]["category"], []).append(run["rows"][i]["exact"])
                    describe[version] = {layer: sum(v) / len(v) for layer, v in by_layer.items()}
            result["describe"][f"{model} {item_set}"] = describe
    adjusted = holm(tests)
    for name, p in adjusted.items():
        result["main"][name]["p_holm"] = p
    return result


def print_report(result: dict) -> None:
    print("main tests (v3 - v2), Holm over all of them")
    for name, test in result["main"].items():
        if name.endswith("exact"):
            print(f"  {name:40s} v2 {test['v2']:.3f}  v3 {test['v3']:.3f}  only v3 {test['only_v3']:3d}  "
                  f"only v2 {test['only_v2']:3d}  p {test['p']:.4f}  holm {test['p_holm']:.4f}")
        else:
            print(f"  {name:40s} v2 {test['v2']:.3f}  v3 {test['v3']:.3f}  diff {test['mean']:+.3f} "
                  f"[{test['ci95'][0]:+.3f}, {test['ci95'][1]:+.3f}]  p {test['p']:.4f}  holm {test['p_holm']:.4f}")
    for name, describe in result["describe"].items():
        print(f"\n[{name}]  errors v2 {describe['v2_errors']} v3 {describe['v3_errors']}  "
              f"seconds v2 {describe['seconds']['v2']:.1f} v3 {describe['seconds']['v3']:.1f}")
        if name.endswith("hand"):
            for version in VERSIONS:
                s = describe[version]["summary"]
                print(f"  {version}: exact {s['exact']:.3f}  micro F1 {s['micro_f1']:.3f}  fields "
                      + " ".join(f"{k} {v:.2f}" for k, v in s["by_field_f1"].items())
                      + f"  relation {s['relation_accuracy']}  ask-back P {s['ask_back_precision']} "
                        f"R {s['ask_back_recall']}  weak {describe[version]['weak_spots']}")
        else:
            for version in VERSIONS:
                print(f"  {version}: " + "  ".join(f"{k} {v:.3f}" for k, v in describe[version].items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/eval/parser_v3"))
    args = parser.parse_args()
    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"no finished runs under {args.root}")
    splits = {run["manifest"]["split"] for run in runs.values()}
    if len(splits) > 1:
        raise SystemExit(f"runs from different splits: {sorted(splits)}")
    result = report(runs)
    result["inputs"] = {" ".join(key): {"run": run["path"], "git_commit": run["manifest"]["git_commit"],
                                        "errors": run["manifest"]["errors"], "freeze": run["manifest"]["freeze"]}
                        for key, run in runs.items()}
    result["made"] = datetime.now(timezone.utc).isoformat()
    out_root = Path(str(args.root) + "_reports")
    out_root.mkdir(parents=True, exist_ok=True)
    out = out_root / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{splits.pop()}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print_report(result)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

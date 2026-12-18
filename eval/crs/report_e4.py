"""Report E4 (E4_PLAN.md, 指標・統計) from a run of run_e4.py and its hand labels.

    python -m eval.crs.report_e4 data/eval/e4/<time>

Reads items.jsonl and labels.jsonl ({"key", "uid", "label": faithful | added | wrong, "used": [fact ids], "note"}).

A dialogue id does not say its layer, and the four layers have the same test users, so the same id (and judge key)
can name dialogues of two layers. Rows and labels are therefore matched by uid, the layer and the item, and a turn
is the layer and its turn key (changed after the freeze, 2026-12-17: E4_PLAN.md 変更履歴). Main test: the faithful share of qwen3.5 against qwen2.5 on the reasons both models wrote for
the same game on the same turn (McNemar), with a bootstrap interval of the difference over turns. The rest is
descriptive. Writes data/eval/e4_reports/<time>_<split>.json.
"""

import argparse
import json
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path

from eval.crs.run_e4 import MODELS, sha
from eval.stats import mcnemar_exact, paired_bootstrap_ci

LABELS = ("faithful", "added", "wrong")
KEY_PATHS = ("studio", "co_play", "anchor_tag")
REPORT_ROOT = Path("data/eval/e4_reports")
RESAMPLES = 10_000


def judge_key(item: str) -> str:
    return sha("e4-judge:" + item)[:12]


def load(run: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "items.jsonl").open(encoding="utf-8")]
    for row in rows:
        row["uid"] = f"{row['layer']}|{row['item']}"
        row["turn_key"] = f"{row['layer']}|{row['turn_key']}"
    labels_path = run / "labels.jsonl"
    labels = {}
    if labels_path.exists():
        for line in labels_path.open(encoding="utf-8"):
            if line.strip():
                label = json.loads(line)
                if label.get("label") not in LABELS:
                    raise SystemExit(f"unknown label {label.get('label')!r} for {label.get('key')}")
                labels[label["uid"]] = label
    for row in rows:
        row["judged"] = labels.get(row["uid"]) if row["text"] else None
    return rows


def turn_bootstrap(rows: list[dict], value, resamples: int = RESAMPLES, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean of `value(row)`, resampling turns (a turn's three games are not independent)."""
    by_turn: dict[str, list[float]] = {}
    for row in rows:
        by_turn.setdefault(row["turn_key"], []).append(value(row))
    turns = list(by_turn.values())
    if not turns:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        sample = [v for turn in rng.choices(turns, k=len(turns)) for v in turn]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * resamples)], means[min(resamples - 1, int(0.975 * resamples))]


def share(rows: list[dict], test) -> float | None:
    return round(sum(map(test, rows)) / len(rows), 4) if rows else None


def model_summary(rows: list[dict]) -> dict:
    reasons = [row for row in rows if row["text"]]
    judged = [row for row in reasons if row["judged"]]
    auto_flagged = [row for row in reasons if row["auto"]["error"]]
    wrong = [row for row in judged if row["judged"]["label"] == "wrong"]
    calls = {row["turn_key"]: row["call_seconds"] for row in rows}
    out = {
        "items": len(rows),  # games with facts in the top three
        "failed": len(rows) - len(reasons),  # no reason: the screen keeps its template
        "reasons": len(reasons),
        "judged": len(judged),
        "auto": {"flagged": len(auto_flagged),
                 "names": sum(len(row["auto"]["names"]) for row in reasons),
                 "numbers": sum(len(row["auto"]["numbers"]) for row in reasons),
                 "examples": [{"text": row["text"], **row["auto"]} for row in auto_flagged[:10]]},
        "call_seconds_median": round(statistics.median(calls.values()), 2) if calls else None,
    }
    if judged:
        for label in LABELS:
            out[label] = share(judged, lambda row, label=label: row["judged"]["label"] == label)
        out["faithful_ci95"] = [round(x, 4) for x in turn_bootstrap(
            judged, lambda row: float(row["judged"]["label"] == "faithful"))]
        flagged_judged = [row for row in auto_flagged if row["judged"]]
        out["auto_vs_hand"] = {
            "flagged_judged_wrong": share(flagged_judged, lambda row: row["judged"]["label"] == "wrong"),
            "wrong_flagged": share(wrong, lambda row: row["auto"]["error"]),
        }
        cited = [row for row in judged if row["cited"]]
        out["citation"] = {
            "precision": round(statistics.mean(len(set(row["cited"]) & set(row["judged"].get("used", [])))
                                               / len(row["cited"]) for row in cited), 4) if cited else None,
            "recall": round(statistics.mean(len(set(row["cited"]) & set(row["judged"].get("used", [])))
                                            / len(row["judged"]["used"]) for row in judged
                                            if row["judged"].get("used")), 4)
            if any(row["judged"].get("used") for row in judged) else None,
        }
        keyed = [row for row in judged if any(fact["kind"] in KEY_PATHS for fact in row["facts"])]
        kinds = lambda row: {fact["id"]: fact["kind"] for fact in row["facts"]}
        out["says_key_path"] = share(keyed, lambda row: any(kinds(row).get(fid) in KEY_PATHS
                                                            for fid in row["judged"].get("used", [])))
        out["by_layer"] = {}
        for layer in sorted({row["layer"] for row in judged}):
            in_layer = [row for row in judged if row["layer"] == layer]
            out["by_layer"][layer] = {"judged": len(in_layer),
                                      **{label: share(in_layer, lambda row, label=label: row["judged"]["label"] == label)
                                         for label in LABELS}}
    return out


def main_test(rows: list[dict]) -> dict | None:
    """qwen3.5 against qwen2.5 on the games both wrote a judged reason for."""
    a_model, b_model = MODELS[1], MODELS[0]
    by_game: dict[tuple[str, str], dict[str, bool]] = {}
    for row in rows:
        if row["judged"]:
            by_game.setdefault((row["turn_key"], row["appid"]), {})[row["model"]] = \
                row["judged"]["label"] == "faithful"
    pairs = {key: value for key, value in by_game.items() if a_model in value and b_model in value}
    if not pairs:
        return None
    only_a = sum(v[a_model] and not v[b_model] for v in pairs.values())
    only_b = sum(v[b_model] and not v[a_model] for v in pairs.values())
    per_turn: dict[str, list[float]] = {}
    for (turn_key, _), value in pairs.items():
        per_turn.setdefault(turn_key, []).append(float(value[a_model]) - float(value[b_model]))
    differences = [statistics.mean(values) for values in per_turn.values()]
    low, high = paired_bootstrap_ci(differences, RESAMPLES)
    return {"a": a_model, "b": b_model, "pairs": len(pairs), "only_a": only_a, "only_b": only_b,
            "difference": round((only_a - only_b) / len(pairs), 4),
            "difference_ci95_over_turns": [round(low, 4), round(high, 4)], "p": mcnemar_exact(only_a, only_b)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    rows = load(args.run)
    report = {"run": str(args.run), "split": manifest["split"], "turns": manifest["turns"],
              "models": {model: model_summary([row for row in rows if row["model"] == model])
                         for model in manifest["models"]},
              "main_test": main_test(rows), "made": datetime.now(timezone.utc).isoformat()}
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    out = REPORT_ROOT / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{manifest['split']}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for model, summary in report["models"].items():
        labels = "  ".join(f"{label} {summary.get(label)}" for label in LABELS) if summary["judged"] else "not judged"
        print(f"{model}: reasons {summary['reasons']}/{summary['items']}  judged {summary['judged']}  {labels}  "
              f"auto-flagged {summary['auto']['flagged']}  call {summary['call_seconds_median']}s")
    if report["main_test"]:
        print("main test:", report["main_test"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

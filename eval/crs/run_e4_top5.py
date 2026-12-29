"""E4's added check: are the reasons as faithful when one call writes five of them? (E4_TOP5_PLAN.md)

    python -m eval.crs.run_e4_top5 make                  # the reasons, and what to judge (in the api container)
    python -m eval.crs.run_e4_top5 report <run>          # with labels.jsonl next to judge.jsonl

`make` takes the first 13, 13, 12 and 12 of E4's test turns per layer and writes, under data/eval/e4_top5/<time>/:
items.jsonl (as run_e4.py), judge.jsonl (the new reasons and 40 of E4's already judged ones, in an order that says
nothing about where one is from: {"n", "game", "facts", "text"}), key.json (n -> where it is from), human.json (the n of
the 30 for a person) and manifest.json. labels.jsonl: {"n", "label": faithful | added | wrong, "used", "note"}.
"""

import argparse
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from eval.crs.report_e4 import LABELS, load, share, turn_bootstrap
from eval.crs.run_e4 import LANG, LAYERS, Vocabulary, auto_check, build_cards, check_graph, code_sha256, file_sha256, \
    git_commit, select_turns, sha, source_runs

TOP = 5
COUNTS = dict(zip(LAYERS, (13, 13, 12, 12)))
E4_RUN = Path("data/eval/e4/20261217T115509Z")
CONTROLS = {"faithful": 20, "added": 10, "wrong": 10}
HUMAN_NEW, HUMAN_CONTROLS = 15, 5  # of the new reasons; of each label of the controls
OUT = Path("data/eval/e4_top5")
PLAN = Path("eval/crs/E4_TOP5_PLAN.md")


def make() -> None:
    from app.api.chat_evidence import Explainer, facts
    from app.api.chat_nlu import ollama_complete
    from app.api.main import EXPLAIN_CALL
    from utils.graph_reader import GraphReader

    reader = GraphReader()
    check_graph(reader)
    turns = {layer: select_turns(run, COUNTS[layer]) for layer, run in source_runs("test").items()}
    cards, names = build_cards(reader, turns)
    vocabulary = Vocabulary(names)
    explainer = Explainer(partial(ollama_complete, **EXPLAIN_CALL), top=TOP)
    rows = []
    for card in cards:
        start = time.perf_counter()
        reasons = explainer.explain(card["views"], LANG)
        seconds = round(time.perf_counter() - start, 2)
        for rank, view in enumerate(card["views"][:TOP], 1):
            game_facts = facts(view, LANG)
            if not game_facts:
                continue
            answer = reasons.get(view["appid"])
            text = answer["text"] if answer else None
            rows.append({"item": f"{card['turn_key']}|{view['appid']}|top5", "turn_key": card["turn_key"],
                         "layer": card["layer"], "rank": rank, "appid": view["appid"], "name": view["name"],
                         "model": EXPLAIN_CALL["model"], "facts": game_facts, "text": text,
                         "cited": answer["facts"] if answer else [],
                         "auto": auto_check(text, view, game_facts, vocabulary) if text else None,
                         "call_seconds": seconds})
    controls = []
    judged = sorted((row for row in load(E4_RUN) if row["judged"]), key=lambda row: sha("top5-control:" + row["uid"]))
    for label, count in CONTROLS.items():
        controls += [row for row in judged if row["judged"]["label"] == label][:count]
    entries = [("new", f"{row['layer']}|{row['item']}", None, row) for row in rows if row["text"]]
    entries += [("e4", row["uid"], row["judged"]["label"], row) for row in controls]
    entries.sort(key=lambda entry: sha("top5-judge:" + entry[0] + entry[1]))
    key = {str(n): {"from": kind, "uid": uid, "label": label} for n, (kind, uid, label, _) in enumerate(entries, 1)}
    judge = [{"n": n, "game": row["name"], "facts": [f"{fact['id']}: {fact['text']}" for fact in row["facts"]],
              "text": row["text"]} for n, (_, _, _, row) in enumerate(entries, 1)]
    chance = sorted(key, key=lambda n: sha("top5-human:" + key[n]["uid"]))
    human = [n for n in chance if key[n]["from"] == "new"][:HUMAN_NEW]
    for label in LABELS:
        human += [n for n in chance if key[n]["label"] == label][:HUMAN_CONTROLS]
    out = OUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    for name, lines in (("items", rows), ("judge", judge)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), "utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), "utf-8")
    (out / "human.json").write_text(json.dumps(sorted(map(int, human))), "utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "experiment": "E4-top5", "turns": COUNTS, "top": TOP, "call": EXPLAIN_CALL, "items": len(rows),
        "reasons": sum(bool(row["text"]) for row in rows), "controls": len(controls), "git_commit": git_commit(),
        "plan_sha256": file_sha256(PLAN), "code_sha256": code_sha256(),
        "made": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2), "utf-8")
    print(f"wrote {out}: {len(cards)} turns, {len(rows)} items, {len(judge)} to judge, "
          f"call median {statistics.median(row['call_seconds'] for row in rows)} s")


def report(run: Path) -> None:
    key = json.loads((run / "key.json").read_text("utf-8"))
    labels = {str(x["n"]): x for x in map(json.loads, (run / "labels.jsonl").read_text("utf-8").splitlines())}
    if set(labels) != set(key) or any(x["label"] not in LABELS for x in labels.values()):
        raise SystemExit("labels.jsonl does not have one known label for every reason")
    by_uid = {entry["uid"]: labels[n] for n, entry in key.items() if entry["from"] == "new"}
    rows = [json.loads(line) for line in (run / "items.jsonl").read_text("utf-8").splitlines()]
    for row in rows:
        row["judged"] = by_uid.get(f"{row['layer']}|{row['item']}")
        row["turn_key"] = f"{row['layer']}|{row['turn_key']}"
    turns = {row["turn_key"] for row in rows}
    before = [row for row in load(E4_RUN) if row["judged"] and row["model"] == "qwen3.5:9b" and row["turn_key"] in turns]

    def summary(own: list[dict]) -> dict:
        own = [row for row in own if row["judged"]]
        faithful = lambda row: row["judged"]["label"] == "faithful"
        return {"n": len(own), **{label: share(own, lambda row, label=label: row["judged"]["label"] == label)
                                  for label in LABELS},
                "faithful_ci95": [round(x, 4) for x in turn_bootstrap(own, lambda row: float(faithful(row)))]}

    controls = [(entry["label"], labels[n]["label"]) for n, entry in key.items() if entry["from"] == "e4"]
    result = {"top5": summary(rows), "no_reason": sum(not row["text"] for row in rows),
              "auto_flagged": sum(bool(row["auto"] and row["auto"]["error"]) for row in rows),
              "ranks_1_3": summary([row for row in rows if row["rank"] <= 3]),
              "ranks_4_5": summary([row for row in rows if row["rank"] > 3]),
              "layers": {layer: summary([row for row in rows if row["layer"] == layer]) for layer in LAYERS},
              "e4_top3_same_turns": summary(before),
              "controls": {"n": len(controls), "same": sum(a == b for a, b in controls),
                           "table": {f"{a} -> {b}": count for (a, b), count in sorted(Counter(controls).items())}}}
    human_path = run / "human_labels.json"  # {"n": label}
    if human_path.exists():
        human = json.loads(human_path.read_text("utf-8"))
        pairs = [(label, labels[n]["label"]) for n, label in human.items()]
        result["human"] = {"n": len(pairs), "same": sum(a == b for a, b in pairs),
                           "table": {f"{a} / {b}": count for (a, b), count in sorted(Counter(pairs).items())}}
    (run / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("make", "report"))
    parser.add_argument("run", nargs="?", type=Path)
    args = parser.parse_args()
    make() if args.what == "make" else report(args.run)


if __name__ == "__main__":
    main()

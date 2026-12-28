"""Metrics of typed-dialogue runs (run_dialogues.py), and side-by-side tables of several runs.

Metrics, over the dialogues that finished without an error (errors are counted apart), overall and per layer:

  SR@1..SR@5   share of dialogues whose target was among the 10 shown games by turn t; AT the success turn, a
               failure counting as 5 (MAX_TURNS). As E1 (eval/metrics.py success_by_turn, turns_taken): averaged
               over the seeds of each user (a user of a layer), then over the users.
  lost         share of dialogues in which, at some turn, the state rules the target out by an exclusion or a price
               bound (constraints.check on the target's facts fails on exclude or budget); lost_at_end: at the
               last turn.
  violations   shown games that contradict what the user actually said (by text or button): a game with a key
               it declined (a counted tag or a developer), or a price above the max_price it requires (an
               unknown price is above; "no" to "N or less?" never makes cheap games a violation, see
               sim_user.Intent). violations_mean: per dialogue (summed over its turns' shown lists);
               violations_share: share of dialogues with at least one.
  understanding  share of user turns after which the state matches what the user said, item by item
               (sim_user.understanding: nothing it said missing, nothing unintended added, nothing wrongly
               dropped, prices as stated: a floor from "no" may be absent, and so may a max after the user said
               it set no budget; "free to play" said as "free" may read as a max of 0, see sim_user.Intent);
               also on the opening (turn 1) and on later turns apart, and the item
               counts missed, wrong_add, wrong_drop and price (with their means per turn). It carries errors
               over: one misread opening keeps later turns wrong, in button mode too.
  reply_understanding  share of later turns (2..5) whose own message was read right (sim_user.reply_verdict: the
               turn added no problem, and none is left about what the message spoke about: the answered key,
               the extra wish, the corrected item); a button answer always is. By the message's form (generic,
               direct, indirect, either, price, studio, correction, more, button) and by the true answer
               (yes, no, no_preference), as "share (turns)".
  corrections  typed corrections the user made (total, per dialogue, by kind); screen_answer_share: of the typed
               messages sent while a question was pending, the share the version's screen turned into a button
               answer.
  seconds      engine.turn's time per turn (mean, median, 95th percentile). Rough: Ollama and the graph are shared.

usage:
  python eval/dialogue_context/report_dialogues.py --run old-typed=<folder> --run old-button=<folder> [--json]
  A label may be given several folders (repeat it, or label=a,b), e.g. one per layer; --common keeps only the
  dialogues (layer, player, seed) that finished in every run.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

MAX_TURNS = 5
CORRECTION_KINDS = ("wrong_min_price", "wrong_max_price", "wrong_exclude", "wrong_anchor", "wrong_include")
ITEMS = ("missed", "wrong_add", "wrong_drop", "price")


def success_by_turn(success_turn: int | None, turn: int) -> float:
    """eval/metrics.py success_by_turn."""
    return 1.0 if success_turn is not None and success_turn <= turn else 0.0


def turns_taken(success_turn: int | None, max_turns: int = MAX_TURNS) -> int:
    """eval/metrics.py turns_taken: a failure counts as max_turns."""
    return success_turn if success_turn is not None else max_turns


def per_user(dialogues: list[dict], value) -> float:
    """A dialogue value averaged over each user's seeds (a user of a layer), then over the users."""
    values: dict[tuple, list[float]] = {}
    for dialogue in dialogues:
        values.setdefault((dialogue.get("layer"), dialogue["player"]), []).append(value(dialogue))
    means = [sum(items) / len(items) for items in values.values()]
    return sum(means) / len(means)


def share(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def percentile(values: list[float], part: float) -> float | None:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(part * len(ordered)) - 1))] if ordered else None


REPLY_FORMS = ("generic", "direct", "indirect", "either", "price", "studio", "correction", "more", "button", "empty")
ANSWERS = ("yes", "no", "no_preference")


def reply_form(turn: dict) -> str:
    """What a later turn's message was: a correction (with or without the answer), else the answer's form (generic,
    direct, indirect, either, price, studio, button), "more" (nothing pending) or "empty" (a button turn with
    nothing pending)."""
    parts = turn.get("parts") or {}
    if parts.get("correction"):
        return "correction"
    if parts.get("answer"):
        return parts["answer"].get("form") or "answer"
    return "more" if parts.get("more") else "empty"


def groups(turns: list[dict], key) -> dict:
    """Per group: the turns and the share whose reply was read right."""
    found: dict[str, list[bool]] = {}
    for turn in turns:
        found.setdefault(key(turn), []).append(bool(turn["reply"]["ok"]))
    return {name: {"turns": len(oks), "ok": sum(oks) / len(oks)} for name, oks in found.items()}


def metrics(dialogues: list[dict]) -> dict:
    done = [d for d in dialogues if not d.get("error")]
    result: dict = {"dialogues": len(dialogues), "completed": len(done), "errors": len(dialogues) - len(done),
                    "users": len({(d.get("layer"), d["player"]) for d in done})}
    if not done:
        return result
    for t in range(1, MAX_TURNS + 1):
        result[f"SR@{t}"] = per_user(done, lambda d, t=t: success_by_turn(d.get("success_turn"), t))
    result["AT"] = per_user(done, lambda d: turns_taken(d.get("success_turn")))

    def lost_at(turn: dict) -> bool:
        return bool((turn.get("lost") or {}).get("lost"))

    result["lost"] = share([any(lost_at(turn) for turn in d["turns"]) for d in done])
    result["lost_at_end"] = share([lost_at(d["turns"][-1]) if d["turns"] else False for d in done])
    counts = [sum(len(turn.get("violations") or []) for turn in d["turns"]) for d in done]
    result["violations_mean"] = sum(counts) / len(counts)
    result["violations_share"] = share([count > 0 for count in counts])

    turns = [turn for d in done for turn in d["turns"] if turn.get("understanding")]
    result["user_turns"] = len(turns)
    result["understanding"] = share([turn["understanding"]["ok"] for turn in turns])
    result["understanding_opening"] = share([turn["understanding"]["ok"] for turn in turns if turn["turn"] == 1])
    result["understanding_later"] = share([turn["understanding"]["ok"] for turn in turns if turn["turn"] > 1])
    for item in ITEMS:
        total = sum(len(turn["understanding"].get(item) or []) for turn in turns)
        result[item] = total
        result[f"{item}_per_turn"] = total / len(turns) if turns else None
    replies = [turn for turn in turns if turn["turn"] > 1 and turn.get("reply") is not None]
    result["reply_understanding"] = share([turn["reply"]["ok"] for turn in replies])
    result["reply_by_form"] = groups(replies, reply_form)
    result["reply_by_answer"] = groups([turn for turn in replies if (turn.get("parts") or {}).get("answer")],
                                       lambda turn: turn["parts"]["answer"]["answer"])

    corrections = [turn["parts"]["correction"] for d in done for turn in d["turns"]
                   if (turn.get("parts") or {}).get("correction")]
    result["corrections"] = len(corrections)
    result["corrections_per_dialogue"] = len(corrections) / len(done)
    result["corrections_by_kind"] = {kind: sum(1 for c in corrections if c["kind"] == kind)
                                     for kind in CORRECTION_KINDS}
    screened = [turn for d in done for turn in d["turns"] if turn.get("via") == "screen"]
    result["screen_messages"] = len(screened)
    result["screen_answer_share"] = share([bool((turn.get("fields") or {}).get("answer")) for turn in screened])
    seconds = [turn["seconds"] for d in done for turn in d["turns"] if turn.get("seconds") is not None]
    result["seconds_mean"] = sum(seconds) / len(seconds) if seconds else None
    result["seconds_p50"] = statistics.median(seconds) if seconds else None
    result["seconds_p95"] = percentile(seconds, 0.95)
    result["retries"] = sum(len(d.get("retries") or []) for d in dialogues)
    result["bank_fallback_dialogues"] = sum(1 for d in done if d.get("fallbacks"))
    return result


def summarize(dialogues: list[dict]) -> dict:
    layers = sorted({d.get("layer") for d in dialogues if d.get("layer")})
    return {"overall": metrics(dialogues),
            "by_layer": {layer: metrics([d for d in dialogues if d.get("layer") == layer]) for layer in layers}}


# ---- tables ----

ROWS = (
    ("dialogues", "dialogues", "d"), ("completed", "completed", "d"), ("errors", "errors", "d"),
    ("users", "users", "d"),
    *((f"SR@{t}", f"SR@{t}", ".3f") for t in range(1, MAX_TURNS + 1)), ("AT", "AT", ".2f"),
    ("lost", "lost", ".3f"), ("lost at end", "lost_at_end", ".3f"),
    ("violations / dialogue", "violations_mean", ".2f"), ("dialogues w/ violation", "violations_share", ".3f"),
    ("understanding (turns)", "understanding", ".3f"), ("  opening (turn 1)", "understanding_opening", ".3f"),
    ("  later turns", "understanding_later", ".3f"), ("user turns", "user_turns", "d"),
    ("missed", "missed", "d"), ("wrong_add", "wrong_add", "d"), ("wrong_drop", "wrong_drop", "d"),
    ("price errors", "price", "d"),
    ("reply read right (turn 2+)", "reply_understanding", ".3f"),
    *((f"  {form}", f"reply_by_form.{form}", "share(n)") for form in REPLY_FORMS),
    *((f"  answer {answer}", f"reply_by_answer.{answer}", "share(n)") for answer in ANSWERS),
    ("corrections", "corrections", "d"), ("corrections / dialogue", "corrections_per_dialogue", ".2f"),
    *((f"  {kind}", f"corrections_by_kind.{kind}", "d") for kind in CORRECTION_KINDS),
    ("screen messages", "screen_messages", "d"), ("  made a button answer", "screen_answer_share", ".3f"),
    ("seconds / turn (mean)", "seconds_mean", ".2f"), ("seconds / turn (p50)", "seconds_p50", ".2f"),
    ("seconds / turn (p95)", "seconds_p95", ".2f"), ("retries", "retries", "d"),
    ("bank fallback dialogues", "bank_fallback_dialogues", "d"),
)


def lookup(row: dict, key: str):
    value = row
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def cell(value, fmt: str) -> str:
    if value is None:
        return "-"
    if fmt == "share(n)":  # a groups() entry
        return f"{value['ok']:.2f} ({value['turns']})"
    return format(value, fmt) if fmt != "d" else str(int(value))


def table(columns: dict[str, dict]) -> str:
    labels = list(columns)
    width = max([len(label) for label in labels] + [8])
    lines = [f"{'metric':26s}" + "".join(f" {label:>{width}s}" for label in labels)]
    for name, key, fmt in ROWS:
        lines.append(f"{name:26s}" + "".join(f" {cell(lookup(columns[label], key), fmt):>{width}s}" for label in labels))
    return "\n".join(lines)


def format_tables(summaries: dict[str, dict]) -> str:
    """Overall and per-layer tables, the runs side by side (summaries: label -> summarize())."""
    parts = ["[overall]", table({label: summary["overall"] for label, summary in summaries.items()})]
    layers = sorted({layer for summary in summaries.values() for layer in summary.get("by_layer", {})})
    if len(layers) > 1 or any(len(summary.get("by_layer", {})) > 1 for summary in summaries.values()):
        for layer in layers:
            parts += ["", f"[layer {layer}]", table({label: summary["by_layer"].get(layer, {})
                                                    for label, summary in summaries.items()})]
    elif layers:
        parts[0] = f"[overall: layer {layers[0]}]"
    return "\n".join(parts)


# ---- runs ----

def load_run(folder: Path) -> tuple[list[dict], dict]:
    path = folder / "dialogues.jsonl"
    if not path.exists():
        raise SystemExit(f"{folder} has no dialogues.jsonl")
    dialogues = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    summary_path = folder / "summary.json"
    run = json.loads(summary_path.read_text("utf-8")).get("run", {}) if summary_path.exists() else {}
    return dialogues, run


def key_of(dialogue: dict) -> tuple:
    return (dialogue.get("layer"), dialogue["player"], dialogue.get("seed"))


def compare_runs(runs: dict[str, list[dict]]) -> list[str]:
    """Differences that make the runs not comparable (other users, phrase bank, seeds or simulated user)."""
    warnings = []
    by_layer: dict[str, dict[str, set]] = {}
    for label, metas in runs.items():
        layers = [meta.get("layer") for meta in metas]
        if len(layers) != len(set(layers)):
            warnings.append(f"{label}: two folders of the same layer")
        for meta in metas:
            for field in ("population_sha256", "bank", "seeds", "users", "sim_user"):
                value = meta.get(field) if field != "sim_user" else (meta.get("harness") or {}).get("sim_user.py")
                value = value.get("sha256") if isinstance(value, dict) else value
                by_layer.setdefault(meta.get("layer"), {}).setdefault(field, set()).add((label, value))
    for layer, fields in by_layer.items():
        for field, values in fields.items():
            if len({value for _, value in values}) > 1:
                warnings.append(f"layer {layer}: runs differ in {field}: "
                                + ", ".join(f"{label}={str(value)[:12]}" for label, value in sorted(values)))
    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=FOLDER[,FOLDER]")
    parser.add_argument("--common", action="store_true",
                        help="only the dialogues (layer, player, seed) finished without an error in every run")
    parser.add_argument("--json", action="store_true", help="print everything as one JSON object")
    args = parser.parse_args()
    dialogues: dict[str, list[dict]] = {}
    metas: dict[str, list[dict]] = {}
    for item in args.run:
        label, sep, folders = item.partition("=")
        if not sep or not label or not folders:
            raise SystemExit(f"--run wants LABEL=FOLDER, got {item!r}")
        for folder in folders.split(","):
            found, run = load_run(Path(folder).expanduser())
            dialogues.setdefault(label, []).extend(found)
            metas.setdefault(label, []).append({**run, "folder": folder})
    warnings = compare_runs(metas)
    if args.common:
        finished = [{key_of(d) for d in items if not d.get("error")} for items in dialogues.values()]
        common = set.intersection(*finished) if finished else set()
        dialogues = {label: [d for d in items if key_of(d) in common] for label, items in dialogues.items()}
    summaries = {label: summarize(items) for label, items in dialogues.items()}
    if args.json:
        print(json.dumps({"runs": {label: {"folders": metas[label], **summaries[label]} for label in summaries},
                          "common_only": args.common, "warnings": warnings}, ensure_ascii=False, indent=1))
        return 0
    for warning in warnings:
        print(f"warning: {warning}")
    for label, items in metas.items():
        for meta in items:
            print(f"{label}: {meta['folder']} | {meta.get('repo', '?')} @ {str(meta.get('commit'))[:7]} | screen "
                  f"{meta.get('screen')} | model {meta.get('model')} | mode {meta.get('mode')} | layer "
                  f"{meta.get('layer')} | bank {str((meta.get('bank') or {}).get('sha256'))[:12]}")
    if args.common:
        print("only the dialogues that finished in every run")
    print()
    print(format_tables(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())

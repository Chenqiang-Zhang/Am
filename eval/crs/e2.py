"""E2: how well one Japanese request is turned into graph IDs (E2_PLAN.md). Questions, split and scoring.

The questions are in e2_questions.jsonl, one request per line, written and frozen before the parser. Each
gold answer lists, per field, the slots a correct parse fills; a slot is a set of IDs any one of which fills
it ("協力プレイ" is tag:co_op or tag:online_co_op). `optional` lists IDs a parse may add without losing
points (near-duplicates such as tag:singleplayer next to tag:single_player).

A parse is what a parser returns for one request: the TurnUpdate fields include, exclude, anchors, relation and
max_price, and `unmatched`, the phrases it could not link to the graph and would ask back about.

    python -m eval.crs.e2 --check     validate the questions against the graph and print the split
"""

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

QUESTIONS_PATH = Path("eval/crs/e2_questions.jsonl")
SET_FIELDS = ("include", "exclude", "anchors")
DEV_SHARE = 1 / 3
PRICE_TOLERANCE = 0.01


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def split_of(questions: list[dict], salt: str = "e2-split") -> dict[str, str]:
    """A third of each category goes to dev, the rest to test, by the hash of the question id. The parser v3
    questions use their own salt (PARSER_V3_PLAN.md)."""
    split: dict[str, str] = {}
    by_category: dict[str, list[str]] = {}
    for question in questions:
        by_category.setdefault(question["category"], []).append(question["id"])
    for ids in by_category.values():
        ranked = sorted(ids, key=lambda i: hashlib.sha256(f"{salt}:{i}".encode()).hexdigest())
        dev = round(len(ranked) * DEV_SHARE)
        for position, question_id in enumerate(ranked):
            split[question_id] = "dev" if position < dev else "test"
    return split


def match_slots(slots: list[list[str]], predicted: Iterable[str]) -> tuple[int, set[str]]:
    """The most slots that distinct predicted IDs can fill, and the predicted IDs used to fill them."""
    predicted = list(dict.fromkeys(predicted))
    owner: dict[str, int] = {}  # predicted id -> slot it fills

    def assign(slot: int, seen: set[str]) -> bool:
        for key in slots[slot]:
            if key in predicted and key not in seen:
                seen.add(key)
                if key not in owner or assign(owner[key], seen):
                    owner[key] = slot
                    return True
        return False

    filled = sum(assign(slot, set()) for slot in range(len(slots)))
    return filled, set(owner)


def score(question: dict, parse: dict) -> dict:
    """Counts and checks for one parse of one question."""
    gold, optional = question["gold"], question.get("optional", {})
    result: dict = {"id": question["id"], "category": question["category"]}
    tp = fp = fn = 0
    for field in SET_FIELDS:
        slots = gold[field]
        predicted = [str(key) for key in parse.get(field) or []]
        filled, used = match_slots(slots, predicted)
        extra = [key for key in dict.fromkeys(predicted) if key not in used and key not in optional.get(field, [])]
        result[field] = {"tp": filled, "fp": len(extra), "fn": len(slots) - filled, "extra": extra}
        tp, fp, fn = tp + filled, fp + len(extra), fn + len(slots) - filled
    result.update(tp=tp, fp=fp, fn=fn, f1=f1(tp, fp, fn))

    gold_relation = gold["relation"] if gold["anchors"] else None
    parsed_relation = parse.get("relation") if parse.get("anchors") else None
    if parse.get("anchors") and parsed_relation is None:
        parsed_relation = "similar"  # ChatState's default for anchors without a relation
    result["relation_ok"] = parsed_relation == gold_relation

    gold_price, parsed_price = gold["max_price"], parse.get("max_price")
    result["price_ok"] = (gold_price is None and parsed_price is None) or (
        gold_price is not None and parsed_price is not None and abs(float(parsed_price) - gold_price) <= PRICE_TOLERANCE)

    should_ask = bool(gold["unmatched"])
    asked = bool(parse.get("unmatched"))
    result["ask_back"] = {"should": should_ask, "did": asked}
    result["exact"] = fp == 0 and fn == 0 and result["relation_ok"] and result["price_ok"] and should_ask == asked
    return result


def f1(tp: int, fp: int, fn: int) -> float:
    """F1 of one parse; a question with nothing to find and nothing found scores 1."""
    if tp + fp + fn == 0:
        return 1.0
    return 2 * tp / (2 * tp + fp + fn)


def summarize(scores: list[dict]) -> dict:
    tp, fp, fn = (sum(s[k] for s in scores) for k in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    ask = [s["ask_back"] for s in scores]
    asked = [a for a in ask if a["did"]]
    should = [a for a in ask if a["should"]]
    with_anchor = [s for s in scores if s["anchors"]["tp"] + s["anchors"]["fn"] > 0]
    return {
        "questions": len(scores),
        "exact": sum(s["exact"] for s in scores) / len(scores) if scores else None,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1(tp, fp, fn),
        "mean_f1": sum(s["f1"] for s in scores) / len(scores) if scores else None,
        "by_field_f1": {field: f1(*(sum(s[field][k] for s in scores) for k in ("tp", "fp", "fn")))
                        for field in SET_FIELDS},
        "relation_accuracy": (sum(s["relation_ok"] for s in with_anchor) / len(with_anchor)) if with_anchor else None,
        "price_accuracy": sum(s["price_ok"] for s in scores) / len(scores) if scores else None,
        "ask_back_precision": (sum(a["should"] for a in asked) / len(asked)) if asked else None,
        "ask_back_recall": (sum(a["did"] for a in should) / len(should)) if should else None,
    }


def problems(questions: list[dict], tag_keys: set[str], studio_keys: set[str], appids: set[str]) -> list[str]:
    """Everything wrong with the questions: unknown IDs, a phrase not in its text, contradictions, duplicates."""
    found: list[str] = []
    ids = [q["id"] for q in questions]
    found += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    known = tag_keys | studio_keys
    for q in questions:
        gold, optional = q["gold"], q.get("optional", {})
        attribute_ids = [k for f in ("include", "exclude") for slot in gold[f] for k in slot]
        attribute_ids += optional.get("include", []) + optional.get("exclude", [])
        found += [f"{q['id']}: unknown attribute {k}" for k in attribute_ids if k not in known]
        found += [f"{q['id']}: unknown appid {a}" for slot in gold["anchors"] for a in slot if a not in appids]
        found += [f"{q['id']}: '{p}' is not in the text" for p in gold["unmatched"] if p not in q["text"]]
        both = {k for slot in gold["include"] for k in slot} & {k for slot in gold["exclude"] for k in slot}
        found += [f"{q['id']}: {k} both included and excluded" for k in sorted(both)]
        if gold["anchors"] and gold["relation"] not in ("similar", "same_developer", "co_played"):
            found.append(f"{q['id']}: anchors without a relation")
        if not gold["anchors"] and gold["relation"] is not None:
            found.append(f"{q['id']}: a relation without anchors")
        if any(not slot for f in SET_FIELDS for slot in gold[f]):
            found.append(f"{q['id']}: an empty slot")
    return found


def questions_sha256(path: Path = QUESTIONS_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate the questions against the graph")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--salt", default="e2-split", help="the split's hash salt (parser v3: parser-v3-split)")
    args = parser.parse_args()
    questions = load_questions(args.questions)
    split = split_of(questions, args.salt)
    if args.check:
        from utils.graph_reader import GraphReader

        reader = GraphReader()
        tag_keys = {"tag:" + r["tag_id"].split(":", 1)[1] for r in reader.query("MATCH (t:Tag) RETURN t.tag_id AS tag_id")}
        studio_keys = {"studio:" + r["id"] for r in reader.query("MATCH (s:Studio) RETURN s.studio_id AS id")}
        appids = {r["appid"] for r in reader.query("MATCH (g:Game) RETURN g.appid AS appid")}
        found = problems(questions, tag_keys, studio_keys, appids)
        print("\n".join(found) if found else f"{len(questions)} questions, no problems")
    counts: dict[str, dict[str, int]] = {}
    for q in questions:
        counts.setdefault(q["category"], {"dev": 0, "test": 0})[split[q["id"]]] += 1
    for category, c in counts.items():
        print(f"  {category:10s} dev {c['dev']}  test {c['test']}")
    print(f"questions sha256 {questions_sha256(args.questions)[:12]}")


if __name__ == "__main__":
    main()

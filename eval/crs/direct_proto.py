"""Prototype: one LLM call reads an utterance with every tag of the graph in view (no embedding lookup for tags).

The parser (chat_nlu.py) takes a word out of the utterance, looks its nearest tags up by embedding and links the
word to one of them, so the link step sees near words ("3D" -> 2D) rather than what the user means. Here the LLM
writes each wish in the utterance with its meaning and one tag of the whole list, or none. (A first version that
listed wanted and avoided tags freely added what it knew of a named game: 33 of 60 exact.) Tags only; games and studios
are too many to list and would keep their lookup. Scored on the E2 questions, which are dev for the parser now.

    python -m eval.crs.direct_proto --system direct --model qwen3.5:9b
"""

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path

from app.api.chat_nlu import NLU_BASE_URL, load_parser, ollama_complete
from eval.crs.e2 import f1, load_questions, match_slots

OUT = Path("data/eval/direct_proto")
EXTRA = ["3Dゲームが苦手です", "3Dのゲームは避けたい", "3D酔いするので3Dは無理", "3Dのゲームがやりたい", "2Dゲームが苦手です",
         "怖いのは無理", "初心者でも遊べるやつ", "子供と一緒に遊べるゲーム", "頭を使うゲームがしたい", "寝る前にサクッと遊びたい",
         "難しすぎるのは嫌", "猫が出てくるゲーム", "？苦手ですよ、遊ばないよ"]

PROMPT = """あなたはゲーム選びを手伝う店員です。お客さんの発言を読み、希望を1つずつ書き出して、下の「タグ一覧」のタグに結びつけてください。

次の順に書きます。
1. titles：発言に出てくるゲームのタイトルと会社の名前。なければ空。
2. wishes：発言の中の希望。1つの言葉につき1件。
   - words：発言に書かれている言葉（そのまま抜き出す）
   - meaning：その言葉でお客さんが言いたいこと（短く）
   - wish："want"（欲しい）か "avoid"（避けたい・苦手・嫌・以外）
   - tag：meaning と同じ意味のタグ。なければ "none"

規則:
- 発言に書かれていない希望は書かない。タイトルから想像した特徴（「Terrariaみたいな」から「サンドボックス」など）は書かない。
- 言葉が似ていても、意味が違うタグや反対のタグは選ばない。例：「3D」は「2D」ではなく、「3D Vision」（立体視の機器）でもないので "none"。「猫」に「かわいい」は選ばず "none"。
- 「2Dアクション」のように特徴が2つつながった言葉は、2件に分ける。
- タイトル、会社、価格、「ゲーム」「おすすめ」のような言葉は wishes に書かない。
- 対応言語、機種、登場する動物など、一覧にない希望も words に書き、tag を "none" にする。

タグ一覧（tag: 日本語 / 英語）:
{tags}"""


def direct(text: str, model: str, system: str, keys: list[str]) -> tuple[dict, int]:
    wish = {"type": "object", "properties": {
        "words": {"type": "string"}, "meaning": {"type": "string"}, "wish": {"type": "string", "enum": ["want", "avoid"]},
        "tag": {"type": "string", "enum": keys + ["none"]}}, "required": ["words", "meaning", "wish", "tag"]}
    schema = {"type": "object", "properties": {
        "titles": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "wishes": {"type": "array", "items": wish, "maxItems": 8}}, "required": ["titles", "wishes"]}
    body = json.dumps({"model": model, "format": schema, "stream": False, "think": False,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": f"発言: {text}"}],
                       "options": {"temperature": 0, "seed": 0, "num_ctx": 12288, "num_predict": 800}}).encode()
    request = urllib.request.Request(NLU_BASE_URL + "/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        reply = json.loads(response.read())
    try:
        raw = json.loads(reply["message"]["content"])
    except json.JSONDecodeError:
        raw = {}
    wishes = raw.get("wishes") or []
    picked = {side: list(dict.fromkeys(w["tag"] for w in wishes if w["wish"] == side and w["tag"] != "none"))
              for side in ("want", "avoid")}
    return {"include": [k for k in picked["want"] if k not in picked["avoid"]], "exclude": picked["avoid"],
            "unmatched": [w["words"] for w in wishes if w["tag"] == "none"], "titles": raw.get("titles") or [],
            "output_tokens": reply.get("eval_count")}, reply.get("prompt_eval_count", 0)


def tag_score(question: dict, parse: dict) -> dict:
    """Tags only: right, extra and missing over include and exclude, and whether both are exactly right."""
    tp = fp = fn = 0
    for field in ("include", "exclude"):
        slots = [slot for slot in question["gold"][field] if slot[0].startswith("tag:")]
        predicted = [key for key in parse.get(field) or [] if key.startswith("tag:")]
        filled, used = match_slots(slots, predicted)
        optional = question.get("optional", {}).get(field, [])
        tp, fn = tp + filled, fn + len(slots) - filled
        fp += sum(key not in used and key not in optional for key in dict.fromkeys(predicted))
    return {"tp": tp, "fp": fp, "fn": fn, "exact": fp == fn == 0}


def report(name: str, questions: list[dict], parses: dict[str, dict]) -> None:
    scores = [tag_score(q, parses[q["id"]]) for q in questions if q["id"] in parses]
    tp, fp, fn = (sum(s[k] for s in scores) for k in ("tp", "fp", "fn"))
    print(f"{name}: n={len(scores)} tags exact {sum(s['exact'] for s in scores)} | right {tp} extra {fp} missing {fn} "
          f"| micro F1 {f1(tp, fp, fn):.3f}", flush=True)


def main() -> None:
    from app.api.dialogue_view import Names
    from app.api.main import get_graph_reader

    args = argparse.ArgumentParser()
    args.add_argument("--system", choices=("direct", "v3"), default="direct")
    args.add_argument("--model", default="qwen3.5:9b")
    args = args.parse_args()
    reader = get_graph_reader()
    names = Names(reader)
    keys = sorted(names.tags)
    system = PROMPT.format(tags="\n".join(f"{k}: {names.tag(k, 'ja')} / {names.tag(k)}" for k in keys))
    parser = load_parser(reader, lambda m, s: ollama_complete(m, s, model=args.model)) if args.system == "v3" else None
    questions = load_questions()
    items = [(None, text) for text in EXTRA] + [(q["id"], q["text"]) for q in questions]
    rows, seconds, tokens = [], [], 0
    for item_id, text in items:
        start = time.perf_counter()
        if parser is None:
            parse, tokens = direct(text, args.model, system, keys)
        else:
            parse = parser.parse(text).model_dump(include={"include", "exclude", "unmatched"})
        seconds.append(time.perf_counter() - start)
        rows.append({"id": item_id, "text": text, "parse": parse, "seconds": round(seconds[-1], 2)})
        if item_id is None:
            print(text, "->", json.dumps(parse, ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{args.system}2_{args.model.replace(':', '_')}"
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    report(name, questions, {r["id"]: r["parse"] for r in rows if r["id"]})
    print(f"seconds median {statistics.median(seconds[1:]):.2f} max {max(seconds[1:]):.2f} | tags {len(keys)} "
          f"| prompt tokens {tokens}")


if __name__ == "__main__":
    main()

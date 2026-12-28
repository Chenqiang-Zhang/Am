"""Prototype: the LLM proposes multiple-choice questions, the graph picks the one that narrows the pool most.

Not part of the dialogue API. It checks, on dev openings only, whether a small local model can propose usable
questions, and compares them with the current questioner (EntropyQuestioner) on the same states:

1. The LLM gets the conversation, the conditions and the tags the pool can still be split by, and writes up to
   PROPOSALS questions: an aspect, 2-4 tags to choose from (an enum in the JSON schema) and the wording. It does
   not write the options: when it did, it gave tags meanings they do not have ("a big publisher" -> RPG), so the
   options are the tags' own names.
   All options of a question come from one theme (THEMES), so that they can be compared.
2. The graph drops options with too few games, options that are nearly the same games, and questions left with
   fewer than two options.
3. The question with the largest `narrowing` is asked.

`narrowing` is the expected drop of the pool in bits, log2(pool weight / weight left after the answer). A game
with several of the options' tags picks one of them evenly; a game with none answers "no preference", which leaves
the pool as it is. For a yes/no question it equals the weighted binary entropy EntropyQuestioner maximises.

    python -m eval.crs.question_proto            # in the api container
"""

import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from app.api.chat_nlu import ollama_complete
from app.api.chat_questioner import POOL_SIZE, QuestionCatalog, _askable, _should_stop, _weights, entropy_table
from app.api.chat_state import (
    Candidate, ChatState, TurnUpdate, apply_update, attribute_kind, record_question, record_shown)
from app.api.dialogue import LIST_SIZE

QUESTIONS = Path("eval/crs/e2_questions.jsonl")  # reported already; PARSER_V3_PLAN.md allows its use as dev
OUT = Path("data/eval/question_proto")
PER_CATEGORY = {"tags": 5, "negation": 3, "similar": 3, "price": 2, "mixed": 2, "relation": 1}
MODELS = ("qwen3.5:9b", "qwen2.5:7b-instruct")
PROPOSALS = 5
MIN_SHARE, MAX_SHARE = 0.03, 0.85  # of the pool's weight; other tags cannot split it
MIN_OPTION_GAMES = 5  # an option must lead somewhere
QUESTIONS_PER_DIALOGUE = 3

# What can be compared in one question. A tag may sit in several themes; one in none (indie, early_access, memes,
# nudity, ...) is not offered as an option.
THEMES = {
    "遊ぶ人数": "singleplayer co_op online_co_op local_co_op multiplayer local_multiplayer massively_multiplayer",
    "ジャンル": "action adventure strategy rpg simulation sports racing puzzle shooter platformer visual_novel "
            "card_game board_game",
    "雰囲気": "horror psychological_horror funny comedy cute dark atmospheric gore",
    "手ごたえ": "casual difficult short fast_paced family_friendly",
    "見た目": "2d pixel_graphics anime retro",
    "視点": "first_person third_person top_down isometric side_scroller vr",
    "世界観": "fantasy sci_fi space historical zombies post_apocalyptic cyberpunk war mystery",
    "楽しみ方": "story_rich exploration building crafting management survival sandbox open_world stealth tactical "
            "dungeon_crawler",
    "アクションの種類": "fps third_person_shooter shoot_em_up hack_and_slash action_rpg platformer puzzle_platformer "
                "metroidvania fighting stealth",
    "戦略の種類": "rts turn_based_strategy tower_defense tactical card_game board_game",
    "RPGの種類": "jrpg action_rpg rogue_like rogue_lite dungeon_crawler",
}
THEMES = {name: tuple("tag:" + tag for tag in tags.split()) for name, tags in THEMES.items()}
MAX_OVERLAP = 0.6  # Jaccard of two options' games; above it the two are nearly the same choice

PROMPT = """あなたはゲーム選びを手伝う店員です。お客さんの好みを知るための質問の案を、3〜{n}個考えてください。

1つの案は、次の順に決めます。
1. aspect：何についての質問か。「使えるタグ」の見出しから選ぶ。案ごとに違う見出しにする。
2. tags：その見出しの下から、お客さんが「どれが好きか」を選べるタグを2〜4個選ぶ。
   似た意味のタグ（「協力プレイ」と「オンライン協力プレイ」など）を同じ組に入れない。
3. question：選んだタグの中から好きなものを選んでもらう質問。ゲームに詳しくない人にも通じる、短く自然な話し言葉の1文。
   選んだタグの意味にないことは書かない。

- 会話の流れに合う案を先に書く。
- もうわかっている条件や、前に聞いたことは聞かない。
- 選択肢はタグの名前で画面に出る。「どちらでもいい」も画面が付けるので、質問文に書かない。

出力: {{"questions": [{{"aspect": "…", "tags": ["tag:…", "tag:…"], "question": "…"}}]}}"""


def share_by_key(state: ChatState, pool: list[Candidate], catalog: QuestionCatalog) -> dict[str, float]:
    """Weighted share of the pool holding each tag that can still be asked and can split the pool."""
    weights = _weights(pool)
    shares = {}
    for key in _askable(state, catalog):
        if attribute_kind(key) != "tag":
            continue
        holders = [w for c, w in zip(pool, weights) if catalog.has(c.appid, key)]
        if len(holders) >= MIN_OPTION_GAMES and MIN_SHARE <= sum(holders) <= MAX_SHARE:
            shares[key] = sum(holders)
    return shares


def narrowing(keys: list[str], pool: list[Candidate], catalog: QuestionCatalog) -> float:
    weights = _weights(pool)
    kept = dict.fromkeys(keys, 0.0)
    picked = dict.fromkeys(keys, 0.0)
    for candidate, weight in zip(pool, weights):
        held = [key for key in keys if catalog.has(candidate.appid, key)]
        for key in held:
            kept[key] += weight
            picked[key] += weight / len(held)
    return sum(picked[key] * -math.log2(kept[key]) for key in keys if kept[key] > 0)


def askable_themes(shares: dict[str, float]) -> dict[str, list[str]]:
    themes = {name: [key for key in tags if key in shares] for name, tags in THEMES.items()}
    return {name: keys for name, keys in themes.items() if len(keys) >= 2}


def schema(themes: dict[str, list[str]]) -> dict:
    """One alternative per theme, so that the options of a question always come from one theme."""
    question = {"anyOf": [{"type": "object", "properties": {
        "aspect": {"type": "string", "enum": [name]},
        "tags": {"type": "array", "items": {"type": "string", "enum": keys}, "minItems": 2, "maxItems": 4},
        "question": {"type": "string"}}, "required": ["aspect", "tags", "question"]} for name, keys in themes.items()]}
    return {"type": "object", "properties": {"questions": {
        "type": "array", "items": question, "minItems": 1, "maxItems": PROPOSALS}}, "required": ["questions"]}


def overlap(a: str, b: str, pool: list[Candidate], catalog: QuestionCatalog) -> float:
    held = [(catalog.has(c.appid, a), catalog.has(c.appid, b)) for c in pool]
    either = sum(x or y for x, y in held)
    return sum(x and y for x, y in held) / either if either else 0.0


def user_message(history: list[str], state: ChatState, themes: dict[str, list[str]], names) -> str:
    label = lambda key: names.attribute(key, "ja")["label"]
    lines = ["会話:"] + history
    if state.include:
        lines.append("わかっている欲しい条件: " + "、".join(map(label, state.include)))
    if state.exclude:
        lines.append("わかっている避けたい条件: " + "、".join(map(label, state.exclude)))
    if state.anchors:
        lines.append("基準のゲーム: " + "、".join(names.game(a)["name"] for a in state.anchors))
    if state.max_price is not None:
        lines.append(f"予算: ${state.max_price:g} まで")
    lines += ["", "使えるタグ:"]
    for name, keys in themes.items():
        lines += [f"[{name}]"] + [f"{key}: {label(key)}" for key in keys]
    return "\n".join(lines)


def read_proposals(raw, shares: dict[str, float], pool, catalog, names) -> list[dict]:
    """The LLM's questions with the checks' result: `dropped` says why one cannot be asked."""
    proposals = []
    questions = raw.get("questions") if isinstance(raw, dict) else None
    for item in questions if isinstance(questions, list) else []:
        if not isinstance(item, dict):
            continue
        keys = [key for key in dict.fromkeys(item.get("tags") or []) if key in shares]
        options = [{"label": names.attribute(key, "ja")["label"], "tag": key, "share": round(shares[key], 3)}
                   for key in keys]
        text = str(item.get("question") or "").strip()
        theme = THEMES.get(item.get("aspect"), ())
        dropped = ("no text" if not text else "fewer than two options" if len(options) < 2
                   else "options of different themes" if not all(key in theme for key in keys)
                   else "options nearly the same" if any(overlap(x, y, pool, catalog) > MAX_OVERLAP
                                                         for x, y in combinations(keys, 2)) else None)
        proposals.append({"aspect": str(item.get("aspect") or ""), "question": text, "options": options, "dropped": dropped,
                          "narrowing": None if dropped else round(narrowing([o["tag"] for o in options], pool, catalog), 4)})
    return proposals


def propose(model: str, history: list[str], state: ChatState, pool, catalog, names) -> dict:
    shares = share_by_key(state, pool, catalog)
    themes = askable_themes(shares)
    if not themes:
        return {"model": model, "seconds": 0.0, "proposals": [], "best": None}
    messages = [{"role": "system", "content": PROMPT.format(n=PROPOSALS)},
                {"role": "user", "content": user_message(history, state, themes, names)}]
    start = time.perf_counter()
    raw = ollama_complete(messages, schema(themes), model=model)
    seconds = time.perf_counter() - start
    proposals = read_proposals(raw, shares, pool, catalog, names)
    usable = [p for p in proposals if not p["dropped"]]
    return {"model": model, "seconds": round(seconds, 2), "proposals": proposals,
            "best": max(usable, key=lambda p: p["narrowing"]) if usable else None}


def openings() -> list[dict]:
    taken = dict.fromkeys(PER_CATEGORY, 0)
    chosen = []
    for line in QUESTIONS.read_text("utf-8").splitlines():
        item = json.loads(line)
        if taken.get(item["category"], 99) < PER_CATEGORY.get(item["category"], 0):
            taken[item["category"]] += 1
            chosen.append(item)
    return chosen


def run(engine, models: tuple[str, ...], limit: int | None, ids: list[str] | None = None) -> list[dict]:
    """Every state is shared by all methods; the first model's question moves the dialogue on."""
    catalog, names, records = engine.catalog, engine.names, []
    for model in models:  # load the models first, so that the times are of warm calls
        ollama_complete([{"role": "user", "content": "{}"}], {"type": "object"}, model=model)
    for opening in [o for o in openings() if not ids or o["id"] in ids][:limit]:
        rng = random.Random(opening["id"])
        parsed = engine.parse(opening["text"])
        update = TurnUpdate(**parsed.model_dump(include=set(TurnUpdate.model_fields)))
        state = apply_update(ChatState(), update.model_copy(update={"tentative": True}))
        history, target = [f"お客さん「{opening['text']}」"], None
        for number in range(1, QUESTIONS_PER_DIALOGUE + 1):
            shown = engine.retriever.retrieve(state, LIST_SIZE)
            state = record_shown(state, [c.appid for c in shown])
            pool = engine.retriever.retrieve(state, POOL_SIZE) if shown else []
            record = {"id": opening["id"], "opening": opening["text"], "question_number": number,
                      "state": state.model_dump(exclude={"shown"}), "pool": len(pool)}
            if not pool or _should_stop(state, pool):
                records.append({**record, "stopped": True})
                break
            table = entropy_table(state, pool, catalog)
            best = next(iter(table.items()), None)
            record["current"] = {"key": best[0], "label": names.attribute(best[0], "ja")["label"],
                                 "narrowing": round(best[1], 4)} if best else None
            record["models"] = [propose(model, history, state, pool, catalog, names) for model in models]
            chosen = record["models"][0]["best"]
            target = target or rng.choice(pool[:200]).appid
            if chosen is None:
                records.append({**record, "answer": None})
                break
            held = [o for o in chosen["options"] if catalog.has(target, o["tag"])]
            answer = rng.choice(held) if held else None
            record["answer"] = answer["label"] if answer else "どちらでもいい"
            records.append(record)
            print(f"{opening['id']} q{number} pool={len(pool)} | {chosen['question']} "
                  f"{[o['label'] for o in chosen['options']]} -> {record['answer']}", flush=True)
            history += [f"店員「{chosen['question']}」", f"お客さん「{record['answer']}」"]
            state = apply_update(state, TurnUpdate(include=[answer["tag"]] if answer else []))
            for option in chosen["options"]:
                state = record_question(state, option["tag"])
    return records


def summarize(records: list[dict], models: tuple[str, ...]) -> dict:
    asked = [r for r in records if not r.get("stopped")]
    summary = {"dialogues": len({r["id"] for r in records}), "states": len(asked),
               "stopped": len(records) - len(asked), "models": {}}
    for i, model in enumerate(models):
        results = [r["models"][i] for r in asked]
        proposals = [p for result in results for p in result["proposals"]]
        pairs = [(result["best"]["narrowing"], r["current"]["narrowing"])
                 for result, r in zip(results, asked) if result["best"] and r["current"]]
        seconds = sorted(result["seconds"] for result in results)
        summary["models"][model] = {
            "proposals": len(proposals), "usable": sum(not p["dropped"] for p in proposals),
            "states_with_question": sum(result["best"] is not None for result in results),
            "narrowing_mean": round(statistics.mean(a for a, _ in pairs), 3) if pairs else None,
            "current_mean": round(statistics.mean(b for _, b in pairs), 3) if pairs else None,
            "at_least_current": sum(a >= b for a, b in pairs), "pairs": len(pairs),
            "seconds_median": statistics.median(seconds) if seconds else None,
            "seconds_max": seconds[-1] if seconds else None}
    return summary


def main() -> None:
    from app.api.main import get_dialogue_engine

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", nargs="+", help="only these openings")
    args = parser.parse_args()
    models = tuple(args.models)
    records = run(get_dialogue_engine(), models, args.limit, args.ids)
    summary = summarize(records, models)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps({"prompt": PROMPT, "summary": summary, "records": records}, ensure_ascii=False, indent=1),
                    "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(path)


if __name__ == "__main__":
    main()

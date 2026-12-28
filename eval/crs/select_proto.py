"""Prototype: the graph narrows to POOL games, and the LLM picks the TOP to show first.

Not part of the dialogue API. It asks whether the LLM's picks are better than the first TOP of the same POOL games
in the retriever's order (G-tier's score), on the same first turns:

- users (dev split of E1): the simulated users whose hidden target, a game they really played long, is among the
  POOL games. Measured: how often the target is among the TOP. Popularity and chance are reported beside it.
- wishes: sentences, several with a part no tag covers ("a short one", "with cats"). Every (wish, game) shown by
  any method goes on one sheet without saying which method chose it, to be scored 0-2, and `report` then compares.

What the LLM reads about a game: name, price, year, its first tags, the graph paths to the conditions, and one or
two review passages when it has reviews (7 in 10 games have none); no player numbers. Three ways to show the games:
`ranked` in the retriever's order, `shuffled`, and `nameless` (shuffled, without names), to see how much the picks
follow the position and what the LLM knows about a title.

    python -m eval.crs.select_proto users --layer none --users 300      # in the api container
    python -m eval.crs.select_proto wishes
    python -m eval.crs.select_proto report <sheet with scores>
"""

import argparse
import hashlib
import json
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from app.api.chat_evidence import facts as evidence_facts
from app.api.chat_nlu import ollama_complete
from app.api.chat_state import ChatState
from app.api.dialogue import TIER_WEIGHT, DialogueRequest
from app.api.dialogue_view import candidate_view, game_info

MODEL = "qwen3.5:9b"
POOL, TOP = 20, 3
TAGS_SHOWN = 10
REVIEW_CHARS = 160
VARIANTS = ("ranked", "shuffled", "nameless")
OUT = Path("data/eval/select_proto")
WISHES = Path("eval/crs/select_wishes.jsonl")

PROMPT = """あなたはゲーム推薦の店員です。お客さんの希望と、条件に合いそうなゲームの候補を渡します。
候補を読み比べて、お客さんの希望にいちばん合う3本を、合う順に選んでください。

- 希望のすべての部分を見る。「タグにない希望」は、候補のタグやレビューから当てはまるかを読み取る。
- 避けたいことに当てはまりそうな候補は選ばない。
- 有名かどうか、候補の並び順は関係ない。
- 3本は別々の候補にする。"""

REVIEWS_QUERY = """
UNWIND $appids AS id
MATCH (g:Game {appid: id})<-[:ABOUT]-(r:Review)
WHERE size(r.text) > 40 AND NOT EXISTS { (r)<-[:WROTE]-(:Player {player_id: $player}) }
RETURN id AS appid, r.text AS text, r.votes_up AS votes ORDER BY votes DESC, r.review_id
"""


def passage(text: str, words: list[str]) -> str | None:
    """The part of a review around the first of `words` it uses; its start without words."""
    text = re.sub(r"\s+", " ", text).strip()
    if not words:
        return text[:REVIEW_CHARS]
    found = re.search("|".join(rf"\b{re.escape(word)}(?:s|es)?\b" for word in words), text, re.IGNORECASE)
    if found is None:
        return None
    start = max(0, found.start() - REVIEW_CHARS // 2)
    return text[start:start + REVIEW_CHARS]


def reviews(reader, appids: list[str], words: list[str], player: str = "") -> dict[str, list[str]]:
    """Per game: a passage on the wish's words without a tag, if any, and the start of the most voted review."""
    texts: dict[str, list[str]] = {}
    for row in reader.query(REVIEWS_QUERY, appids=appids, player=player):
        texts.setdefault(row["appid"], []).append(row["text"])
    result = {}
    for appid, own in texts.items():
        about = next((p for text in own if (p := passage(text, words))), None) if words else None
        result[appid] = list(dict.fromkeys(filter(None, [about, passage(own[0], [])])))
    return result


def order(appids: list[str], variant: str, key: str) -> list[str]:
    if variant == "ranked":
        return list(appids)
    return sorted(appids, key=lambda appid: hashlib.sha256(f"select:{key}:{appid}".encode()).hexdigest())


def card(label: str, view: dict, said: list[str], named: bool) -> str:
    info = view.get("info") or {}
    head = f"{label}: {view['name']}" if named else f"{label}:"
    price = view.get("price")
    lines = [head, f"  価格 {'無料' if price == 0 else f'${price:g}' if price is not None else '不明'}"
             + (f"、{info['year']}年" if info.get("year") else ""),
             "  タグ: " + ", ".join((info.get("top_tags") or [])[:TAGS_SHOWN])]
    paths = [fact["text"] for fact in evidence_facts(view) if fact["kind"] in ("studio", "co_play", "anchor_tag", "unmet")]
    if paths:
        lines.append("  つながり: " + "／".join(paths))
    lines += [f"  レビュー: {text}" for text in said]
    return "\n".join(lines)


def select(wish: str, untagged: list[str], views: list[dict], said: dict[str, list[str]], variant: str,
           key: str) -> dict:
    """The LLM's TOP picks (appids). Repeated picks are filled from the retriever's order."""
    ranked = [view["appid"] for view in views]
    by_appid = {view["appid"]: view for view in views}
    shown = order(ranked, variant, key)
    labels = {f"g{i + 1}": appid for i, appid in enumerate(shown)}
    keys = [f"pick{i + 1}" for i in range(TOP)]
    schema = {"type": "object", "required": keys,
              "properties": {k: {"type": "string", "enum": list(labels)} for k in keys}}
    content = f"お客さんの希望: {wish}\n" + (f"タグにない希望: {'、'.join(untagged)}\n" if untagged else "") + "\n候補:\n"
    content += "\n".join(card(label, by_appid[appid], said.get(appid, []), variant != "nameless")
                         for label, appid in labels.items())
    start = time.perf_counter()
    raw = ollama_complete([{"role": "system", "content": PROMPT}, {"role": "user", "content": content}], schema,
                          model=MODEL)
    seconds = time.perf_counter() - start
    picks = list(dict.fromkeys(labels[raw[k]] for k in keys if raw.get(k) in labels))
    repeated = TOP - len(picks)
    picks += [appid for appid in ranked if appid not in picks][:repeated]
    return {"picks": picks, "repeated": repeated, "seconds": round(seconds, 2), "chars": len(content),
            "positions": [shown.index(appid) + 1 for appid in picks]}


def compare(engine, reader, retriever, state: ChatState, wish: str, untagged: list[str], words: list[str], key: str,
            player: str = "") -> dict | None:
    candidates = retriever.retrieve(state, POOL)
    if len(candidates) <= TOP:
        return None
    appids = [c.appid for c in candidates]
    info = game_info(reader, appids)
    views = [candidate_view(c, state, engine.catalog, engine.names, info, "ja") for c in candidates]
    said = reviews(reader, appids, words, player)
    record = {"id": key, "wish": wish, "untagged": untagged, "words": words, "pool": appids,
              "with_reviews": len(said), "formula": appids[:TOP],
              "popular": sorted(appids, key=lambda a: -engine.catalog.games[a].players)[:TOP]}
    for variant in VARIANTS:
        record[variant] = select(wish, untagged, views, said, variant, key)
    return record


def picked(record: dict, method: str) -> list[str]:
    return record[method] if isinstance(record[method], list) else record[method]["picks"]


def save(name: str, content: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{name}.json"
    path.write_text(json.dumps(content, ensure_ascii=False, indent=1), "utf-8")
    return path


def common_summary(records: list[dict], engine) -> dict:
    players = lambda a: engine.catalog.games[a].players
    out = {}
    for method in ("formula", "popular", *VARIANTS):
        own = {"players_median": statistics.median(players(a) for r in records for a in picked(r, method)),
               "same_as_formula": round(statistics.mean(
                   len(set(picked(r, method)) & set(r["formula"])) for r in records) / TOP, 3)}
        if method in VARIANTS:
            seconds = sorted(r[method]["seconds"] for r in records)
            first = [p <= 5 for r in records if len(r["pool"]) == POOL for p in r[method]["positions"]]
            own.update(seconds_median=statistics.median(seconds), seconds_max=seconds[-1],
                       repeated=sum(r[method]["repeated"] for r in records),
                       from_first_five=round(statistics.mean(first), 3) if first else None)  # 0.25 by chance
        out[method] = own
    return out


def run_users(engine, reader, retriever, layer: str, count: int, limit: int, offset: int) -> None:
    from eval.crs.constraints import dump_games
    from eval.crs.run_e1 import TITLES_QUERY, layer_anchor, select_users
    from eval.crs.simulator import opening_tags
    from eval.crs.utterance import load_tag_names, opening_text

    titles = {row["appid"]: row["name"] or "" for row in reader.query(TITLES_QUERY)}
    names = load_tag_names()
    users, _ = select_users(reader, dump_games(reader), engine.catalog.keys, count, titles, layer, "dev", offset)

    def opening(user):
        anchor = layer_anchor(user, layer)
        tags = opening_tags(user.target, engine.catalog.keys, 0)
        state = ChatState(include=tags, anchors=[anchor.appid] if anchor else [],
                          relation=anchor.relation if anchor else None)
        text = opening_text(user.player_id, 0, tags, names, titles[anchor.appid] if anchor else None, state.relation)
        own = retriever.excluding_player(user.player_id)
        pool = [c.appid for c in own.retrieve(state, POOL)]
        return user, state, text, own, len(pool) > TOP and user.target.appid in pool

    with ThreadPoolExecutor(4) as workers:
        openings = list(workers.map(opening, users))
    usable = [o for o in openings if o[-1]][:limit]
    print(f"{layer}: target among the {POOL} for {sum(o[-1] for o in openings)} of {len(users)} users", flush=True)
    records = []
    for i, (user, state, text, own, _) in enumerate(usable):
        record = compare(engine, reader, own, state, text, [], [], f"{layer}-{offset + i}", user.player_id)
        if record:
            records.append({**record, "target": user.target.appid, "layer": layer})
    summary = common_summary(records, engine)
    for method, own in summary.items():
        own["target_in_top"] = sum(r["target"] in picked(r, method) for r in records)
    summary["n"] = len(records)
    summary["by_chance"] = round(sum(TOP / len(r["pool"]) for r in records), 1)
    summary["users"], summary["reachable"] = len(users), sum(o[-1] for o in openings)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(save(f"users_{layer}", {"prompt": PROMPT, "summary": summary, "records": records}))


def read_wish(engine, text: str) -> tuple[ChatState, list[str], list[str]]:
    """The state of a first turn with `text`, the words without a tag, and their English renderings."""
    from app.api import main

    main._parse("ゲーム")  # loads the parser
    parser = main._parser_box["parser"]
    mentions, link = [], type(parser).link

    def spy(self, text, own, candidates):
        mentions.extend(own)
        return link(self, text, own, candidates)

    type(parser).link = spy
    try:
        state, updates, understood = engine.updates(DialogueRequest(text=text), ChatState())
    finally:
        type(parser).link = link
    untagged = understood["unmatched"]
    english = [m.english for m in mentions if m.text in untagged and m.polarity == "include" and m.english]
    return engine.apply(state, DialogueRequest(text=text), updates), untagged, english


def run_wishes(engine, reader, retriever, ids: list[str] | None, path: Path) -> None:
    records = []
    for line in path.read_text("utf-8").splitlines():
        item = json.loads(line)
        if ids and item["id"] not in ids:
            continue
        state, untagged, english = read_wish(engine, item["text"])
        record = compare(engine, reader, retriever, state, item["text"], untagged, english, item["id"])
        if record is None:
            print(item["id"], "too few games", flush=True)
            continue
        record["state"] = state.model_dump(include={"include", "exclude", "anchors", "relation", "max_price"})
        records.append(record)
        print(item["id"], item["text"], "| 条件", state.include, "避", state.exclude, "| タグなし", untagged, english,
              "| レビューあり", record["with_reviews"], "/", len(record["pool"]), flush=True)
    summary = common_summary(records, engine)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    names = {a: engine.names.game(a)["name"] for r in records for a in r["pool"]}
    info = game_info(reader, list(names))
    out = save("wishes", {"prompt": PROMPT, "summary": summary, "names": names, "records": records})
    sheet = []  # one line per (wish, game), in an order that says nothing about the method
    for r in records:
        games = {a for m in ("formula", *VARIANTS) for a in picked(r, m)}
        for appid in order(sorted(games), "shuffled", "sheet:" + r["id"]):
            sheet.append({"id": r["id"], "wish": r["wish"], "appid": appid, "name": names[appid],
                          "price": engine.catalog.games[appid].price, "year": info[appid]["year"],
                          "tags": info[appid]["top_tags"], "score": None})
    sheet_path = out.with_name(out.stem + "_sheet.jsonl")
    sheet_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sheet), "utf-8")
    print(out, sheet_path, len(sheet))


def bootstrap(differences: list[float], resamples: int = 10000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(resamples))
    return round(means[int(0.025 * resamples)], 3), round(means[int(0.975 * resamples)], 3)


def report(sheet_path: Path) -> None:
    rows = [json.loads(line) for line in sheet_path.read_text("utf-8").splitlines()]
    score = {(row["id"], row["appid"]): row["score"] for row in rows}
    if None in score.values():
        raise SystemExit("the sheet has games without a score")
    run = json.loads(sheet_path.with_name(sheet_path.name.replace("_sheet.jsonl", ".json")).read_text("utf-8"))
    mean = {m: {r["id"]: statistics.mean(score[r["id"], a] for a in picked(r, m)) for r in run["records"]}
            for m in ("formula", *VARIANTS)}
    # marked by hand before the scoring: a part of the wish that no tag of the graph covers
    beyond = {item["id"] for line in WISHES.read_text("utf-8").splitlines() if (item := json.loads(line))["beyond_tags"]}
    for part, keep in (("all", lambda r: True), ("a part no tag covers", lambda r: r["id"] in beyond),
                       ("tags cover all of it", lambda r: r["id"] not in beyond)):
        ids = [r["id"] for r in run["records"] if keep(r)]
        if not ids:
            continue
        print(f"\n{part}: {len(ids)} wishes")
        for m in ("formula", *VARIANTS):
            line = f"  {m:9} mean score {statistics.mean(mean[m][i] for i in ids):.2f}"
            if m != "formula":
                d = [mean[m][i] - mean["formula"][i] for i in ids]
                line += (f"  difference {statistics.mean(d):+.2f} {bootstrap(d)}  better {sum(x > 0 for x in d)}, "
                         f"same {sum(x == 0 for x in d)}, worse {sum(x < 0 for x in d)}")
            print(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("users", "wishes", "report"))
    parser.add_argument("sheet", nargs="?", type=Path)
    parser.add_argument("--layer", default="none")
    parser.add_argument("--users", type=int, default=300)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--wishes", type=Path, default=WISHES)
    args = parser.parse_args()
    if args.what == "report":
        return report(args.sheet)
    from app.api.chat_queries import GraphRetriever
    from app.api.main import get_dialogue_engine, get_graph_reader

    engine, reader = get_dialogue_engine(), get_graph_reader()
    retriever = GraphRetriever(reader, soft_weight=TIER_WEIGHT, soft_tier=True)
    if args.what == "users":
        run_users(engine, reader, retriever, args.layer, args.users, args.limit, args.offset)
    else:
        run_wishes(engine, reader, retriever, args.ids, args.wishes)


if __name__ == "__main__":
    main()

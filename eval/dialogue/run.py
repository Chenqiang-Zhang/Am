import argparse
import json
import time
from pathlib import Path

from eval.dialogue import button_user, persona_user
from eval.dialogue.methods import DIALOGUE_METHODS, LIST_METHODS, build_dialogue_method, build_list_method
from eval.dialogue.metrics import find_hit, print_summary
from utils.graph_reader import get_graph_reader

USERS = {"button": button_user, "persona": persona_user}
DEFAULT_COUNTS = {"button": 300, "persona": 100}
DEFAULT_METHODS = {
    "button": ["graph", "vector", "popularity"],
    "persona": ["graph", "vector", "popularity", "item_knn"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", choices=["button", "persona"], required=True)
    parser.add_argument("--count", type=int, help="number of dialogues per method")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", nargs="+", choices=DIALOGUE_METHODS + LIST_METHODS)
    parser.add_argument("--out", help="default: eval/results/dialogue_<user>.jsonl")
    args = parser.parse_args()

    count = args.count or DEFAULT_COUNTS[args.user]
    methods = args.methods or DEFAULT_METHODS[args.user]
    if args.user == "button" and "item_knn" in methods:
        parser.error("item_knn needs a play history, which the button user does not have")
    out_path = Path(args.out or f"eval/results/dialogue_{args.user}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    user = USERS[args.user]
    cases = user.choose_cases(count, args.seed)
    print(f"user={args.user} dialogues={len(cases)} turns={args.turns}", flush=True)
    engines = {}
    list_methods = {}
    for method in methods:
        if method in DIALOGUE_METHODS:
            engines[method] = build_dialogue_method(method, args.user)
        else:
            list_methods[method] = build_list_method(method, args.turns)

    records = []
    start = time.time()
    with out_path.open("w", encoding="utf-8") as out_file:
        for index, case in enumerate(cases, 1):
            for method in methods:
                method_start = time.time()
                record = {**case, "method": method, "lists": [], "error": None}
                if method in list_methods:
                    record["lists"] = list_methods[method](case)
                else:
                    try:
                        record.update(user.talk(engines[method], case, args.turns))
                    except Exception as error:
                        record["error"] = repr(error)
                record["hit_turn"], record["hit_rank"] = find_hit(record["lists"], case["target"])
                record["seconds"] = round(time.time() - method_start, 2)
                records.append(record)
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_file.flush()
            if index % 10 == 0:
                print(f"{index}/{len(cases)} dialogues, {time.time() - start:.0f}s", flush=True)

    print_summary(records, methods, args.turns)
    get_graph_reader().close()


if __name__ == "__main__":
    main()

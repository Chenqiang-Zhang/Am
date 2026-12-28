"""The dialogue's checked parser (app/api/dialogue_reading.py) on the E2 questions, which are dev for it: its check
prompt names some of their words, so these scores say only that the check does not cost correct links.

    python -m eval.crs.check_proto
"""

import argparse
import json

from app.api.chat_nlu import load_parser, ollama_complete
from app.api.dialogue_reading import CheckedParser
from eval.crs.direct_proto import EXTRA, OUT, report
from eval.crs.e2 import load_questions, score


def main() -> None:
    from app.api.main import get_graph_reader

    args = argparse.ArgumentParser()
    args.add_argument("--model", default="qwen3.5:9b")
    model = args.parse_args().model
    parser = CheckedParser(load_parser(get_graph_reader()), lambda m, s: ollama_complete(m, s, model=model))
    for text in EXTRA:
        parse = parser.parse(text)
        print(text, "->", parse.model_dump_json(include={"include", "exclude", "unmatched", "instead"}), flush=True)
    questions = load_questions()
    parses = {q["id"]: parser.parse(q["text"]).model_dump() for q in questions}
    report(f"checked {model}", questions, parses)
    print(f"whole parse exact {sum(score(q, parses[q['id']])['exact'] for q in questions)}/60")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check_{model.replace(':', '_')}.json").write_text(json.dumps(parses, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    main()

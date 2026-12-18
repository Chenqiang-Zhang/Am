"""Build the dialogue screen's mock data from recorded E1-pre dialogues of retriever G.

Each picked dialogue becomes a list of turns in the shape the dialogue API is meant to return (see
src/types/dialogue.ts): what the user said, the state, the ten games shown with their graph evidence, and the
question asked. Names, prices and images come from the graph. Run inside the api container:

    python app/web/scripts/build_dialogue_mock.py data/eval/e1_pre/<run> [<run> ...]

Writes app/web/src/mocks/dialogues.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.api.chat_queries import GraphRetriever  # noqa: E402
from app.api.chat_questioner import POOL_SIZE, QuestionCatalog, load_catalog  # noqa: E402
from app.api.chat_state import Candidate, ChatState, record_shown  # noqa: E402
from app.api.dialogue_view import Names, candidate_view, game_info, question_why, state_view  # noqa: E402
from utils.graph_reader import GraphReader  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "src" / "mocks" / "dialogues.json"
PER_RELATION = 2  # dialogues per relation (and for no anchor)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def length(dialogue: dict) -> int:
    """How much of the dialogue there is to show: 2 for a hit at turn 3 or later after two questions, 1 for a
    hit after at least one question, 0 for any other hit, -1 for a miss."""
    if not dialogue["success_turn"]:
        return -1
    if dialogue["success_turn"] >= 3 and dialogue["questions"] >= 2:
        return 2
    return 1 if dialogue["questions"] >= 1 else 0


def pick(dialogues: list[dict], relation: str | None) -> list[dict]:
    """G hits with this relation, the longest dialogues first (a strong anchor often hits at turn 1), one per
    player. Players come in id order, so runs on the same users tend to show the same people."""
    mine = [d for d in dialogues if d["group"] == "G" and d.get("relation") == relation
            and (relation is None or d.get("anchored", True)) and length(d) >= 0]
    mine.sort(key=lambda d: (-length(d), d["dialogue_id"]))
    picked, players = [], set()
    for dialogue in mine:
        if dialogue["player_id"] not in players:
            picked.append(dialogue)
            players.add(dialogue["player_id"])
    return picked[:PER_RELATION]


class Context:
    """What it takes to rebuild the questioner's pool: G's retriever and the question catalog."""

    def __init__(self, reader: GraphReader) -> None:
        self.reader = reader
        self.retriever = GraphRetriever(reader)
        self.catalog: QuestionCatalog = load_catalog(reader)
        self.info: dict[str, dict] = {}  # game_info for the games shown, filled before building


def question_info(turn: dict, question: str, player_id: str, context: Context, names: Names) -> dict:
    """Why this question, from the pool retrieved again for the state after the list was shown, as the simulator
    did. The pool must have the logged size; otherwise the run was made with other code and the script stops.
    """
    state = record_shown(ChatState(**turn["state_after"]), [c["appid"] for c in turn["shown"]])
    pool = context.retriever.excluding_player(player_id).retrieve(state, POOL_SIZE)
    if len(pool) != turn["pool_size"]:
        raise SystemExit(f"{turn['dialogue_id']} turn {turn['turn']}: pool {len(pool)} != logged {turn['pool_size']}")
    return question_why(question, pool, turn["entropy"] or {}, context.catalog, names)


def build(dialogue: dict, turns: list[dict], names: Names, context: Context, run: str) -> dict:
    answers = {question: answer for question, answer in dialogue["answers"]}
    view_turns = []
    previous_question = None
    for turn in turns:
        update = turn["update"]
        user: dict = {
            "include": [names.attribute(key) for key in update["include"]],
            "exclude": [names.attribute(key) for key in update["exclude"]],
            "anchors": [names.game(appid) for appid in update["anchors"]],
            "relation": update["relation"],
        }
        if previous_question is not None:
            user["answer"] = {"question": names.attribute(previous_question),
                              "answer": answers.get(previous_question)}
        state = ChatState(**turn["state_after"])
        candidates = [
            candidate_view(Candidate(**candidate), state, context.catalog, names, context.info,
                           is_target=candidate["appid"] == dialogue["target"])
            for candidate in turn["shown"]
        ]
        question = turn["question"]
        why = question_info(turn, question, dialogue["player_id"], context, names) if question else None
        view_turns.append({
            "turn": turn["turn"],
            "user": user,
            "state": state_view(state, names),
            "candidates": candidates,
            "question": names.attribute(question) if question else None,
            "answer": answers.get(question) if question else None,
            "why": why,
            "hit_rank": next((i + 1 for i, c in enumerate(candidates) if c["is_target"]), None),
        })
        previous_question = question
    return {
        "id": dialogue["dialogue_id"],
        "run": run,
        "relation": dialogue.get("relation"),
        "anchor": names.game(dialogue["anchor"]) if dialogue.get("anchor") else None,
        "target": names.game(dialogue["target"]),
        "turns": view_turns,
    }


def main() -> None:
    runs = [Path(arg) for arg in sys.argv[1:]]
    if not runs:
        raise SystemExit(__doc__)
    reader = GraphReader()
    names = Names(reader)
    context = Context(reader)
    result = []
    taken: dict[str | None, int] = {}  # per relation over all runs: the first runs given win
    for run in runs:
        dialogues = load_jsonl(run / "dialogues.jsonl")
        relations = sorted({d.get("relation") for d in dialogues}, key=lambda r: r or "")
        picked = []
        for relation in relations:
            room = PER_RELATION - taken.get(relation, 0)
            mine = pick(dialogues, relation)[:max(room, 0)]
            taken[relation] = taken.get(relation, 0) + len(mine)
            picked += mine
        wanted = {d["dialogue_id"] for d in picked}
        turns: dict[str, list[dict]] = {}
        for line in (run / "turns.jsonl").open(encoding="utf-8"):
            if any(dialogue_id in line for dialogue_id in wanted):
                turn = json.loads(line)
                if turn["dialogue_id"] in wanted:
                    turns.setdefault(turn["dialogue_id"], []).append(turn)
        shown = [c["appid"] for dialogue_turns in turns.values() for turn in dialogue_turns for c in turn["shown"]]
        context.info.update(game_info(reader, [appid for appid in shown if appid not in context.info]))
        for dialogue in picked:
            ordered = sorted(turns[dialogue["dialogue_id"]], key=lambda turn: turn["turn"])
            result.append(build(dialogue, ordered, names, context, run.name))
    reader.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"dialogues": result}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(result)} dialogues to {OUT}")


if __name__ == "__main__":
    main()

import statistics
from collections import defaultdict


def find_hit(lists: list[list[str]], target: str) -> tuple[int | None, int | None]:
    for turn_number, appids in enumerate(lists, 1):
        if target in appids:
            return turn_number, appids.index(target) + 1
    return None, None


def print_summary(records: list[dict], methods: list[str], turns: int) -> None:
    for method in methods:
        group = [record for record in records if record["method"] == method]
        if not group:
            continue
        rates = []
        for turn_number in range(1, turns + 1):
            hits = 0
            for record in group:
                if record["hit_turn"] is not None and record["hit_turn"] <= turn_number:
                    hits += 1
            rates.append(f"SR@{turn_number}={hits / len(group):.3f}")
        errors = sum(1 for record in group if record["error"])
        line = f"{method} n={len(group)} {' '.join(rates)} errors={errors}"

        ratings = []
        action_counts: dict[str, int] = defaultdict(int)
        for record in group:
            interview = record.get("interview")
            if interview and "rating" in interview:
                ratings.append(interview["rating"])
            for action in record.get("actions", [])[1:]:
                action_counts[action["action"]] += 1
        if ratings:
            line += f" interview_mean={statistics.mean(ratings):.2f} (n={len(ratings)})"
        if action_counts:
            line += f" actions={dict(action_counts)}"
        print(line)

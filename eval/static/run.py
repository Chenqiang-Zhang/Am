import argparse
import random
import statistics
from collections import Counter, defaultdict

from eval.graph_data import MIN_PLAYERS_PER_GAME, POPULAR_GAMES, load_play_records, load_tag_ids_by_game
from eval.static.metrics import coverage_at_k, diversity_at_k, hit_rate_at_k, ndcg_at_k, novelty_at_k, reciprocal_rank
from eval.static.methods import group_appids_by_player, rank_by_graph, rank_by_item_knn, rank_by_popularity
from utils.graph_reader import get_graph_reader

METRIC_NAMES = ["HR", "NDCG", "coverage", "diversity", "novelty"]
METHOD_NAMES = ["popularity", "item_knn", "graph"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=300)
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20, 50, 100])
    parser.add_argument("--depth", type=int, default=1000, help="length of each ranking; MRR is computed over it")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_NAMES,
        default=METHOD_NAMES,
    )
    args = parser.parse_args()

    reader = get_graph_reader()
    play_records = load_play_records(reader)
    tag_ids_by_game = load_tag_ids_by_game(reader)
    appids_by_player = group_appids_by_player(play_records)
    player_counts = Counter(appid for _, appid, _ in play_records)
    appids_by_popularity = sorted(player_counts, key=lambda appid: (-player_counts[appid], appid))
    popular_appids = set(appids_by_popularity[:POPULAR_GAMES])
    hidden_candidates = {}
    for player_id, appids in appids_by_player.items():
        candidates = []
        for appid in sorted(appids):
            if appid not in popular_appids and player_counts[appid] >= MIN_PLAYERS_PER_GAME:
                candidates.append(appid)
        if len(appids) >= 2 and candidates:
            hidden_candidates[player_id] = candidates
    eligible_players = sorted(hidden_candidates)

    builders = {
        "popularity": lambda: rank_by_popularity(play_records),
        "item_knn": lambda: rank_by_item_knn(play_records),
        "graph": lambda: rank_by_graph(),
    }
    methods = {name: builders[name]() for name in METHOD_NAMES if name in args.methods}
    depth = max(args.depth, max(args.k))
    values_by_setting = defaultdict(list)

    for run in range(args.runs):
        random_generator = random.Random(args.seed + run)
        players = random_generator.sample(eligible_players, min(args.users, len(eligible_players)))
        hidden_appid = {player_id: random_generator.choice(hidden_candidates[player_id]) for player_id in players}
        for method_name, rank_games in methods.items():
            ranked_by_player = {
                player_id: rank_games(player_id, depth, {hidden_appid[player_id]}) for player_id in players
            }
            mrr = sum(reciprocal_rank(ranked_by_player[p], hidden_appid[p]) for p in players) / len(players)
            values_by_setting[(method_name, 0, "MRR")].append(mrr)
            for k in args.k:
                hit_rate = sum(hit_rate_at_k(ranked_by_player[p], hidden_appid[p], k) for p in players) / len(players)
                ndcg = sum(ndcg_at_k(ranked_by_player[p], hidden_appid[p], k) for p in players) / len(players)
                diversity = sum(
                    diversity_at_k(ranked_by_player[p], tag_ids_by_game, k) for p in players
                ) / len(players)
                novelty = sum(
                    novelty_at_k(ranked_by_player[p], player_counts, len(appids_by_player), k) for p in players
                ) / len(players)
                coverage = coverage_at_k(list(ranked_by_player.values()), len(tag_ids_by_game), k)
                run_values = {
                    "HR": hit_rate,
                    "NDCG": ndcg,
                    "coverage": coverage,
                    "diversity": diversity,
                    "novelty": novelty,
                }
                for metric_name in METRIC_NAMES:
                    values_by_setting[(method_name, k, metric_name)].append(run_values[metric_name])
        print(f"run {run + 1}/{args.runs} done")

    print(f"users={args.users} runs={args.runs} (mean ± standard deviation)")
    for method_name in methods:
        print(method_name)
        mrr_values = values_by_setting[(method_name, 0, "MRR")]
        mrr_deviation = 0.0
        if len(mrr_values) >= 2:
            mrr_deviation = statistics.stdev(mrr_values)
        print(f"  MRR(depth={depth})={statistics.mean(mrr_values):.4f}±{mrr_deviation:.4f}")
        for k in args.k:
            parts = []
            for metric_name in METRIC_NAMES:
                values = values_by_setting[(method_name, k, metric_name)]
                mean = statistics.mean(values)
                deviation = 0.0
                if len(values) >= 2:
                    deviation = statistics.stdev(values)
                parts.append(f"{metric_name}={mean:.4f}±{deviation:.4f}")
            print(f"  K={k}: " + " ".join(parts))
    reader.close()


if __name__ == "__main__":
    main()

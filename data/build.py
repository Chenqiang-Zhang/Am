import argparse

from data.steps.collect import collect_ucsd
from data.steps.download import download_ucsd_files
from data.steps.extract_aspects import extract_aspects
from data.steps.load import load_graph

STEPS = ["download", "collect", "aspects", "load"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    parser.add_argument("--games", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if "download" in args.steps:
        download_ucsd_files()
    if "collect" in args.steps:
        collect_ucsd(args.games)
    if "aspects" in args.steps:
        extract_aspects(workers=args.workers)
    if "load" in args.steps:
        load_graph()


if __name__ == "__main__":
    main()

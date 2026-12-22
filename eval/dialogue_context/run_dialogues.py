"""Run typed dialogues (sim_user.py) against one version of the dialogue system, end to end, and score them.

A version is a repo folder plus how its screen sends a typed message while a question is pending:
--screen legacy_1fdd953 runs the emulator screens/legacy_1fdd953.mjs (what LiveDialogue.tsx's onSubmit at 1fdd953
sends: {"text"}, or {"answer"} with or without "text"), exactly as run_cases.py calls it; --screen passthrough sends
{"text": message} whole, for a version whose screen leaves typed replies to the server. With no question pending
every version's screen sends {"text": message}.

The engine runs in a worker subprocess with cwd = the repo, the repo first on sys.path, NLU_MODEL = --model,
DIALOGUE_EXPLAIN=0 (no reply LLM) and DIALOGUE_LOG_ROOT = a folder under dialogue_context/sim_logs in the temporary folder, built as
the API builds it: that repo's app.api.main.get_dialogue_engine() (which reads the repo's .env). Nothing is written
under the repo's data/: chat_nlu.py's embedding cache (data/nlu) is read through links in the log folder (a cache it
lacks is written there), and an audit hook refuses any write under data/.

The user side (sim_user.py and the metrics of report_dialogues.py) is this work tree's code. It imports only from
this folder and from eval/crs modules, which must be byte-identical in the repo and in this work tree (checked
before the run: USER_SIDE_FILES), so the same users type the same way against any version. The users come from
the repo's graph through E1's own selection on the DEV split; summary.json records their hash (population_sha256),
which report_dialogues.py compares across runs.

Threads: --workers dialogues run side by side in the worker, sharing one engine. DialogueEngine is safe for this
(the API serves it from FastAPI's thread pool too): GraphReader opens a session per query on the thread-safe
neo4j driver, GraphRetriever guards its caches with locks, main._parse loads the parser under a lock and
Parser.parse only reads its indexes and calls Ollama over HTTP, and the questioner is stateless. The screen
emulator is a node subprocess per call. Keep --workers at 2 or less: Ollama is shared.

Output in --out: dialogues.jsonl (one dialogue per line, in the order of the users and seeds; see sim_user.
run_dialogue for the fields), summary.json ({"run": what ran, "metrics": report_dialogues.summarize}) and
job.json. A dialogue that raises is recorded with its error and the run goes on; a turn that fails with an I/O
error (Ollama, the graph) is retried once. After the run every message is re-made from the recorded responses
alone (sim_user.replay, no engine): run.replay.mismatched must be 0, i.e. the users' texts depend on nothing but
what the screen showed them.

Determinism: the users' side is exact (replay). The system's side rests on Ollama: the 1fdd953 parser asks with
temperature 0 and seed 0, and re-runs of 26 dialogues with --workers 2 under changing load gave the same states,
lists and questions turn by turn (2026-12-21/22, qwen2.5:7b-instruct). Batching inside Ollama could still change
an answer; if two runs of one version differ, re-run with --workers 1 before reading anything into it.

usage (the project's venv):
  python eval/dialogue_context/run_dialogues.py \\
      --repo <repo> --screen legacy_1fdd953 --model qwen2.5:7b-instruct \\
      --mode typed --layer none --users 50 --out <results>/old-typed-none
  optional: --seeds K (1)  --workers W (2)  --bank PATH (phrases_ja.json here)  --env KEY=VALUE (repeatable,
            e.g. DIALOGUE_RETRIEVER=hard)  --no-warmup  --overwrite  --node PATH  --python PATH
            --allow-user-side-diff (run although the repo's eval/crs differs from this work tree's)
"""

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK_TREE = HERE.parents[1]
SCREENS = HERE / "screens"
PASSTHROUGH = "passthrough"
LOG_BASE = Path(tempfile.gettempdir()) / "dialogue_context" / "sim_logs"
DEFAULT_BANK = HERE / "phrases_ja.json"
WARMUP = "ホラーゲーム"  # one turn before the dialogues, so that no dialogue's time includes loading the parser
SCREEN_TIMEOUT = 60
# what the user side runs on in the worker (imported from the repo's eval package): must be byte-identical
HARNESS_FILES = ("sim_user.py", "run_dialogues.py", "report_dialogues.py")
USER_SIDE_FILES = ("eval/__init__.py", "eval/crs/__init__.py", "eval/crs/simulator.py", "eval/crs/run_e1.py",
                   "eval/crs/constraints.py", "eval/crs/utterance.py", "eval/crs/baselines.py", "eval/crs/vector.py",
                   "eval/crs/tag_names_ja.json", "eval/metrics.py", "eval/stats.py")
# what those reach in the repo (recorded only: a change that alters the users shows in population_sha256)
USER_SIDE_REACHES = ("app/api/chat_questioner.py", "app/api/chat_queries.py", "app/api/chat_state.py",
                     "utils/graph_reader.py")


# ---- the parent ----

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="the version's repo folder")
    screens = sorted(path.stem for path in SCREENS.glob("*.mjs")) + [PASSTHROUGH]
    parser.add_argument("--screen", required=True, choices=screens,
                        help="screen emulator for typed text while a question is pending, or passthrough")
    parser.add_argument("--model", required=True, help="the parser's Ollama model (NLU_MODEL)")
    parser.add_argument("--mode", required=True, choices=("typed", "button"))
    parser.add_argument("--layer", required=True, choices=("none", "similar"))
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bank", default=str(DEFAULT_BANK), help="the phrase bank (phrases_ja.json format)")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="more environment")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="replace the outputs already in --out")
    parser.add_argument("--node", default=shutil.which("node"), help="node for the screen emulator")
    parser.add_argument("--python", default=sys.executable, help="python for the worker (default: this one)")
    parser.add_argument("--allow-user-side-diff", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def inside(path: Path, folder: Path) -> bool:
    path, folder = Path(os.path.realpath(path)), Path(os.path.realpath(folder))
    return path == folder or folder in path.parents


def git(repo: Path, *args: str) -> str | None:
    """A read-only git command (GIT_OPTIONAL_LOCKS=0: status does not refresh the index either)."""
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30,
                              env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def user_side_check(repo: Path) -> dict:
    files = {}
    for name in USER_SIDE_FILES:
        mine, theirs = sha256(WORK_TREE / name), sha256(repo / name)
        files[name] = {"sha256": theirs, "same": mine is not None and mine == theirs}
    reaches = {name: sha256(repo / name) for name in USER_SIDE_REACHES}
    return {"identical": all(item["same"] for item in files.values()), "files": files, "reaches": reaches}


def parent(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    if not (repo / "app" / "api" / "main.py").exists():
        raise SystemExit(f"{repo} has no app/api/main.py")
    screen = None
    if args.screen != PASSTHROUGH:
        screen = SCREENS / f"{args.screen}.mjs"
        if not args.node:
            raise SystemExit("node not found: pass --node")
    bank = Path(args.bank).resolve()
    if not bank.exists():
        raise SystemExit(f"no phrase bank at {bank}")
    if args.users < 1 or args.seeds < 1 or args.workers < 1:
        raise SystemExit("--users, --seeds and --workers must be at least 1")
    out = Path(args.out).resolve()
    if inside(out, repo / "data") or inside(out, WORK_TREE / "data"):
        raise SystemExit(f"{out} is under a data/ folder")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dialogues.jsonl").exists() and not args.overwrite:
        raise SystemExit(f"{out} already holds dialogues.jsonl: pass --overwrite or another --out")
    checked = user_side_check(repo)
    if not checked["identical"]:
        differ = [name for name, item in checked["files"].items() if not item["same"]]
        message = f"the user side differs between {repo} and {WORK_TREE}: {', '.join(differ)}"
        if not args.allow_user_side_diff:
            raise SystemExit(message + " (--allow-user-side-diff to run anyway)")
        print("warning: " + message)
    extra_env = {}
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--env wants KEY=VALUE, got {item!r}")
        extra_env[key] = value

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_root = LOG_BASE / f"{out.name}-{stamp}"
    log_root.mkdir(parents=True, exist_ok=True)
    commit = git(repo, "rev-parse", "HEAD")
    changed = git(repo, "status", "--porcelain", "--untracked-files=no")
    job = {
        "repo": str(repo), "commit": commit, "tracked_files_changed": len(changed.splitlines()) if changed else 0,
        "screen": args.screen, "screen_path": str(screen) if screen else None, "node": args.node,
        "model": args.model, "mode": args.mode, "layer": args.layer, "users": args.users, "seeds": args.seeds,
        "workers": args.workers, "bank": str(bank), "out": str(out), "log_root": str(log_root),
        "warmup": not args.no_warmup, "env": extra_env, "user_side": checked, "work_tree": str(WORK_TREE),
    }
    job_path = out / "job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=1), "utf-8")
    env = {**os.environ, **extra_env, "NLU_MODEL": args.model, "DIALOGUE_EXPLAIN": "0",
           "DIALOGUE_LOG_ROOT": str(log_root), "PYTHONUNBUFFERED": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}  # no __pycache__ in the repo (the main folder is read-only to us)
    print(f"repo {repo} @ {(commit or '?')[:7]}" + (f" ({job['tracked_files_changed']} tracked files changed)"
                                                    if changed else ""))
    print(f"screen {args.screen} | model {args.model} | mode {args.mode} | layer {args.layer} | "
          f"{args.users} users x {args.seeds} seeds | {args.workers} workers | bank {bank}")
    print(f"out {out} | engine log {log_root}", flush=True)
    code = subprocess.run([args.python, str(Path(__file__).resolve()), "--worker", str(job_path)],
                          cwd=repo, env=env).returncode
    summary_path = out / "summary.json"
    if summary_path.exists():
        import report_dialogues

        summary = json.loads(summary_path.read_text("utf-8"))
        print()
        print(report_dialogues.format_tables({out.name: summary["metrics"]}))
    return code


# ---- the worker: runs inside the repo ----

def guard_data(repo: str) -> str:
    """An audit hook that refuses any write, rename or removal under the repo's data/ (resolved: the work
    tree's data/ is a link to the main folder's)."""
    protected = os.path.realpath(os.path.join(repo, "data"))
    prefix = protected + os.sep
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

    def under(path) -> bool:
        if path is None or isinstance(path, int):
            return False
        try:
            real = os.path.realpath(os.fsdecode(path))
        except (TypeError, ValueError, OSError):
            return False
        return real == protected or real.startswith(prefix)

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                (isinstance(flags, int) and flags & write_flags)
            if writing and under(path):
                raise PermissionError(f"refused: a write under {protected} ({path})")
        elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.truncate", "os.chmod", "os.utime"):
            if args and under(args[0]):
                raise PermissionError(f"refused: {event} under {protected} ({args[0]})")
        elif event == "os.rename":  # also os.replace: the source goes, the destination is written
            if any(under(path) for path in args[:2]):
                raise PermissionError(f"refused: {event} under {protected} ({args[:2]})")
        elif event in ("os.symlink", "os.link"):  # only the new link is written; its target may be anywhere
            if len(args) > 1 and under(args[1]):
                raise PermissionError(f"refused: {event} under {protected} ({args[1]})")

    sys.addaudithook(hook)
    return protected


def guard_nlu_cache(nlu, repo: str, log_root: Path) -> str | None:
    """chat_nlu.py's embedding cache read through links in the log folder (as run_cases.guard_writes does): a
    cache it lacks is written there, never under data/."""
    cache = getattr(nlu, "CACHE_ROOT", None) if nlu is not None else None
    if cache is None:
        return None
    source = Path(cache) if Path(cache).is_absolute() else Path(repo) / cache
    overlay = log_root / "nlu_cache"
    overlay.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*")) if source.is_dir() else []:
        link = overlay / path.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(path.resolve())
    nlu.CACHE_ROOT = overlay
    return str(overlay)


def make_screen(job: dict):
    """(typed text, pending question) -> (the fields the version's screen sends, what the emulator was given)."""
    if job["screen_path"] is None:
        return lambda text, question: ({"text": text}, {"screen": PASSTHROUGH})

    def emulate(text: str, question: dict) -> tuple[dict, dict]:
        given = {"message": text, "key": question.get("key"), "label": question.get("label") or "",
                 "kind": question.get("kind")}
        done = subprocess.run([job["node"], "--no-warnings", job["screen_path"], "--stdin", "--repo", job["repo"]],
                              input=json.dumps(given, ensure_ascii=False), capture_output=True, text=True,
                              timeout=SCREEN_TIMEOUT)
        if done.returncode != 0:
            raise RuntimeError(f"screen emulator failed: {done.stderr.strip()[-800:]}")
        info = {"screen": job["screen"], "given": given}
        if done.stderr.strip():
            info["stderr"] = done.stderr.strip()[-800:]
        return json.loads(done.stdout), info

    return emulate


def transient(error: BaseException) -> bool:
    return isinstance(error, (OSError, TimeoutError)) or type(error).__name__ == "ParserUnavailable"


class EngineTurn:
    """engine.turn for one dialogue, as the browser calls it: the last response's state and the screen's fields."""

    def __init__(self, engine, request_type, dialogue_id: str) -> None:
        self.engine = engine
        self.request_type = request_type
        self.dialogue_id = dialogue_id
        self.retries: list[str] = []

    def __call__(self, state: dict | None, fields: dict) -> dict:
        request = self.request_type(dialogue_id=self.dialogue_id, state=state, lang="ja", **fields)
        try:
            return self.engine.turn(request)
        except Exception as error:  # noqa: BLE001
            if not transient(error):
                raise
            self.retries.append(f"{type(error).__name__}: {error}"[:300])
            return self.engine.turn(request)


def progress(record: dict) -> str:
    turns = record["turns"]
    if record.get("error"):
        result = f"ERROR {record['error'][:160]}"
    elif record["success_turn"]:
        result = f"hit at turn {record['success_turn']} (rank {record['success_rank']})"
    else:
        result = "miss"
    seconds = [turn["seconds"] for turn in turns if turn.get("seconds") is not None]
    ok = sum(1 for turn in turns if (turn.get("understanding") or {}).get("ok"))
    lost_any = any((turn.get("lost") or {}).get("lost") for turn in turns)
    corrections = sum(1 for turn in turns if (turn.get("parts") or {}).get("correction"))
    return (f"{result} | {len(turns)} turns, understood {ok}/{len(turns)}, {corrections} corrections"
            f"{', target lost' if lost_any else ''}"
            + (f" | {sum(seconds) / len(seconds):.1f} s/turn" if seconds else ""))


def worker(job_path: Path) -> int:
    started = datetime.now(timezone.utc)
    clock_start = time.perf_counter()
    job = json.loads(job_path.read_text("utf-8"))
    repo = job["repo"]
    # this harness as it ran (report_dialogues warns when compared runs used another simulated user)
    harness = {name: sha256(HERE / name) for name in HARNESS_FILES}
    sys.path[:] = [repo, str(HERE)] + [entry for entry in sys.path if entry and
                                       Path(entry).resolve() not in (Path(repo).resolve(), HERE)]
    protected = guard_data(repo)
    import logging

    logging.getLogger("neo4j").setLevel(logging.ERROR)
    from app.api import main as api  # noqa: E402  (loads the repo's .env through utils.settings)

    import report_dialogues  # noqa: E402  (this folder)
    import sim_user  # noqa: E402  (this folder; its eval.crs imports resolve to the repo's identical files)

    out = Path(job["out"])
    log_root = Path(job["log_root"])
    engine = api.get_dialogue_engine()
    if hasattr(engine, "log_root"):
        engine.log_root = log_root
    try:
        nlu = importlib.import_module("app.api.chat_nlu")
    except Exception:  # noqa: BLE001 - a version without chat_nlu.py has no cache to guard
        nlu = None
    overlay = guard_nlu_cache(nlu, repo, log_root)
    request_type = getattr(api, "DialogueRequest", None) or importlib.import_module("app.api.dialogue").DialogueRequest

    bank = sim_user.Bank.load(job["bank"])
    population = sim_user.load_population(api.get_graph_reader(), job["users"], job["layer"])
    problems = sim_user.check_bank(bank, population.whitelist)
    print(f"users: {len(population.profiles)} DEV users (layer {job['layer']}), population "
          f"{population.sha256[:12]}, selection {population.selection}")
    for problem in problems[:15]:
        print(f"  bank: {problem}")
    if len(problems) > 15:
        print(f"  bank: ... {len(problems) - 15} more (summary.json run.bank.problems)")
    warmup_seconds = None
    if job["warmup"]:
        start = time.perf_counter()
        try:
            engine.turn(request_type(text=WARMUP, lang="ja"))
            warmup_seconds = round(time.perf_counter() - start, 3)
            print(f"warm-up turn {warmup_seconds:.1f}s", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"warm-up turn failed after {time.perf_counter() - start:.1f}s: {error!r}", flush=True)

    screen_fn = make_screen(job)
    todo = [(profile, seed) for profile in population.profiles for seed in range(job["seeds"])]
    lock = threading.Lock()
    partial = out / "dialogues.partial.jsonl"
    partial.write_text("", "utf-8")

    def run_one(profile, seed: int) -> dict:
        dialogue_id = f"dlgsim-{job['layer']}-{job['mode']}-s{seed}-{profile.player_id[:12]}"
        turn_fn = EngineTurn(engine, request_type, dialogue_id)
        try:
            record = sim_user.run_dialogue(profile, seed, job["mode"], job["layer"], bank, population.whitelist,
                                           turn_fn, screen_fn, population.facts)
        except Exception as error:  # noqa: BLE001 - e.g. a user the layer cannot run
            record = {"player": profile.player_id, "target": profile.target.appid, "layer": job["layer"],
                      "seed": seed, "mode": job["mode"], "turns": [], "success_turn": None, "success_rank": None,
                      "error": f"{type(error).__name__}: {error}"[:2000], "traceback": traceback.format_exc()[-4000:]}
        record["dialogue_id"] = dialogue_id
        record["retries"] = turn_fn.retries
        return record

    records: dict[int, dict] = {}
    width = len(str(len(todo)))
    with ThreadPoolExecutor(job["workers"]) as pool:
        futures = {pool.submit(run_one, profile, seed): index for index, (profile, seed) in enumerate(todo)}
        for done, future in enumerate(as_completed(futures), 1):
            index = futures[future]
            record = future.result()
            records[index] = record
            with lock:
                with partial.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[{done:>{width}}/{len(todo)}] {record['player'][:10]} seed {record['seed']}: "
                      f"{progress(record)}", flush=True)

    dialogues = [records[index] for index in range(len(todo))]
    with (out / "dialogues.jsonl").open("w", encoding="utf-8") as file:
        for record in dialogues:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial.unlink()
    # every message re-made from the recorded responses alone (no engine, no LLM): the user's side must be a
    # function of what the screen showed, so the same responses always give the same texts
    profiles = {profile.player_id: profile for profile in population.profiles}
    mismatched = {}
    for record in dialogues:
        if record.get("turns"):
            differ = sim_user.replay(record, profiles[record["player"]], bank, population.whitelist)
            if differ:
                mismatched[record["dialogue_id"]] = differ
    replayed = {"dialogues": sum(1 for record in dialogues if record.get("turns")), "mismatched": len(mismatched),
                "details": dict(list(mismatched.items())[:20])}
    print(f"replay: {replayed['dialogues']} dialogues re-made from their responses, {len(mismatched)} differ",
          flush=True)
    run = {
        **{key: job[key] for key in ("repo", "commit", "tracked_files_changed", "screen", "model", "mode", "layer",
                                     "seeds", "workers", "env", "log_root", "user_side", "work_tree")},
        "users_requested": job["users"], "users": len(population.profiles),
        "population_sha256": population.sha256, "selection": population.selection,
        "bank": {"path": bank.path, "sha256": bank.sha256, "problems": problems},
        "harness": harness, "replay": replayed,
        "retriever": getattr(engine, "mode", None), "warmup_seconds": warmup_seconds, "nlu_cache": overlay,
        "data_guard": protected, "dialogues": len(dialogues),
        "errors": sum(1 for record in dialogues if record.get("error")),
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - clock_start, 1),
        "note": "seconds are rough: Ollama and the graph are shared with other runs",
    }
    summary = {"run": run, "metrics": report_dialogues.summarize(dialogues)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"wrote {out / 'dialogues.jsonl'} and summary.json: {len(dialogues)} dialogues, {run['errors']} with an "
          f"error, {run['seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sys.exit(worker(Path(sys.argv[2])))
    sys.exit(parent(parse_args()))

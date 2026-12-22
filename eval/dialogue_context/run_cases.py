"""Run the context cases through one version of the dialogue system: one turn per case, the case's message.

A version is a repo folder plus a screen emulator (screens/<name>.mjs). The engine runs in a subprocess with
cwd = the repo, the repo first on sys.path, NLU_MODEL = --model, DIALOGUE_EXPLAIN=0 (no reply LLM) and
DIALOGUE_LOG_ROOT = a folder under the system's temporary folder (never data/), and is built as the API builds it:
app.api.main.get_dialogue_engine() of that repo, which reads the repo's .env (graph and Ollama settings).

For each case:
1. The state: case.state, as the browser would send it back. When the history is not empty, also last_text (the
   last history turn with typed text), last_read (that turn's read include + exclude, less a key its button
   answered) and last_read_anchors (its read anchors), for versions that keep the last reading (bd6973d). Fields
   the version's ChatState does not have are left out. tentative_relation, which the case format lacks, is true
   when the state has anchors: in a case they can only come from typed text, which the system reads as tentative.
2. What the screen sends: {"text": message} when no question is pending. Otherwise the screen emulator gets the
   message and the question's key, label (the version's Names, in the case's lang) and kind, and prints the
   fields that version's LiveDialogue onSubmit sends: {"text"}, or {"answer"} with or without "text".
   A repo with eval/dialogue_context/adapter.py replaces steps 1 and 2: its build_request(case, names) returns
   the DialogueRequest fields, state included (lang defaults to the case's).
3. engine.turn(DialogueRequest(state=..., lang=case.lang, **fields)), timed; the response state is recorded.
   An exception is recorded in the case's prediction and the run goes on.

Output: one prediction per line in --out (the format is documented at the top of score.py), written as each case
finishes, and <out>.meta.json (repo, commit, screen, model, counts). The engine's own turn log goes to the log
folder (default: dialogue_context/case_logs/<out name> in the temporary folder); the embedding cache of chat_nlu.py is read from
the repo's data/nlu through links in that folder, so that nothing is ever written under data/.

usage (with the project's venv; the cases file and --out can be anywhere):
  python eval/dialogue_context/run_cases.py \\
      --repo <repo> --screen legacy_1fdd953 --model qwen2.5:7b-instruct \\
      --cases eval/dialogue_context/cases.jsonl --out <results>/old-qwen2.5.jsonl
  optional: --ids a,b,c (repeatable)  --limit N  --resume (keep the finished cases already in --out, rerun the rest
            and the failed ones)  --no-warmup  --log-root DIR  --env KEY=VALUE (repeatable, more environment for
            the engine, e.g. DIALOGUE_RETRIEVER=hard)  --node PATH  --python PATH
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCREENS = HERE / "screens"
LOG_BASE = Path(tempfile.gettempdir()) / "dialogue_context" / "case_logs"
ADAPTER = Path("eval") / "dialogue_context" / "adapter.py"
RECORDED = ("include", "exclude", "anchors", "relation", "max_price", "min_price")
WARMUP = "ホラーゲーム"  # one turn before the cases, so that the first case's time leaves out loading the parser
SCREEN_TIMEOUT = 60


# ---- the parent: checks, then the worker in the repo ----

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="the version's repo folder")
    parser.add_argument("--cases", required=True, help="cases JSON Lines")
    screens = sorted(path.stem for path in SCREENS.glob("*.mjs"))
    parser.add_argument("--screen", choices=screens, help="screen emulator (not used when the repo has an adapter)")
    parser.add_argument("--model", required=True, help="the parser's Ollama model (NLU_MODEL)")
    parser.add_argument("--out", required=True, help="predictions JSON Lines")
    parser.add_argument("--ids", action="append", default=[], help="only these case ids (comma-separated)")
    parser.add_argument("--limit", type=int, help="only the first N cases (after --ids)")
    parser.add_argument("--resume", action="store_true", help="keep the cases already in --out that had no error")
    parser.add_argument("--no-warmup", action="store_true", help="no warm-up turn before the cases")
    parser.add_argument("--log-root", help=f"the engine's log folder (default {LOG_BASE}/<out name>)")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE", help="more environment")
    parser.add_argument("--node", default=shutil.which("node"), help="node for the screen emulator")
    parser.add_argument("--python", default=sys.executable, help="python for the engine (default: this one)")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{number}: not JSON ({error})")
    return rows


def load_cases(path: Path) -> list[dict]:
    cases = read_jsonl(path)
    seen: set[str] = set()
    for number, case in enumerate(cases, 1):
        missing = [field for field in ("id", "lang", "message") if not case.get(field)]
        if missing:
            raise SystemExit(f"{path}: case {number} has no {', '.join(missing)}")
        if case["id"] in seen:
            raise SystemExit(f"{path}: id {case['id']} is used twice")
        seen.add(case["id"])
    return cases


def inside(path: Path, folder: Path) -> bool:
    path, folder = path.resolve(), folder.resolve()
    return path == folder or folder in path.parents


def git(repo: Path, *args: str) -> str | None:
    """A read-only git command (GIT_OPTIONAL_LOCKS=0: status does not refresh the index either)."""
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30,
                              env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def parent(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    if not (repo / "app" / "api" / "main.py").exists():
        raise SystemExit(f"{repo} has no app/api/main.py")
    adapter = repo / ADAPTER
    screen = None
    if adapter.exists():
        print(f"adapter: {adapter} builds the requests" + (f" (--screen {args.screen} not used)" if args.screen else ""),
              flush=True)
    elif not args.screen:
        raise SystemExit(f"--screen is required: {repo} has no {ADAPTER}")
    else:
        screen = SCREENS / f"{args.screen}.mjs"
        if not args.node:
            raise SystemExit("node not found: pass --node")

    cases_path = Path(args.cases).resolve()
    cases = load_cases(cases_path)
    if args.ids:
        wanted = [one.strip() for item in args.ids for one in item.split(",") if one.strip()]
        unknown = [one for one in wanted if one not in {case["id"] for case in cases}]
        if unknown:
            raise SystemExit(f"unknown ids: {', '.join(unknown)}")
        cases = [case for case in cases if case["id"] in set(wanted)]
    if args.limit is not None:
        cases = cases[:args.limit]

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    kept: dict[str, dict] = {}
    if args.resume and out.exists():
        for record in read_jsonl(out):
            kept[record.get("id")] = record  # the last line of an id counts
        todo = [case for case in cases if case["id"] not in kept or kept[case["id"]].get("error")]
        print(f"resume: {len(cases) - len(todo)} of {len(cases)} cases already in {out}", flush=True)
    else:
        todo = cases
        out.write_text("", "utf-8")

    log_root = Path(args.log_root).resolve() if args.log_root else LOG_BASE / out.stem
    if inside(log_root, repo / "data"):
        raise SystemExit(f"the log folder {log_root} is under {repo / 'data'}")
    log_root.mkdir(parents=True, exist_ok=True)
    extra_env = {}
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--env wants KEY=VALUE, got {item!r}")
        extra_env[key] = value

    commit = git(repo, "rev-parse", "HEAD")
    changed = git(repo, "status", "--porcelain", "--untracked-files=no")
    job = {"repo": str(repo), "cases": todo, "out": str(out), "screen": str(screen) if screen else None,
           "node": args.node, "adapter": str(adapter) if adapter.exists() else None, "log_root": str(log_root),
           "warmup": not args.no_warmup}
    job_path = log_root / "job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=1), "utf-8")
    env = {**os.environ, **extra_env, "NLU_MODEL": args.model, "DIALOGUE_EXPLAIN": "0",
           "DIALOGUE_LOG_ROOT": str(log_root), "PYTHONUNBUFFERED": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}  # no __pycache__ written into the repo under test
    # flushed: the worker writes to the same stdout, and these lines must come before its lines
    print(f"repo {repo} @ {(commit or '?')[:7]}" + (f" ({len(changed.splitlines())} tracked files changed)"
                                                    if changed else ""), flush=True)
    print(f"screen {args.screen if screen else '-'} | model {args.model} | {len(todo)} cases | log {log_root}",
          flush=True)

    started = datetime.now(timezone.utc)
    code = subprocess.run([args.python, str(Path(__file__).resolve()), "--worker", str(job_path)],
                          cwd=repo, env=env).returncode

    records = {record.get("id"): record for record in read_jsonl(out)} if out.exists() else {}
    finished = [records[case["id"]] for case in cases if case["id"] in records]
    errors = sum(1 for record in finished if record.get("error"))
    meta = {
        "repo": str(repo), "commit": commit, "tracked_files_changed": len(changed.splitlines()) if changed else 0,
        "screen": args.screen if screen else None, "adapter": job["adapter"], "model": args.model,
        "cases": str(cases_path), "cases_sha256": hashlib.sha256(cases_path.read_bytes()).hexdigest(),
        "selected": len(cases), "predicted": len(finished), "errors": errors, "resumed": len(cases) - len(todo),
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "log_root": str(log_root), "env": extra_env, "worker_exit_code": code,
    }
    meta_path = out.with_name(out.name + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"done: {len(finished)} of {len(cases)} cases predicted, {errors} with an error -> {out}")
    return code or (1 if len(finished) < len(cases) else 0)


# ---- the worker: runs inside the repo ----

def plain(value):
    """JSON-ready copy (pydantic models from an adapter become dicts)."""
    return json.loads(json.dumps(value, ensure_ascii=False,
                                 default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o)))


def case_state(case: dict, known: set[str]) -> tuple[dict, list[str]]:
    """The ChatState fields for the case (see the module's docstring), and the ones this version does not have."""
    state = dict(case.get("state") or {})
    if state.get("anchors") and "tentative_relation" not in state:
        state["tentative_relation"] = True
    typed = [turn for turn in case.get("history") or [] if turn.get("user")]
    if typed:
        last = typed[-1]
        read = last.get("read") or {}
        answered = (last.get("button") or {}).get("key")
        state["last_text"] = last["user"]
        state["last_read"] = [key for key in (read.get("include") or []) + (read.get("exclude") or [])
                              if key != answered]
        state["last_read_anchors"] = [str(appid) for appid in read.get("anchors") or []]
    ignored = sorted(key for key in state if key not in known)
    return {key: value for key, value in state.items() if key in known}, ignored


def screen_fields(case: dict, names, job: dict, warnings: set[str]) -> tuple[dict, dict | None]:
    """What the version's screen sends for the case's message, and what the emulator was given."""
    key = case.get("pending_question")
    if not key:
        return {"text": case["message"]}, None
    attribute = names.attribute(key, case["lang"])
    given = {"message": case["message"], "key": attribute["key"], "label": attribute["label"],
             "kind": attribute["kind"]}
    done = subprocess.run([job["node"], "--no-warnings", job["screen"], "--stdin", "--repo", job["repo"]],
                          input=json.dumps(given, ensure_ascii=False), capture_output=True, text=True,
                          timeout=SCREEN_TIMEOUT)
    if done.returncode != 0:
        raise RuntimeError(f"screen emulator failed: {done.stderr.strip()[-800:]}")
    for line in done.stderr.splitlines():
        if line.strip() and line not in warnings:
            warnings.add(line)
            print(f"  screen: {line}", flush=True)
    return json.loads(done.stdout), given


def reading(response: dict) -> dict:
    """What the turn read from the text, the next question and the tentative keys (for the failure diffs)."""
    turn = response.get("turn") or {}
    user = turn.get("user") or {}

    def keys(items) -> list:
        return [item.get("key") if isinstance(item, dict) else item for item in items or []]

    def appids(items) -> list:
        return [item.get("appid") if isinstance(item, dict) else item for item in items or []]

    read = None
    if user.get("text"):
        read = {"include": keys(user.get("include")), "exclude": keys(user.get("exclude")),
                "anchors": appids(user.get("anchors")), "relation": user.get("relation"),
                "max_price": user.get("max_price"), "unmatched": list(user.get("unmatched") or [])}
        if user.get("retracted"):
            read["retracted"] = keys(user["retracted"])
        if user.get("retracted_anchors"):
            read["retracted_anchors"] = appids(user["retracted_anchors"])
    question = turn.get("question")
    return {"read": read, "question": question.get("key") if isinstance(question, dict) else question,
            "tentative": (response.get("state") or {}).get("tentative"),
            "shown": len(turn.get("candidates") or [])}


def run_case(case: dict, engine, request_type, known: set[str], adapter, job: dict, warnings: set[str],
             ignored_fields: set[str]) -> dict:
    record: dict = {"id": case["id"], "state_after": None, "sent": None, "seconds": 0.0, "error": None}
    extra: dict = {}
    try:
        if adapter is not None:
            fields = dict(adapter.build_request(case, engine.names))
            fields.setdefault("lang", case["lang"])
            extra["via"] = "adapter"
        else:
            state, ignored = case_state(case, known)
            ignored_fields.update(ignored)
            sent, given = screen_fields(case, engine.names, job, warnings)
            fields = {"state": state, "lang": case["lang"], **sent}
            extra["via"] = f"screen:{Path(job['screen']).stem}" if given else "text"
            if given:
                extra["question"] = {key: given[key] for key in ("key", "label", "kind")}
        record["sent"] = plain({key: value for key, value in fields.items() if key not in ("state", "lang")})
        request = request_type(**fields)
        start = time.perf_counter()
        try:
            response = engine.turn(request)
        finally:
            record["seconds"] = round(time.perf_counter() - start, 3)
        state_after = response["state"]
        record["state_after"] = plain({key: state_after.get(key) for key in RECORDED})
        extra["after"] = reading(response)
    except Exception as error:  # noqa: BLE001 - one case must not stop the run
        record["error"] = f"{type(error).__name__}: {error}"[:2000]
        extra["traceback"] = traceback.format_exc()[-4000:]
    record["extra"] = extra
    return record


def short(record: dict) -> str:
    sent = record.get("sent") or {}
    parts = []
    if sent.get("answer"):
        parts.append(f"answer {sent['answer'].get('key')}={sent['answer'].get('answer')}")
    if sent.get("text") is not None:
        parts.append(f"text「{sent['text']}」")
    parts += [key for key in sent if key not in ("answer", "text")]
    if record.get("error"):
        return f"{' + '.join(parts) or '-'} | ERROR {record['error'][:200]}"
    state = record.get("state_after") or {}
    shown = [f"{key} {state[key]}" for key in ("include", "exclude", "anchors") if state.get(key)]
    shown += [f"{key} {state[key]:g}" for key in ("max_price", "min_price") if state.get(key) is not None]
    return f"{' + '.join(parts) or '-'} | {record['seconds']:.1f}s | {', '.join(shown) or '(no conditions)'}"


def guard_writes(engine, nlu, job: dict) -> None:
    """The engine's log goes to the log folder, and chat_nlu.py's embedding cache (data/nlu) is read through links
    in it: a cache it lacks is written there, never under data/."""
    log_root = Path(job["log_root"])
    if hasattr(engine, "log_root"):
        engine.log_root = log_root
    cache = getattr(nlu, "CACHE_ROOT", None)
    if nlu is None or cache is None:
        return
    source = Path(cache) if Path(cache).is_absolute() else Path(job["repo"]) / cache
    overlay = log_root / "nlu_cache"
    overlay.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*")) if source.is_dir() else []:
        link = overlay / path.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(path.resolve())
    nlu.CACHE_ROOT = overlay


def load_adapter(path: str | None):
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("dialogue_context_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(job_path: Path) -> int:
    job = json.loads(job_path.read_text("utf-8"))
    repo = job["repo"]
    sys.path[:] = [repo] + [entry for entry in sys.path if entry and Path(entry).resolve() != HERE]
    import logging

    logging.getLogger("neo4j").setLevel(logging.ERROR)
    from app.api import main as api  # noqa: E402  (loads the repo's .env through utils.settings)

    engine = api.get_dialogue_engine()
    try:
        nlu = importlib.import_module("app.api.chat_nlu")
    except Exception:  # noqa: BLE001 - a version without chat_nlu.py has no cache to guard
        nlu = None
    guard_writes(engine, nlu, job)
    request_type = getattr(api, "DialogueRequest", None) or importlib.import_module("app.api.dialogue").DialogueRequest
    from app.api.chat_state import ChatState  # noqa: E402

    known = set(ChatState.model_fields)
    adapter = load_adapter(job["adapter"])
    if job["warmup"]:
        start = time.perf_counter()
        try:
            engine.turn(request_type(text=WARMUP, lang="ja"))
            print(f"warm-up turn {time.perf_counter() - start:.1f}s", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"warm-up turn failed after {time.perf_counter() - start:.1f}s: {error!r}", flush=True)

    warnings: set[str] = set()
    ignored_fields: set[str] = set()
    total = len(job["cases"])
    width = max([len(case["id"]) for case in job["cases"]] + [4])
    with open(job["out"], "a", encoding="utf-8") as out:
        for number, case in enumerate(job["cases"], 1):
            record = run_case(case, engine, request_type, known, adapter, job, warnings, ignored_fields)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{number:>{len(str(total))}}/{total}] {case['id']:<{width}} {short(record)}", flush=True)
    if ignored_fields:
        print(f"state fields this version does not have (left out): {', '.join(sorted(ignored_fields))}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sys.exit(worker(Path(sys.argv[2])))
    sys.exit(parent(parse_args()))

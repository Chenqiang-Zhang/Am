"""How run_cases.py sends a context case to this version of the dialogue system (loaded in its worker process).

The browser keeps the question on screen (`pending`) and the last turns (`recent`) in the state it sends back
(app/api/chat_state.py), so a case is one request: the case's state with its pending question and history, and the
whole message as text. The new screen sends a message that is only an answer word ("はい", "どちらでも") as that
answer's button; no dev case is one, so every case goes as text. tentative_relation, which the case format lacks, is
true when the state has anchors: in a case they can only come from typed text, which the system reads as tentative.

CONTEXT_FLAGS_OFF, comma-separated names of app/api/chat_context.py's switches (e.g.
"ANSWER_NEEDS_QUOTE,GROUNDED_MENTIONS"), turns those switches off in the worker, for an ablation on the dev
set; nothing in app/ reads that variable. Pass it with run_cases.py --env, so that the run's meta records it.
"""

import os

from app.api import chat_context
from app.api.chat_state import MAX_RECENT

SWITCHES = sorted(name for name, value in vars(chat_context).items() if name.isupper() and isinstance(value, bool))


def _turn_off(names: str) -> list[str]:
    off = [name.strip() for name in names.split(",") if name.strip()]
    unknown = [name for name in off if name not in SWITCHES]
    if unknown:
        raise SystemExit(f"CONTEXT_FLAGS_OFF: {', '.join(unknown)} not among chat_context's switches "
                         f"({', '.join(SWITCHES)})")
    for name in off:
        setattr(chat_context, name, False)
    return off


FLAGS_OFF = _turn_off(os.environ.get("CONTEXT_FLAGS_OFF", ""))
print("chat_context switches: " + ", ".join(f"{name}={getattr(chat_context, name)}" for name in SWITCHES),
      flush=True)


def build_request(case: dict, names) -> dict:
    """The DialogueRequest fields for the case (lang is the case's: run_cases.py adds it)."""
    recent = [{"user": turn["user"], "button": turn["button"], "read": turn["read"], "asked": turn["asked"]}
              for turn in case["history"]][-MAX_RECENT:]
    state = {**case["state"], "pending": case["pending_question"], "recent": recent,
             "tentative_relation": bool(case["state"].get("anchors"))}
    return {"state": state, "text": case["message"]}

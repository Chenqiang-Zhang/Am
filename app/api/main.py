import json
import os
from collections.abc import Generator, Iterator
from contextlib import asynccontextmanager
from functools import cache
from itertools import chain

import threading

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse

from utils.graph_reader import GraphReader
from utils.llm_client import LlmClient

from .chat import chat
from .chat_evidence import Explainer
from .chat_queries import GraphRetriever
from .chat_questioner import load_catalog
from .dialogue import TIER_WEIGHT, DialogueEngine, DialogueRequest, ParserUnavailable, RETRIEVER_MODE
from .dialogue_view import Names, game_info
from .models import (
    ChatRequest,
    ChatResponse,
    RecommendRequest,
    RecommendResponse,
    ReviewItem,
    ReviewsResponse,
    SamplePlayer,
    SamplePlayersResponse,
)
from .static_recommend import recommend_games


@cache
def get_graph_reader() -> GraphReader:
    return GraphReader()


@cache
def get_llm_client() -> LlmClient:
    return LlmClient("chat")


# A first message is read by the parser alone. On 240 simulated first messages (eval/dialogue_context) qwen3.5:9b read
# 173 right against 144 for qwen2.5:7b (near-duplicate tags count as the same); the targets were found as often. It is
# set here and not in chat_nlu.py, whose default the frozen E2 baselines use.
FIRST_MODEL = os.environ.get("NLU_MODEL", "qwen3.5:9b")
FIRST_MAX_TOKENS = 1024  # an output takes up to about 150 tokens; the model now and then never ends one

_parser_lock = threading.Lock()
_parser_box: dict = {}


def _first_complete(messages: list[dict], schema: dict) -> dict:
    """The parser's LLM calls for a first message."""
    from .chat_nlu import ollama_complete

    return ollama_complete(messages, schema, model=FIRST_MODEL, max_tokens=FIRST_MAX_TOKENS)


def _load_parser():
    """The Japanese parser (chat_nlu.py), loaded on the first free text: it embeds the graph's names via Ollama."""
    from .chat_nlu import load_parser

    with _parser_lock:
        if "parser" not in _parser_box:
            try:
                _parser_box["parser"] = load_parser(get_graph_reader(), _first_complete)
            except (OSError, RuntimeError) as error:  # Ollama is not reachable, or lacks the model
                raise ParserUnavailable() from error
        return _parser_box["parser"]


def _parse(text: str):
    """A first message, read by the parser alone. The parser gives any amount as the most to pay; whether "10ドル以上" means
    the least is asked apart (chat_context.with_limit)."""
    from .chat_context import with_limit

    parser = _load_parser()
    try:
        return with_limit(text, parser.parse(text), _context_complete)
    except OSError as error:
        raise ParserUnavailable() from error


# A later message is read in the context of the conversation (chat_context.py) by qwen3.5:9b: on the dev set of
# eval/dialogue_context it did far better than qwen2.5:7b. Past the timeout the message is not read (nothing changes).
CONTEXT_MODEL = os.environ.get("DIALOGUE_CONTEXT_MODEL", "qwen3.5:9b")
CONTEXT_TIMEOUT = float(os.environ.get("DIALOGUE_CONTEXT_TIMEOUT", "60"))
CONTEXT_MAX_TOKENS = 512  # a review takes 60-180 tokens; one in 200 never ended before the timeout


def _context_complete(messages: list[dict], schema: dict) -> dict:
    """The review's and its link's LLM call, with each call's timings kept for the turn's log."""
    from .chat_context import TIMINGS
    from .chat_nlu import ollama_complete

    return ollama_complete(messages, schema, model=CONTEXT_MODEL, timeout=CONTEXT_TIMEOUT, timings=TIMINGS.get(),
                           max_tokens=CONTEXT_MAX_TOKENS)


def _read_in_context(state, pending, text, lang):
    """A later message, read with the conversation in view; the reader shares the parser's name indexes (nothing is
    embedded again) and the engine's names."""
    from .chat_context import ContextReader
    from .chat_nlu import Parser, ollama_embed

    parser = _load_parser()
    with _parser_lock:
        if "context" not in _parser_box:
            _parser_box["context"] = ContextReader(Parser(parser.indexes, _context_complete, ollama_embed),
                                                   get_dialogue_engine().names, _context_complete)
    return _parser_box["context"].read(state, pending, text, lang)


def _suggest(state, user, unread, lang):
    """What to offer for the words of a message that no tag was found for (chat_offer.py), on the context's model."""
    from .chat_nlu import ollama_embed
    from .chat_offer import Suggester, Suggestion, japanese_index

    parser, names = _load_parser(), get_dialogue_engine().names
    with _parser_lock:
        if "suggester" not in _parser_box:
            try:
                japanese = japanese_index(names, ollama_embed)
            except (OSError, RuntimeError) as error:
                return Suggestion(info={"failed": repr(error)})
            _parser_box["suggester"] = Suggester(parser, names, _context_complete, japanese)
    return _parser_box["suggester"](state, user, unread, lang)


# qwen3.5:9b wrote faithful reasons far more often than qwen2.5:7b in E4 (0.97 against 0.59)
EXPLAIN_MODEL = os.environ.get("DIALOGUE_EXPLAIN_MODEL", "qwen3.5:9b")
# The games wait for the reply, which takes 1-2 s: past the timeout the screen shows its own sentences.
EXPLAIN_TIMEOUT = float(os.environ.get("DIALOGUE_EXPLAIN_TIMEOUT", "20"))
EXPLAIN_MAX_TOKENS = 1024  # three reasons take about 250
EXPLAIN_CALL = {"model": EXPLAIN_MODEL, "timeout": EXPLAIN_TIMEOUT, "max_tokens": EXPLAIN_MAX_TOKENS}


def _explain_complete(messages: list[dict], schema: dict) -> dict:
    """The reply's and reasons' LLM call on Ollama (chat_nlu.py's client, imported on first use)."""
    from .chat_nlu import ollama_complete

    return ollama_complete(messages, schema, **EXPLAIN_CALL)


def _explain_stream(messages: list[dict], schema: dict) -> Iterator[str]:
    """The same call, its output in pieces."""
    from .chat_nlu import ollama_stream

    return ollama_stream(messages, schema, **EXPLAIN_CALL)


@cache
def get_dialogue_engine() -> DialogueEngine:
    reader = get_graph_reader()
    tier = RETRIEVER_MODE == "tier"
    retriever = GraphRetriever(reader, soft_weight=TIER_WEIGHT if tier else None, soft_tier=tier)
    return DialogueEngine(retriever, load_catalog(reader), Names(reader), lambda appids: game_info(reader, appids),
                          _parse, mode="tier" if tier else "hard",
                          explainer=Explainer(_explain_complete, stream=_explain_stream)
                          if os.environ.get("DIALOGUE_EXPLAIN", "1") != "0" else None, context=_read_in_context, suggest=_suggest)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    get_graph_reader().close()


app = FastAPI(title="Steam KG API", lifespan=lifespan)


@app.get("/health")
def get_health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def post_chat(
    request: ChatRequest,
    reader: GraphReader = Depends(get_graph_reader),
    llm_client: LlmClient = Depends(get_llm_client),
) -> ChatResponse:
    return chat(reader, llm_client, request.messages, request.player_id, request.limit, request.lang)


@app.post("/dialogue/turn")
def post_dialogue_turn(request: DialogueRequest, engine: DialogueEngine = Depends(get_dialogue_engine)) -> dict:
    try:
        return engine.turn(request)
    except ParserUnavailable as error:
        raise HTTPException(status_code=503, detail="parser unavailable") from error


class EventStream(StreamingResponse):
    """The parts of a turn, one JSON object per line. The turn is closed with the response, also when the browser stops
    listening because the user went on: the model then stops writing, so that the next message need not wait for it,
    and the turn is logged. (Starlette itself only stops asking for more.)"""

    def __init__(self, first: dict, events: Generator[dict, None, None]) -> None:
        self.events = events
        lines = (json.dumps(jsonable_encoder(event), ensure_ascii=False) + "\n" for event in chain([first], events))
        super().__init__(lines, media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.events.close()


@app.post("/dialogue/stream")
def post_dialogue_stream(request: DialogueRequest,
                         engine: DialogueEngine = Depends(get_dialogue_engine)) -> EventStream:
    """The turn in parts (DialogueEngine.stream), each sent as soon as it is there."""
    events = engine.stream(request)
    try:
        first = next(events)  # the message is read here, so that its errors still get a status of their own
    except ParserUnavailable as error:
        raise HTTPException(status_code=503, detail="parser unavailable") from error
    return EventStream(first, events)


@app.post("/recommend", response_model=RecommendResponse)
def post_recommend(request: RecommendRequest, reader: GraphReader = Depends(get_graph_reader)) -> RecommendResponse:
    return RecommendResponse(
        recommendations=recommend_games(reader, request.player_id, request.limit, request.lang)
    )


@app.get("/players/sample", response_model=SamplePlayersResponse)
def get_sample_players(
    limit: int = Query(default=10, ge=1, le=50), reader: GraphReader = Depends(get_graph_reader)
) -> SamplePlayersResponse:
    return SamplePlayersResponse(players=[SamplePlayer(**row) for row in reader.sample_players(limit)])


@app.get("/games/{appid}/reviews", response_model=ReviewsResponse)
def get_game_reviews(
    appid: str, limit: int = Query(default=100, ge=1, le=5000), reader: GraphReader = Depends(get_graph_reader)
) -> ReviewsResponse:
    return ReviewsResponse(appid=appid, reviews=[ReviewItem(**row) for row in reader.top_reviews(appid, limit)])

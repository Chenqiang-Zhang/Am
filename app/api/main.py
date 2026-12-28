import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from functools import cache

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse

from utils.graph_reader import GraphReader
from utils.llm_client import LlmClient

from .chat import chat
from .chat_queries import GraphRetriever
from .chat_questioner import POOL_SIZE, load_catalog
from .chat_state import ChatState, tag_key
from .dialogue import TIER_WEIGHT, DialogueEngine, DialogueRequest, ParserUnavailable, RETRIEVER_MODE
from .dialogue_cover import Coverer
from .dialogue_reading import CheckedParser, ReplyReader
from .dialogue_select import Selector
from .dialogue_view import Names, game_info
from .dialogue_words import DialogueWriter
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


# "checked" reads with qwen3.5:9b, a check of each linked tag and typed replies in context (dialogue_reading.py);
# "frozen" is the parser as evaluated (chat_nlu.py, NLU_MODEL)
READER_MODE = os.environ.get("DIALOGUE_READER", "checked")
# "llm": the LLM picks the first three games among the retriever's 20 (dialogue_select.py); "formula": its order
SELECT_MODE = os.environ.get("DIALOGUE_SELECT", "llm")
READER_MODEL = os.environ.get("DIALOGUE_READER_MODEL", "qwen3.5:9b")


def _read_complete(messages: list[dict], schema: dict) -> dict:
    from .chat_nlu import ollama_complete

    return ollama_complete(messages, schema, model=READER_MODEL)


_parser_lock = threading.Lock()
_parser_box: dict = {}


def _parse(text: str):
    """The Japanese parser (chat_nlu.py), loaded on the first free text: it embeds the graph's names via Ollama."""
    from .chat_nlu import load_parser

    with _parser_lock:
        if "parser" not in _parser_box:
            try:
                parser = load_parser(get_graph_reader())
                _parser_box["parser"] = CheckedParser(parser, _read_complete) if READER_MODE != "frozen" else parser
            except (OSError, RuntimeError) as error:  # Ollama is not reachable, or lacks the model
                raise ParserUnavailable() from error
    try:
        return _parser_box["parser"].parse(text)
    except OSError as error:
        raise ParserUnavailable() from error


# qwen3.5:9b wrote faithful reasons far more often than qwen2.5:7b in E4 (0.97 against 0.59)
EXPLAIN_MODEL = os.environ.get("DIALOGUE_EXPLAIN_MODEL", "qwen3.5:9b")


def _explain_complete(messages: list[dict], schema: dict) -> dict:
    """The reply's and reasons' LLM call on Ollama (chat_nlu.py's client, imported on first use)."""
    from .chat_nlu import ollama_complete

    return ollama_complete(messages, schema, model=EXPLAIN_MODEL)


_engine_lock = threading.Lock()


def get_dialogue_engine() -> DialogueEngine:
    with _engine_lock:  # a request during the warm-up waits for it instead of loading everything again
        return _load_engine()


@cache
def _load_engine() -> DialogueEngine:
    reader = get_graph_reader()
    tier = RETRIEVER_MODE == "tier"
    retriever = GraphRetriever(reader, soft_weight=TIER_WEIGHT if tier else None, soft_tier=tier)
    catalog, names = load_catalog(reader), Names(reader)
    kinds: dict[str, set[str]] = {}
    for tag_id in names.tag_by_id:
        kinds.setdefault(tag_key(tag_id), set()).add(tag_id.split(":", 1)[0])
    features = frozenset(key for key, kind in kinds.items() if kind == {"feature"})
    checked = READER_MODE != "frozen"
    return DialogueEngine(retriever, catalog, names, lambda appids: game_info(reader, appids),
                          _parse, mode="tier" if tier else "hard",
                          explainer=DialogueWriter(_explain_complete)
                          if os.environ.get("DIALOGUE_EXPLAIN", "1") != "0" else None,
                          reader=ReplyReader(_read_complete) if checked else None,
                          coverer=Coverer(catalog, names.tag, _read_complete, features) if checked else None,
                          selector=Selector(reader, _read_complete) if SELECT_MODE == "llm" else None)


WARM_TRIES = 12
WARM_WAIT = 5.0  # seconds; Neo4j may still be starting


def warm_up() -> None:
    """Load what the first dialogue turn needs (graph names, indexes, the Ollama models), so that it need not wait.
    DIALOGUE_WARM=0 turns it off; when it fails, the first turn loads them as before."""
    for attempt in range(WARM_TRIES):
        try:
            get_dialogue_engine().retriever.retrieve(ChatState(), POOL_SIZE)
            _parse("ホラーゲームがやりたい")
            return
        except Exception as error:  # the graph or Ollama is not up (yet)
            logging.getLogger("uvicorn.error").info("dialogue warm-up %d: %s", attempt + 1, type(error).__name__)
            time.sleep(WARM_WAIT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("DIALOGUE_WARM", "1") != "0":
        threading.Thread(target=warm_up, daemon=True).start()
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


@app.post("/dialogue/turn/stream")
def post_dialogue_turn_stream(
    request: DialogueRequest, engine: DialogueEngine = Depends(get_dialogue_engine)
) -> StreamingResponse:
    """The same turn as JSON lines: the turn as soon as it can be shown, then the reasons (DialogueEngine.stream)."""
    events = engine.stream(request)
    try:
        first = next(events)
    except ParserUnavailable as error:
        raise HTTPException(status_code=503, detail="parser unavailable") from error

    def lines() -> Iterator[str]:
        try:
            yield json.dumps(first, ensure_ascii=False) + "\n"
            for event in events:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        finally:
            events.close()

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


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

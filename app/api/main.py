import os
from contextlib import asynccontextmanager
from functools import cache

from fastapi import Depends, FastAPI, Query

from utils.graph_reader import GraphReader
from utils.llm_client import LlmClient
from utils.ollama import complete_json

from .chat import chat
from .home_paths import PathChooser, recommend_home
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


# The LLM that picks the path of a player's home recommendations. Past the timeout the path is co-play.
HOME_BASE_URL = os.environ.get("HOME_PATH_BASE_URL", "http://ollama:11434")
HOME_MODEL = os.environ.get("HOME_PATH_MODEL", "qwen3.5:9b")
HOME_TIMEOUT = float(os.environ.get("HOME_PATH_TIMEOUT", "45"))
HOME_MAX_TOKENS = 512  # an answer takes about 200


def _home_complete(messages: list[dict], schema: dict) -> dict:
    return complete_json(HOME_BASE_URL, HOME_MODEL, messages, schema, HOME_TIMEOUT, HOME_MAX_TOKENS)


@cache
def get_path_chooser() -> PathChooser:
    return PathChooser(_home_complete)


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


@app.post("/recommend", response_model=RecommendResponse)
def post_recommend(
    request: RecommendRequest,
    reader: GraphReader = Depends(get_graph_reader),
    choose_path: PathChooser = Depends(get_path_chooser),
) -> RecommendResponse:
    if request.player_id and request.method == "path":
        recommendations, path = recommend_home(reader, choose_path, request.player_id, request.limit, request.lang)
        return RecommendResponse(recommendations=recommendations, path=path)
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

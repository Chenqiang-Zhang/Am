import json
import os
import threading
from collections.abc import Generator
from contextlib import asynccontextmanager
from itertools import chain

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse

from app.api.dialogue_recommend.engine import DialogueEngine, ParserUnavailable, get_dialogue_engine, warm_up
from app.api.graph_queries import RecommendGraphReader, get_recommend_graph
from app.api.schemas import (
    DialogueRequest,
    RecommendRequest,
    RecommendResponse,
    ReviewItem,
    ReviewsResponse,
    SamplePlayer,
    SamplePlayersResponse,
)
from app.api.static_recommend.choose_path import PathChooser
from app.api.static_recommend.engine import get_path_chooser, popular_recommendations, recommend_static
from utils.graph_reader import get_graph_reader


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("DIALOGUE_WARM", "1") != "0":
        threading.Thread(target=warm_up, daemon=True).start()
    yield
    get_graph_reader().close()
    get_recommend_graph().close()


app = FastAPI(title="Steam KG API", lifespan=lifespan)


@app.get("/health")
def get_health() -> dict[str, str]:
    return {"status": "ok"}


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
def post_recommend(
    request: RecommendRequest,
    reader: RecommendGraphReader = Depends(get_recommend_graph),
    choose_path: PathChooser = Depends(get_path_chooser),
) -> RecommendResponse:
    if request.player_id:
        recommendations, path = recommend_static(reader, choose_path, request.player_id, request.limit, request.lang)
        return RecommendResponse(recommendations=recommendations, path=path)
    return RecommendResponse(
        recommendations=popular_recommendations(reader, request.limit, request.lang)
    )


@app.get("/players/sample", response_model=SamplePlayersResponse)
def get_sample_players(
    limit: int = Query(default=10, ge=1, le=50), reader: RecommendGraphReader = Depends(get_recommend_graph)
) -> SamplePlayersResponse:
    return SamplePlayersResponse(players=[SamplePlayer(**row) for row in reader.sample_players(limit)])


@app.get("/games/{appid}/reviews", response_model=ReviewsResponse)
def get_game_reviews(
    appid: str, limit: int = Query(default=100, ge=1, le=5000), reader: RecommendGraphReader = Depends(get_recommend_graph)
) -> ReviewsResponse:
    return ReviewsResponse(appid=appid, reviews=[ReviewItem(**row) for row in reader.top_reviews(appid, limit)])

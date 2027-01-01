from typing import Literal

from pydantic import BaseModel, Field

from app.api.dialogue_recommend.conversation_state import Answer, ChatState

LIMIT_DEFAULT = 10
LIMIT_MAX = 50
MAX_TEXT = 300

Lang = Literal["ja", "en"]


class Reason(BaseModel):
    kind: Literal["tag", "aspect", "game", "studio"]
    label: str


EvidencePath = Literal["peer", "tag", "studio", "review", "popular"]
StudioRole = Literal["developer", "publisher"]


class Evidence(BaseModel):
    """One graph path instance behind a static recommendation. "This game" is the recommended game,
    the seed is a game the player has played, and every count leaves the player out.

    - peer: seed <-PLAYED- `count` other players -PLAYED-> this game
    - tag: seed -HAS_TAG-> tag `bridge_id` <-HAS_TAG- this game
    - studio: seed -[`seed_role`]-> studio `bridge_id` <-[`candidate_role`]- this game;
      `count` is the number of games of the studio
    - review: `count` recommending reviews of this game mention aspect `bridge_id`, as those of the seed do
      (only on a path the LLM chose, static_recommend/choose_path.py)
    - popular: `count` other players -PLAYED-> this game

    `share` is this instance's part of the recommendation's score (0 when the score is 0). For a tag instance
    it is the tag's whole term, which every seed with the tag adds to (Σ of w_s · ln(N / df) / √n(g) over those
    seeds), not only the named seed's part.
    """

    path: EvidencePath
    seed_appid: str | None = None
    seed_name: str | None = None
    bridge_id: str | None = None
    bridge_name: str | None = None
    count: int | None = None
    seed_role: StudioRole | None = None
    candidate_role: StudioRole | None = None
    share: float = 0.0


class Recommendation(BaseModel):
    appid: str
    name: str
    image_url: str
    store_url: str
    price: float | None
    tags: list[str]
    review_count: int
    recommend_rate: float | None
    score: float
    reasons: list[Reason]
    explanation: str
    # Static recommendations only: the path instances behind the score, headline first, and the
    # score split by path (the values add up to `score`).
    evidence: list[Evidence] | None = None
    contributions: dict[EvidencePath, float] | None = None


class RecommendRequest(BaseModel):
    player_id: str | None = None
    limit: int = Field(default=LIMIT_DEFAULT, ge=1, le=LIMIT_MAX)
    lang: Lang = "ja"


GraphWalk = Literal["peer", "tag", "studio", "review"]


class GraphPath(BaseModel):
    """The path of the graph a player's static recommendations were searched along, in the request's language."""

    walk: GraphWalk
    # "candidate": one of the prepared paths as it is; "composed": the LLM added conditions to one;
    # "default": co-play, because the LLM could not be asked or gave no usable answer
    source: Literal["candidate", "composed", "default"]
    grounds: list[str]  # the played games the LLM read the taste from
    taste: str | None = None  # the LLM's words
    steps: list[str]  # from the player's games to the recommended ones
    conditions: list[str]  # what the LLM added; the recommendations that meet all of them come first
    explanation: str  # how the list was made, in the program's words
    pattern: str  # the path as a Cypher pattern
    on_path: int  # how many of the recommendations the path found, first in the list; the rest fill it


class RecommendResponse(BaseModel):
    recommendations: list[Recommendation]
    path: GraphPath | None = None


class ReviewItem(BaseModel):
    text: str
    text_ja: str | None = None  # a machine translation, where there is one (data/steps/translate_reviews.py)
    recommended: bool | None
    votes_up: int | None
    created_at: str | None
    hours: float | None


class ReviewsResponse(BaseModel):
    appid: str
    reviews: list[ReviewItem]


class SamplePlayer(BaseModel):
    player_id: str
    played_count: int


class SamplePlayersResponse(BaseModel):
    players: list[SamplePlayer]


class AnswerInput(BaseModel):
    key: str
    answer: Answer


class CardAction(BaseModel):
    appid: str
    action: Literal["similar", "same_developer", "reject"]


class DialogueRequest(BaseModel):
    dialogue_id: str | None = None  # the browser's id for the conversation; the server makes one if missing
    state: ChatState | None = None
    text: str | None = Field(default=None, max_length=MAX_TEXT)
    answer: AnswerInput | None = None
    confirm: list[str] = Field(default_factory=list)  # tentative keys the user confirmed
    confirm_relation: bool = False  # the user confirmed the anchors' relation read from free text
    remove: list[str] = Field(default_factory=list)  # keys the user took off (not avoided: just not wanted)
    card: CardAction | None = None
    clear_budget: bool = False  # drop max_price and min_price (a relaxation the screen offered)
    clear_anchor: bool = False  # drop the anchors and their relation
    lang: Lang = "ja"

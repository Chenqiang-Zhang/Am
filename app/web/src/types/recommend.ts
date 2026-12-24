export type Lang = "ja" | "en";

export interface Reason {
  kind: "tag" | "aspect" | "game" | "studio";
  label: string;
}

export type EvidencePath = "peer" | "tag" | "studio" | "review" | "popular";

export type StudioRole = "developer" | "publisher";

/**
 * One graph path behind a static recommendation. "This game" is the recommended
 * game, the seed is a game the player played, and counts leave the player out.
 * - peer: seed <-PLAYED- `count` other players -PLAYED-> this game
 * - tag: seed -HAS_TAG-> tag `bridge_id` <-HAS_TAG- this game
 * - studio: seed -[seed_role]-> studio `bridge_id` <-[candidate_role]- this game
 *   (`count` = number of games of the studio)
 * - review: `count` recommending reviews of this game mention aspect
 *   `bridge_id`, as those of the seed do
 * - popular: `count` other players -PLAYED-> this game
 * `share` is this instance's part of the recommendation's score (0 when the
 * score is 0). For a tag instance it is the tag's whole term, which every seed
 * with the tag adds to (Σ of w_s · ln(N / df) / √n(g) over those seeds), not
 * only the named seed's part.
 */
export interface Evidence {
  path: EvidencePath;
  seed_appid: string | null;
  seed_name: string | null;
  bridge_id: string | null;
  bridge_name: string | null;
  count: number | null;
  seed_role: StudioRole | null;
  candidate_role: StudioRole | null;
  share: number;
}

export interface Recommendation {
  appid: string;
  name: string;
  description: string | null;
  image_url: string;
  store_url: string;
  price: number | null;
  currency: "JPY" | "USD" | null;
  tags: string[];
  review_count: number;
  recommend_rate: number | null;
  score: number;
  reasons: Reason[];
  explanation: string;
  /**
   * Static recommendations for a player only (null from /chat and from /recommend
   * without a player): the path instances behind the score, headline first.
   */
  evidence?: Evidence[] | null;
  /**
   * Static recommendations for a player only, as `evidence`: the score split by
   * path; the values add up to `score`.
   */
  contributions?: Partial<Record<EvidencePath, number>> | null;
}

export interface RecommendRequest {
  player_id: string | null;
  limit: number;
  lang: Lang;
}

/** The path of the graph the LLM picked for a player (app/api/home_paths.py). */
export interface HomePath {
  walk: "peer" | "tag" | "studio" | "review";
  /** A prepared path, one with conditions the LLM added, or co-play without an answer of the LLM. */
  source: "candidate" | "composed" | "default";
  /** The played games the LLM read the taste from. */
  grounds: string[];
  taste: string | null;
  steps: string[];
  /** The recommendations that meet all of them come first. */
  conditions: string[];
  /** How the list was made, in the program's words. */
  explanation: string;
  pattern: string;
  /** How many of the recommendations the path found, first in the list; the rest fill it. */
  on_path: number;
}

export interface RecommendResponse {
  recommendations: Recommendation[];
  path: HomePath | null;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  messages: ChatMessage[];
  player_id: string | null;
  limit: number;
  lang: Lang;
}

export interface ChatResponse {
  reply: string;
  options: string[];
  recommendations: Recommendation[];
}

export interface ReviewItem {
  text: string;
  recommended: boolean | null;
  votes_up: number | null;
  created_at: string | null;
  hours: number | null;
}

export interface ReviewsResponse {
  appid: string;
  reviews: ReviewItem[];
}

export interface SamplePlayer {
  player_id: string;
  played_count: number;
}

export interface SamplePlayersResponse {
  players: SamplePlayer[];
}

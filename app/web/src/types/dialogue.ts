// The dialogue recommender's turn, as the screen expects it. POST /dialogue/turn returns it (app/api/dialogue.py),
// and the replay of recorded evaluation dialogues reads the same shape (src/mocks/dialogues.json, built by
// scripts/build_dialogue_mock.py). Both are built by app/api/dialogue_view.py. Field names follow
// app/api/chat_state.py (ChatState, ChatEvidence).

export type AttributeKind = "tag" | "studio" | "price";

export interface Attribute {
  key: string; // "tag:co_op", "studio:valve", "price:10"
  kind: AttributeKind;
  label: string; // display name: tag or studio name, or "$10"
}

export interface GameRef {
  appid: string;
  name: string;
}

export type Relation = "similar" | "same_developer" | "co_played";

export type Answer = "yes" | "no" | "no_preference";

export interface DialogueState {
  include: Attribute[];
  exclude: Attribute[];
  anchors: GameRef[];
  relation: Relation | null;
  max_price: number | null;
  min_price: number | null; // more than, from a "no" to a price band
  // keys of include read from free text, not confirmed with a button: G-tier ranks by them instead of filtering
  tentative?: string[];
  tentative_relation?: boolean; // the anchors' relation was read from free text
}

export type EvidencePath = "tag" | "anchor_tag" | "studio" | "co_play";

export interface Evidence {
  path: EvidencePath;
  label: string; // the tag or studio on the path; empty for co_play
  share: number; // tag: strength 0.1-1; anchor_tag/studio: IDF or studio strength; co_play: fans who played it
  anchor?: GameRef;
  count?: number; // co_play: how many of the anchor's fans played it
}

// One condition of the state and whether the game meets it.
export type ConditionCheck =
  | { kind: "include" | "exclude"; attribute: Attribute; ok: boolean; tentative?: boolean }
  | { kind: "budget"; min: number | null; max: number | null; ok: boolean };

// Facts about the game from the graph, besides the evidence for this recommendation.
export interface GameInfo {
  developers: string[];
  year: number | null;
  players: number; // UCSD players who played it
  median_hours: number | null;
  reviews: number; // reviews with a thumbs up or down
  positive: number | null; // share of thumbs up, 0-1
  readable_reviews: number; // reviews GET /games/{appid}/reviews can show (text over 10 characters)
  top_tags: string[]; // its user tags of rank 1-5
}

// A fact the reason's LLM was given (app/api/chat_evidence.py): one evidence path or a met or missed condition.
export interface ExplanationFact {
  id: string; // "f1"
  kind: EvidencePath | "exclude" | "unmet" | "budget";
  text: string;
  evidence: number | null; // index into the candidate's evidence, for a path
}

// The LLM's reason for a top game, written from its facts only. Live dialogues only, and only when the LLM answered.
export interface Explanation {
  text: string;
  facts: string[]; // ids of the facts the LLM says it used
  all_facts: ExplanationFact[];
}

export interface DialogueCandidate {
  appid: string;
  name: string;
  image_url: string;
  store_url: string;
  price: number | null;
  score: number;
  is_target: boolean; // recorded dialogues only: the hidden game the simulated user wants
  evidence: Evidence[];
  checks: ConditionCheck[];
  info: GameInfo | null;
  explanation?: Explanation | null;
}

// What the server read from the user's message, or did with it. From the second message on, the server reads the
// text with the question on screen and the last turns in view. include, exclude, anchors and the prices are then
// what the message added; an answer to the question is in `answer` (typed: true), and what the message took back
// in removed, reversed, dropped_anchors and cleared_budget.
export interface UserTurn {
  text?: string | null; // live dialogues: what the user typed (include etc. are what was read from it)
  max_price?: number | null;
  min_price?: number | null; // a lower bound the message named
  unmatched?: string[]; // words no tag was found for: not used as conditions, which the screen says
  include: Attribute[];
  exclude: Attribute[];
  anchors: GameRef[];
  relation: Relation | null;
  removed?: SidedAttribute[]; // conditions dropped as the message said
  kept?: SidedAttribute[]; // conditions the message spoke for that were there before: nothing changed
  reversed?: ReversedAttribute[]; // conditions the message turned from wanted to avoided, or back
  dropped_anchors?: GameRef[]; // reference games dropped as the message said
  cleared_budget?: boolean; // the message dropped the budget
  kept_budget?: boolean; // the message complained about the budget, which stays as it was
  // the reply to the previous turn's question: its button, or the message read as one (typed)
  answer?: { question: Attribute; answer: Answer | null; typed?: boolean } | null;
  unanswered?: Attribute | null; // a question was pending and the message did not answer it
  fallback?: boolean; // the server could not read the message; the conditions are unchanged
}

export interface SidedAttribute extends Attribute {
  side: "include" | "exclude"; // the side it was on before the turn
}

export interface ReversedAttribute extends Attribute {
  now: "include" | "exclude"; // the side it is on after the turn
}

// Why the questioner picked this attribute: it splits the candidate pool most evenly (highest entropy,
// weighted by the retrieval scores), so either answer removes about half of the pool.
export interface QuestionWhy {
  pool: number; // candidates the questioner looked at
  yes: number; // of them, games that have the attribute (a "yes" keeps these)
  no: number;
  share: number; // weighted share of "yes" games, 0-1
  entropy: number; // 0-1; 1 is an even split
  alternatives: { attribute: Attribute; entropy: number }[]; // the runner-ups
}

export interface DialogueTurn {
  turn: number;
  user: UserTurn;
  state: DialogueState; // the state the games were retrieved for
  candidates: DialogueCandidate[];
  question: Attribute | null; // asked after the list; null when the system stopped asking or it hit
  selected?: string[]; // appids of the games the LLM put first (app/api/dialogue_select.py); empty when it did not
  weighed?: string[]; // words of user.unmatched that this choice took into account
  covered?: Cover[]; // words avoided or wanted by the tags that go with them, as there is no tag for the word itself
  offer?: Offer | null; // the question offers its tag in place of words no tag was found for (user.unmatched)
  answer: Answer | null;
  why: QuestionWhy | null;
  hit_rank: number | null;
  relax?: Relaxation[]; // live dialogues, when nothing fits: conditions to drop and the games there would then be
  reply?: Reply | null; // live dialogues: the system's words, written by the LLM from the turn's facts
}

// "3Dは苦手", and the graph has no 3D tag: would only the games with the tag 2D do (include), or the games without some
// tag (exclude)? A no leaves the conditions as they are. app/api/chat_offer.py.
export interface Offer {
  side: "include" | "exclude";
  words: string; // the user's
}

// "3Dは苦手": the tags avoided for the word; "3Dがいい": the tags of which a game needs one (app/api/dialogue_cover.py).
export interface Cover {
  word: string; // the user's
  side?: "include" | "exclude"; // wanted or avoided (missing: avoided)
  tags: Attribute[];
}

// What the system says in a live turn (app/api/chat_evidence.py): before the cards, and the next question.
export interface Reply {
  intro: string;
  ask: string | null;
}

export interface Relaxation {
  kind: "include" | "budget" | "anchor";
  key: string | null;
  attribute: Attribute | null; // the include key's name
  count: number;
  capped: boolean; // count is the cap: at least this many
}

export interface RecordedDialogue {
  id: string;
  run: string;
  relation: Relation | null;
  anchor: GameRef | null;
  target: GameRef;
  turns: DialogueTurn[];
}

// POST /dialogue/turn. The browser keeps `state` (graph IDs, opaque to the screen) and sends it back each turn.
export type CardActionKind = "similar" | "same_developer" | "reject";

// The server's state (app/api/chat_state.py, ChatState), sent back as it came: the screen reads none of it (it shows
// the turn's `state` view). Named here are the fields the server reads the next message with.
export interface ServerState {
  pending?: string | null; // the question on screen after this response (an attribute key); null when none
  recent?: unknown[]; // the last few turns: what the user said, what was read from it and what was asked
  [field: string]: unknown;
}

export interface DialogueTurnRequest {
  dialogue_id?: string;
  state?: ServerState;
  text?: string;
  answer?: { key: string; answer: Answer };
  confirm?: string[];
  confirm_relation?: boolean;
  remove?: string[];
  card?: { appid: string; action: CardActionKind };
  clear_budget?: boolean;
  clear_anchor?: boolean;
  lang: "ja" | "en";
}

// POST /dialogue/stream (app/api/dialogue.py, DialogueEngine.stream): a turn in parts, each as soon as it is there.
export type DialogueEvent =
  | { event: "read"; state: DialogueState } // the message is read: the conditions it left
  // the reply, the games and the next question; its words (asking) and the reasons of the games in `writing` come later
  | { event: "turn"; response: DialogueTurnResponse; asking: boolean; writing: string[] }
  | { event: "ask"; ask: string | null }
  | { event: "reason"; appid: string; explanation: Explanation }; // none for a game the LLM left out

export interface DialogueTurnResponse {
  dialogue_id: string;
  retriever: "tier" | "hard";
  state: ServerState;
  turn: DialogueTurn;
}

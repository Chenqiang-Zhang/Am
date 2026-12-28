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

export interface UserTurn {
  text?: string | null; // live dialogues: what the user typed (include etc. are what the parser read from it)
  max_price?: number | null;
  unmatched?: string[]; // words the parser could not link to the graph
  include: Attribute[];
  exclude: Attribute[];
  anchors: GameRef[];
  relation: Relation | null;
  answer?: { question: Attribute; answer: Answer | null } | null; // the reply to the previous turn's question
  undone?: string[] | null; // live dialogues: the user corrected the last turn, and these conditions were taken back
  repeated?: boolean; // live dialogues: the user only said the last turn's avoided word again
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
  instead?: string | null; // live dialogues: the user's word the question offers an alternative to ("3D": 2D)
  covered?: { word: string; tags: Attribute[] }[]; // live dialogues: tags avoided for a word that has no tag of its own
  answer: Answer | null;
  why: QuestionWhy | null;
  hit_rank: number | null;
  relax?: Relaxation[]; // live dialogues, when nothing fits: conditions to drop and the games there would then be
  selected?: string[]; // live dialogues: games the LLM put first, among those the graph found
  explaining?: string[]; // live dialogues: games whose reason the LLM is still writing
  reply?: Reply | null; // live dialogues: the system's words, the LLM's acknowledgement and the program's counts
}

// What the system says in a live turn (app/api/dialogue_words.py): before the cards, and the next question.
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

export interface DialogueTurnRequest {
  dialogue_id?: string;
  state?: unknown;
  wishes?: unknown; // the last response's, sent back as they came
  text?: string;
  last?: { said: string; question: string | null; instead: string | null; covered: string[]; state: unknown }; // the turn before, to read a typed reply against
  answer?: { key: string; answer: Answer };
  confirm?: string[];
  confirm_relation?: boolean;
  remove?: string[];
  card?: { appid: string; action: CardActionKind };
  clear_budget?: boolean;
  clear_anchor?: boolean;
  lang: "ja" | "en";
}

export interface DialogueTurnResponse {
  dialogue_id: string;
  retriever: "tier" | "hard";
  state: unknown;
  wishes: unknown;
  turn: DialogueTurn;
}

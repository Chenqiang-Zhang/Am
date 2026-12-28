import type { ServerState } from "../types/dialogue";
import type { LiveTurn } from "./LiveDialogue";

// The conversation, kept in this browser tab, so that a reload does not lose it. Closing the tab ends it.
const KEY = "game-concierge.talk.v1";

export interface SavedTalk {
  turns: LiveTurn[]; // the finished ones
  serverState?: ServerState;
  dialogueId?: string;
  retriever: string | null;
  draft: string; // the message that had no answer yet
}

export function loadTalk(): SavedTalk | null {
  try {
    const saved = JSON.parse(sessionStorage.getItem(KEY) ?? "null") as SavedTalk | null;
    return saved && Array.isArray(saved.turns) && saved.turns.length > 0 ? saved : null;
  } catch {
    return null;
  }
}

export function saveTalk(talk: SavedTalk | null) {
  try {
    if (talk) sessionStorage.setItem(KEY, JSON.stringify(talk));
    else sessionStorage.removeItem(KEY);
  } catch {
    // no storage, or it is full: the conversation then lives as long as the page
  }
}

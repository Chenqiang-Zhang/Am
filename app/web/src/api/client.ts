import type {
  ChatRequest,
  ChatResponse,
  Lang,
  RecommendRequest,
  RecommendResponse,
  ReviewsResponse,
  SamplePlayersResponse,
} from "../types/recommend";
import type { DialogueEvent, DialogueTurnRequest } from "../types/dialogue";

const BASE = "/api";
const CHAT_TIMEOUT_MS = 45_000;
// How long to wait for the next part of a turn: the first free text also loads the parser. Once the games are there,
// only the LLM's words are to come, and the screen has its own for them.
const DIALOGUE_TIMEOUT_MS = 90_000;
const DIALOGUE_WORDS_TIMEOUT_MS = 30_000;

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function connectionError(error: unknown): ApiError {
  if (error instanceof DOMException && error.name === "AbortError") {
    return new ApiError(0, "応答に時間がかかっています。しばらくしてからもう一度お試しください。");
  }
  return new ApiError(0, "APIに接続できませんでした。バックエンドが起動しているか確認してください。");
}

function checkStatus(res: Response): void {
  if (res.status === 503) {
    throw new ApiError(res.status, "文章の解析（Ollama）に接続できませんでした。ボタンでの操作は続けられます。");
  }
  if (!res.ok) {
    throw new ApiError(res.status, `APIエラー (${res.status})`);
  }
}

async function request<T>(path: string, init?: RequestInit, timeoutMs?: number): Promise<T> {
  const controller = new AbortController();
  const timeoutId = timeoutMs ? window.setTimeout(() => controller.abort(), timeoutMs) : undefined;
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, { ...init, signal: controller.signal });
  } catch (error) {
    throw connectionError(error);
  } finally {
    window.clearTimeout(timeoutId);
  }
  checkStatus(res);
  return (await res.json()) as T;
}

function postJson(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export function chat(req: ChatRequest): Promise<ChatResponse> {
  return request("/chat", postJson(req), CHAT_TIMEOUT_MS);
}

// One turn of the dialogue: `onEvent` gets each part as it arrives (one JSON object per line). Ends with the last
// part, or when `controller` is aborted; throws an ApiError when the connection fails or nothing comes for too long.
export async function dialogueStream(req: DialogueTurnRequest, onEvent: (event: DialogueEvent) => void,
                                     controller: AbortController): Promise<void> {
  let timeoutId: number | undefined;
  let timeoutMs = DIALOGUE_TIMEOUT_MS;
  const waitAgain = () => {
    window.clearTimeout(timeoutId);
    timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  };
  try {
    waitAgain();
    const res = await fetch(`${BASE}/dialogue/stream`, { ...postJson(req), signal: controller.signal });
    checkStatus(res);
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let rest = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      const lines = (rest + decoder.decode(value, { stream: true })).split("\n");
      rest = lines.pop()!; // the start of the next line
      for (const line of lines) {
        const event = JSON.parse(line) as DialogueEvent;
        if (event.event === "turn") timeoutMs = DIALOGUE_WORDS_TIMEOUT_MS;
        onEvent(event);
      }
      waitAgain();
    }
  } catch (error) {
    throw error instanceof ApiError ? error : connectionError(error);
  } finally {
    window.clearTimeout(timeoutId);
  }
}

export function recommend(req: RecommendRequest): Promise<RecommendResponse> {
  return request("/recommend", postJson(req));
}

export function samplePlayers(limit = 10): Promise<SamplePlayersResponse> {
  return request(`/players/sample?limit=${limit}`);
}

export function fetchReviews(appid: string, limit = 5): Promise<ReviewsResponse> {
  return request(`/games/${appid}/reviews?limit=${limit}`);
}

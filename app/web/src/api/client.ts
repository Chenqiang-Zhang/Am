import type {
  ChatRequest,
  ChatResponse,
  Lang,
  RecommendRequest,
  RecommendResponse,
  ReviewsResponse,
  SamplePlayersResponse,
} from "../types/recommend";
import type { DialogueTurnRequest, DialogueTurnResponse, Explanation } from "../types/dialogue";

const BASE = "/api";
const CHAT_TIMEOUT_MS = 45_000;
const REASONS_TIMEOUT_MS = 30_000;
const DIALOGUE_TIMEOUT_MS = 90_000; // the first free text also loads the parser

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

// The response once its headers are in; `controller` stays usable to stop reading the body.
async function send(path: string, init?: RequestInit, timeoutMs?: number,
                    controller = new AbortController()): Promise<Response> {
  const timeoutId = timeoutMs ? window.setTimeout(() => controller.abort(), timeoutMs) : undefined;
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, { ...init, signal: controller.signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError(0, "応答に時間がかかっています。しばらくしてからもう一度お試しください。");
    }
    throw new ApiError(0, "APIに接続できませんでした。バックエンドが起動しているか確認してください。");
  } finally {
    window.clearTimeout(timeoutId);
  }
  if (res.status === 503) {
    throw new ApiError(res.status, "文章の解析（Ollama）に接続できませんでした。ボタンでの操作は続けられます。");
  }
  if (!res.ok) {
    throw new ApiError(res.status, `APIエラー (${res.status})`);
  }
  return res;
}

async function request<T>(path: string, init?: RequestInit, timeoutMs?: number): Promise<T> {
  return (await (await send(path, init, timeoutMs)).json()) as T;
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

export interface StreamedTurn {
  response: DialogueTurnResponse;
  reasons: Promise<Record<string, Explanation>>; // empty when the stream breaks: the screen has its own sentences
}

// The turn arrives first and the LLM's reasons after it, as two JSON lines.
export async function dialogueTurn(req: DialogueTurnRequest, controller: AbortController): Promise<StreamedTurn> {
  const res = await send("/dialogue/turn/stream", postJson(req), DIALOGUE_TIMEOUT_MS, controller);
  const lines = readLines(res);
  const first = await lines.next();
  if (first.done) throw new ApiError(0, "APIの応答が途中で切れました。もう一度お試しください。");
  const late = new Promise<Record<string, Explanation>>((resolve) => window.setTimeout(resolve, REASONS_TIMEOUT_MS, {}));
  const written = lines.next()
    .then((line) => (line.done ? {} : (JSON.parse(line.value) as { explanations: Record<string, Explanation> }).explanations))
    .catch(() => ({}));
  const reasons = Promise.race([written, late]);
  return { response: JSON.parse(first.value) as DialogueTurnResponse, reasons };
}

async function* readLines(res: Response): AsyncGenerator<string, void> {
  const reader = res.body!.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    rest += decoder.decode(value, { stream: !done });
    const lines = rest.split("\n");
    rest = lines.pop() ?? "";
    for (const line of lines) if (line) yield line;
    if (done) return;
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

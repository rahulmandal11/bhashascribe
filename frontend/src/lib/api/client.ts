import type {
  ApiErrorBody,
  FeedbackRequest,
  HealthResponse,
  LanguageChoice,
  Task,
  TranscriptionResponse,
} from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:7860").replace(
  /\/$/,
  "",
);

export const STREAM_URL = `${API_URL.replace(/^http/, "ws")}/api/v1/stream`;

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/v1${path}`, init);
  } catch {
    throw new ApiError(0, "network", "Could not reach the server.");
  }
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as ApiErrorBody | null;
    throw new ApiError(
      response.status,
      body?.error.code ?? `http_${response.status}`,
      body?.error.message ?? response.statusText,
    );
  }
  return (await response.json()) as T;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { signal, cache: "no-store" });
}

export function transcribe(
  file: File,
  options: { language: LanguageChoice; task: Task },
  signal?: AbortSignal,
): Promise<TranscriptionResponse> {
  const body = new FormData();
  body.append("file", file);
  body.append("language", options.language);
  body.append("task", options.task);
  return request<TranscriptionResponse>("/transcribe", { method: "POST", body, signal });
}

export function sendFeedback(feedback: FeedbackRequest): Promise<{ status: string }> {
  return request("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(feedback),
  });
}

/** Resolves once the model is loaded, polling while the free server wakes up. */
export async function waitForServer(
  onWaking: () => void,
  signal?: AbortSignal,
  timeoutMs = 180_000,
): Promise<HealthResponse> {
  const deadline = Date.now() + timeoutMs;
  let warned = false;
  for (;;) {
    try {
      const health = await getHealth(signal);
      if (health.model_loaded) return health;
    } catch (error) {
      if (signal?.aborted) throw error;
    }
    if (!warned) {
      warned = true;
      onWaking();
    }
    if (Date.now() > deadline) {
      throw new ApiError(503, "server_unavailable", "The server did not start in time.");
    }
    await new Promise((resolve) => setTimeout(resolve, 3000));
  }
}

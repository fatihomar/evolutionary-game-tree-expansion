import type {
  AiMoveApiResponse,
  AlgorithmId,
  CompareApiResponse,
  GameStateData,
  SearchDepth,
  Stage9ResultsResponse,
} from "../types/game";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      const first = body.detail[0] as { msg?: unknown };
      if (typeof first?.msg === "string") {
        return first.msg;
      }
    }
  } catch {
    // Ignore non-JSON body
  }
  return `Sunucu isteği başarısız oldu (HTTP ${response.status}).`;
}

async function postJson<T>(
  url: string,
  payload: unknown,
  signal?: AbortSignal
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      "Sunucuya bağlanılamadı. Yerel Python API sunucusunun çalıştığını doğrulayın.",
      0
    );
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { method: "GET", signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new ApiError(
      "Sunucuya bağlanılamadı. Yerel Python API sunucusunun çalıştığını doğrulayın.",
      0
    );
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export function fetchGameState(
  moves: readonly number[],
  signal?: AbortSignal
): Promise<GameStateData> {
  return postJson<GameStateData>("/api/state", { moves: [...moves] }, signal);
}

export function requestAiMove(
  moves: readonly number[],
  algorithm: AlgorithmId,
  depth: SearchDepth,
  signal?: AbortSignal
): Promise<AiMoveApiResponse> {
  return postJson<AiMoveApiResponse>(
    "/api/ai-move",
    { moves: [...moves], algorithm, depth },
    signal
  );
}

export { postJson };


export function requestComparison(
  moves: readonly number[],
  depth: SearchDepth,
  signal?: AbortSignal
): Promise<CompareApiResponse> {
  return postJson<CompareApiResponse>(
    "/api/compare",
    { moves: [...moves], depth },
    signal
  );
}


export function fetchStage9Results(
  signal?: AbortSignal
): Promise<Stage9ResultsResponse> {
  return getJson<Stage9ResultsResponse>("/api/results", signal);
}

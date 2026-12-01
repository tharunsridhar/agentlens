const API_BASE: string =
  import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? 'http://localhost:8000' : '');

export class ApiError extends Error {
  readonly status: number | null;

  constructor(message: string, status: number | null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

/**
 * GET a JSON document from the API.
 *
 * The Accept header matters: the server answers browser navigations on the same paths with
 * the dashboard's index.html.
 */
export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      headers: { Accept: 'application/json' },
      signal,
    });
  } catch (cause) {
    if (signal?.aborted) throw cause;
    throw new ApiError(
      'Could not reach the AgentLens API. Start it with "agentlens serve" and try again.',
      null,
    );
  }
  if (!response.ok) {
    throw new ApiError(await errorMessage(response), response.status);
  }
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError('The API sent a response that is not valid JSON.', response.status);
  }
}

async function errorMessage(response: Response): Promise<string> {
  const fallback = `The API request failed with status ${response.status}.`;
  try {
    const body: unknown = await response.json();
    if (typeof body === 'object' && body !== null && 'detail' in body) {
      return typeof body.detail === 'string' ? body.detail : fallback;
    }
  } catch {
    return fallback;
  }
  return fallback;
}

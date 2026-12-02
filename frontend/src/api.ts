const TOKEN_KEY = "annotator.token";

function readToken(): string | null {
  try { return localStorage.getItem(TOKEN_KEY); } catch { return null; }
}
let token: string | null = readToken();

export function setToken(t: string | null) {
  token = t;
  try { t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY); } catch { /* private mode */ }
}
export const hasToken = () => !!token;

export class ApiError extends Error {
  constructor(public status: number, public detail: unknown) {
    super(typeof detail === "string" ? detail : `HTTP ${status}`);
  }
}

let onUnauthorized: () => void = () => {};
export const setUnauthorizedHandler = (fn: () => void) => { onUnauthorized = fn; };

function authHeaders(): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function api<T = unknown>(path: string, opts: { method?: string; body?: unknown; form?: FormData; keepalive?: boolean } = {}): Promise<T> {
  const headers: Record<string, string> = authHeaders();
  let body: BodyInit | undefined;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(opts.body); }
  const res = await fetch(`/api/v1${path}`, { method: opts.method ?? (body ? "POST" : "GET"), headers, body, keepalive: opts.keepalive });
  if (res.status === 401) { setToken(null); onUnauthorized(); }
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) throw new ApiError(res.status, data?.detail ?? data);
  return data as T;
}

/** Download an authenticated file (export archive) via blob. */
export async function download(path: string, fallbackName: string) {
  const res = await fetch(path, { headers: authHeaders() });
  if (!res.ok) throw new ApiError(res.status, await res.text());
  const cd = res.headers.get("Content-Disposition") ?? "";
  const name = /filename="?([^";]+)"?/.exec(cd)?.[1] ?? fallbackName;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export function errorMessage(e: unknown): string {
  if (e instanceof ApiError) {
    const d = e.detail as { issues?: { message?: string; code: string }[] } | string | null;
    if (typeof d === "string") return d;
    if (d && typeof d === "object" && "issues" in d && d.issues) return d.issues.map(i => i.message ?? i.code).join("; ");
    if (d && typeof d === "object" && "message" in d) return String((d as { message: string }).message);
    if (Array.isArray(d)) {  // FastAPI validation errors
      return d.map((x: { loc?: string[]; msg?: string }) => `${x.loc?.[x.loc.length - 1] ?? ""}: ${x.msg ?? ""}`).join("; ");
    }
    return e.message;
  }
  return e instanceof Error ? e.message : String(e);
}

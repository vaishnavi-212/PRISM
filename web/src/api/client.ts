// Typed fetch wrapper: adds the bearer token, refreshes it once on 401, and turns
// RFC 9457 problem responses into readable errors.

export type Role = "admin" | "researcher" | "viewer";
export interface User { id: string; email: string; role: Role; is_active: boolean; created_at: string }
interface Tokens { access_token: string; refresh_token: string; expires_in: number; user: User }

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";
const KEY = "prism.session";

export class ApiError extends Error {
  status: number;
  requestId?: string;
  constructor(status: number, message: string, requestId?: string) {
    super(message);
    this.status = status;
    this.requestId = requestId;
  }
}

function load(): Tokens | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as Tokens) : null;
  } catch {
    return null;
  }
}

let session: Tokens | null = load();
const listeners = new Set<() => void>();

function save(t: Tokens | null) {
  session = t;
  try {
    if (t) sessionStorage.setItem(KEY, JSON.stringify(t));
    else sessionStorage.removeItem(KEY);
  } catch {
    /* storage unavailable: keep the session in memory only */
  }
  listeners.forEach((f) => f());
}

export const auth = {
  get user() { return session?.user ?? null; },
  get token() { return session?.access_token ?? null; },
  subscribe(f: () => void) { listeners.add(f); return () => listeners.delete(f); },
  async login(email: string, password: string) {
    const t = await raw<Tokens>("POST", "/api/v1/auth/login", { email, password }, false);
    save(t);
    return t.user;
  },
  async logout() {
    const rt = session?.refresh_token;
    try { if (rt) await api.post("/auth/logout", { refresh_token: rt }); } catch { /* ignore */ }
    save(null);
  },
  clear() { save(null); },
};

let refreshing: Promise<boolean> | null = null;
async function refresh(): Promise<boolean> {
  if (!session?.refresh_token) return false;
  refreshing ??= (async () => {
    try {
      const t = await raw<Tokens>("POST", "/api/v1/auth/refresh", { refresh_token: session!.refresh_token }, false);
      save(t);
      return true;
    } catch {
      save(null);
      return false;
    } finally {
      setTimeout(() => (refreshing = null), 0);
    }
  })();
  return refreshing;
}

async function raw<T>(method: string, path: string, body?: unknown, withAuth = true, retry = true): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (withAuth && session) headers.Authorization = `Bearer ${session.access_token}`;
  const res = await fetch(BASE + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  if (res.status === 401 && withAuth && retry && (await refresh())) return raw<T>(method, path, body, withAuth, false);
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  const data = text ? JSON.parse(text) : null;
  if (!res.ok) {
    let msg = res.statusText;
    if (data?.detail) msg = typeof data.detail === "string" ? data.detail : data.detail.map((d: any) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
    if (res.status === 401 && withAuth) save(null);
    throw new ApiError(res.status, msg, data?.request_id);
  }
  return data as T;
}

export const api = {
  get: <T,>(p: string) => raw<T>("GET", "/api/v1" + p),
  post: <T,>(p: string, b?: unknown) => raw<T>("POST", "/api/v1" + p, b ?? {}),
  put: <T,>(p: string, b: unknown) => raw<T>("PUT", "/api/v1" + p, b),
  patch: <T,>(p: string, b: unknown) => raw<T>("PATCH", "/api/v1" + p, b),
  del: (p: string) => raw<void>("DELETE", "/api/v1" + p),
};

export function wsUrl(): string {
  const base = BASE || window.location.origin;
  const u = new URL("/api/v1/ws/events", base);
  u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
  u.searchParams.set("token", session?.access_token ?? "");
  return u.toString();
}

export const can = {
  write: (u: User | null) => !!u && (u.role === "researcher" || u.role === "admin"),
  admin: (u: User | null) => !!u && u.role === "admin",
};

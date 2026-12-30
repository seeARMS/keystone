const STORAGE_KEY = "keystone.adminToken"
const SESSION_KEY = "keystone.session"
const USER_KEY = "keystone.user"

/**
 * The dashboard's site-admin token (web.admin_token on the server).
 *
 * It is kept in localStorage rather than in the page bundle: the server only
 * accepts site writes and the full topology view with it, and it must never be
 * baked into a committed asset.
 */
export function readAdminToken(): string {
  try {
    return window.localStorage.getItem(STORAGE_KEY) ?? ""
  } catch {
    return ""
  }
}

export function saveAdminToken(token: string): void {
  try {
    const trimmed = token.trim()
    if (trimmed) window.localStorage.setItem(STORAGE_KEY, trimmed)
    else window.localStorage.removeItem(STORAGE_KEY)
  } catch {
    // Private browsing or a locked-down profile: the token stays in memory only.
  }
}

/** User-session auth (web.users on the server). */
export interface Session {
  token: string
  username: string
  role: string
}

export function readSession(): Session | null {
  try {
    const raw = window.localStorage.getItem(SESSION_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Session
    if (parsed && typeof parsed.token === "string" && parsed.token) return parsed
    return null
  } catch {
    return null
  }
}

export function saveSession(session: Session | null): void {
  try {
    if (session) {
      window.localStorage.setItem(SESSION_KEY, JSON.stringify(session))
      window.localStorage.setItem(USER_KEY, session.username)
    } else {
      window.localStorage.removeItem(SESSION_KEY)
      window.localStorage.removeItem(USER_KEY)
    }
  } catch {
    // Private browsing: session stays in memory only.
  }
}

export async function login(username: string, password: string): Promise<Session> {
  const res = await fetch("api/login", {
    method: "POST",
    cache: "no-store",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ username, password }),
  })
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as { error?: string }
    throw new Error(body.error || `Login failed (${res.status})`)
  }
  const body = (await res.json()) as { token: string; username: string; role: string }
  const session: Session = { token: body.token, username: body.username, role: body.role }
  saveSession(session)
  return session
}

export async function logout(session: Session | null): Promise<void> {
  if (!session) return
  try {
    await fetch("api/logout", {
      method: "POST",
      cache: "no-store",
      headers: { "x-session": session.token },
    })
  } catch {
    // Best effort; the local session is cleared regardless.
  }
  saveSession(null)
}
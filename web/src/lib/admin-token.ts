const STORAGE_KEY = "keystone.adminToken"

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

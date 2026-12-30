import { useCallback, useEffect, useRef, useState } from "react"

import type { DemoConfig } from "@/lib/demo"
import { advanceDemo, applyDemoEvent, shiftTimestamps } from "@/lib/demo"
import { num } from "@/lib/format"
import { readAdminToken, saveAdminToken, readSession, saveSession, login, logout, type Session } from "@/lib/admin-token"
import type { FeedEvent, InitialPayload, KeystoneStatus, Site } from "@/lib/types"

export const POLL_INTERVAL_MS = 3000
const HISTORY_LIMIT = 40
const REQUEST_TIMEOUT_MS = 8000
/** Demo: samples of history drawn before load, and how often (in ticks) a queued event arrives. */
const DEMO_BACKFILL = 14
const DEMO_EVENT_EVERY = 4

export type Connection = "snapshot" | "demo" | "connecting" | "live" | "paused" | "reconnecting"

export interface Sample {
  t: number
  frames: number
  events: number
  captions: number
}

export interface KeystoneData {
  status: KeystoneStatus
  events: FeedEvent[]
  activity: FeedEvent[]
  connection: Connection
  lastUpdated: number | null
  /** Server render time of the embedded seed (ms epoch), if provided. */
  generatedAt: number | null
  /** Set when the page is a sample-data demo rather than a real Keystone. */
  demo: DemoConfig | null
  /** Rolling client-side samples used for live throughput sparklines. */
  history: Sample[]
  live: boolean
  setLive: (live: boolean) => void
  refresh: () => void
  saveSite: (id: string, patch: Partial<Site> | null, operation?: "create" | "edit") => Promise<void>
  sitesAuthorized: boolean
  /** Site-admin token from web.admin_token; empty means site writes are off. */
  adminToken: string
  setAdminToken: (token: string) => void
  /** User session when the server uses web.users auth; null otherwise. */
  session: Session | null
  login: (username: string, password: string) => Promise<Session>
  logout: (session: Session | null) => Promise<void>
}

function readSeed(): InitialPayload {
  try {
    const el = document.getElementById("keystone-initial-data")
    if (el?.textContent) {
      const parsed = JSON.parse(el.textContent) as InitialPayload | null
      if (parsed && typeof parsed === "object") return parsed
    }
  } catch {
    // A malformed seed just means we wait for the first poll.
  }
  return {}
}

/** Served pages poll the JSON API; a saved/static copy (file://) is a frozen snapshot. */
function canPoll(): boolean {
  return window.location.protocol === "http:" || window.location.protocol === "https:"
}

function sampleOf(status: KeystoneStatus): Omit<Sample, "t"> {
  const cams = Array.isArray(status.aiport?.pairedCameras) ? status.aiport.pairedCameras : []
  return {
    frames: cams.reduce((a, c) => a + num(c?.framesAnalyzed), 0),
    events: cams.reduce((a, c) => a + num(c?.eventsEmitted) + num(c?.audioEventsEmitted), 0),
    captions: num(status.worker?.completed),
  }
}

async function getJson<T>(path: string, signal: AbortSignal): Promise<T> {
  const res = await fetch(path, { cache: "no-store", signal })
  if (!res.ok) throw new Error(`${path} → HTTP ${res.status}`)
  return (await res.json()) as T
}

interface InitialState {
  status: KeystoneStatus
  events: FeedEvent[]
  activity: FeedEvent[]
  history: Sample[]
  lastUpdated: number | null
}

function initialState(seed: InitialPayload, pollable: boolean, demo: DemoConfig | null): InitialState {
  const status = seed.status ?? {}
  const events = Array.isArray(seed.events) ? seed.events : []
  const activity = Array.isArray(seed.activity) ? seed.activity : []
  const hasSeed = Object.keys(status).length > 0
  const now = Date.now()
  if (demo) {
    // Re-date the sample so it happened just now, and pre-draw a little history.
    const anchor = num(seed.generatedAt) || Math.max(0, ...[...events, ...activity].map((e) => num(e.timestamp)))
    const delta = anchor > 0 ? now - anchor : 0
    let st = status
    const history: Sample[] = []
    for (let k = DEMO_BACKFILL; k >= 0; k--) {
      const t = now - k * POLL_INTERVAL_MS
      if (k < DEMO_BACKFILL) st = advanceDemo(st, POLL_INTERVAL_MS / 1000, t / 1000)
      history.push({ t, ...sampleOf(st) })
    }
    return {
      status: st,
      events: shiftTimestamps(events, delta),
      activity: shiftTimestamps(activity, delta),
      history,
      lastUpdated: now,
    }
  }
  const served = hasSeed && pollable
  return {
    status,
    events,
    activity,
    history: served ? [{ t: now, ...sampleOf(status) }] : [],
    lastUpdated: served ? now : null,
  }
}

function readDemo(seed: InitialPayload): DemoConfig | null {
  const d = seed.demo
  return d && typeof d === "object" ? d : null
}

export function useKeystoneData(): KeystoneData {
  const [seed] = useState(readSeed)
  const [demo] = useState(() => readDemo(seed))
  const pollable = canPoll() && !demo
  const hasSeed = Boolean(seed.status && Object.keys(seed.status).length)
  const [init] = useState(() => initialState(seed, pollable, demo))

  const [status, setStatus] = useState<KeystoneStatus>(init.status)
  const [events, setEvents] = useState<FeedEvent[]>(init.events)
  const [activity, setActivity] = useState<FeedEvent[]>(init.activity)
  const [live, setLiveState] = useState(pollable || Boolean(demo))
  const [failed, setFailed] = useState(false)
  const [everLoaded, setEverLoaded] = useState(hasSeed)
  const [lastUpdated, setLastUpdated] = useState<number | null>(init.lastUpdated)
  const [history, setHistory] = useState<Sample[]>(init.history)
  const [adminToken, setAdminTokenState] = useState<string>(() => readAdminToken())
  const [session, setSession] = useState<Session | null>(() => readSession())
  const [siteDetails, setSiteDetails] = useState<Site[]>([])
  const inflight = useRef<AbortController | null>(null)
  const statusRef = useRef(init.status)
  const demoTick = useRef(0)
  const demoQueue = useRef<FeedEvent[]>(Array.isArray(demo?.queue) ? [...demo.queue] : [])
  // Without a server-rendered seed (e.g. `npm run dev`), fetch immediately instead of waiting a tick.
  const needsFirstFetch = useRef(!hasSeed)

  const poll = useCallback(async () => {
    if (!pollable) return
    inflight.current?.abort()
    const ctrl = new AbortController()
    inflight.current = ctrl
    const timer = window.setTimeout(() => ctrl.abort(), REQUEST_TIMEOUT_MS)
    try {
      const [s, e, a] = await Promise.all([
        getJson<KeystoneStatus>("api/status", ctrl.signal),
        getJson<{ events?: FeedEvent[] }>("api/events", ctrl.signal),
        getJson<{ activity?: FeedEvent[] }>("api/activity", ctrl.signal),
      ])
      if (!s || typeof s !== "object") throw new Error("Malformed /api/status payload")
      const now = Date.now()
      setStatus(s)
      setEvents(Array.isArray(e?.events) ? e.events : [])
      setActivity(Array.isArray(a?.activity) ? a.activity : [])
      setLastUpdated(now)
      setFailed(false)
      setEverLoaded(true)
      setHistory((h) => [...h, { t: now, ...sampleOf(s) }].slice(-HISTORY_LIMIT))
    } catch (err) {
      if (ctrl.signal.aborted && inflight.current !== ctrl) return
      setFailed(true)
      if (!(err instanceof DOMException)) console.warn("Keystone poll failed:", err)
    } finally {
      window.clearTimeout(timer)
    }
  }, [pollable])

  useEffect(() => {
    if (!pollable || !live) return
    let timer: number | undefined
    const tick = () => {
      if (document.visibilityState === "visible") void poll()
    }
    const start = () => {
      window.clearInterval(timer)
      timer = window.setInterval(tick, POLL_INTERVAL_MS)
    }
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void poll()
        start()
      } else {
        window.clearInterval(timer)
      }
    }
    const first = needsFirstFetch.current ? window.setTimeout(tick, 0) : undefined
    needsFirstFetch.current = false
    start()
    document.addEventListener("visibilitychange", onVisibility)
    return () => {
      window.clearTimeout(first)
      window.clearInterval(timer)
      document.removeEventListener("visibilitychange", onVisibility)
      // Detach before aborting so the aborted request isn't reported as a connection failure.
      const pending = inflight.current
      inflight.current = null
      pending?.abort()
    }
  }, [pollable, live, poll])

  useEffect(() => {
    statusRef.current = status
  }, [status])

  // Demo mode: no API, so advance the sample data locally on the same cadence.
  useEffect(() => {
    if (!demo || !live) return
    const id = window.setInterval(() => {
      if (document.visibilityState !== "visible") return
      const now = Date.now()
      demoTick.current += 1
      let next = advanceDemo(statusRef.current, POLL_INTERVAL_MS / 1000, now / 1000)
      if (demoTick.current % DEMO_EVENT_EVERY === 2 && demoQueue.current.length) {
        const arrived = { ...demoQueue.current.shift()!, timestamp: now }
        next = applyDemoEvent(next, arrived)
        setActivity((a) => [arrived, ...a].slice(0, 60))
      }
      statusRef.current = next
      setStatus(next)
      setLastUpdated(now)
      setHistory((h) => [...h, { t: now, ...sampleOf(next) }].slice(-HISTORY_LIMIT))
    }, POLL_INTERVAL_MS)
    return () => window.clearInterval(id)
  }, [demo, live])

  const setLive = useCallback(
    (next: boolean) => {
      setLiveState(next)
      if (next) void poll()
    },
    [poll],
  )

  let connection: Connection
  if (demo) connection = live ? "demo" : "paused"
  else if (!pollable) connection = "snapshot"
  else if (!live) connection = "paused"
  else if (failed) connection = "reconnecting"
  else if (!everLoaded) connection = "connecting"
  else connection = "live"

  const [sitesAuthorized, setSitesAuthorized] = useState(false)
  const [siteRevision, setSiteRevision] = useState(0)
  const setAdminToken = useCallback((next: string) => {
    setSiteDetails([])
    setSitesAuthorized(false)
    saveAdminToken(next)
    setAdminTokenState(next.trim())
  }, [])

  // The full site view (console hosts, IPs, adoption CIDRs) is gated exactly like
  // a write, so it is only fetched once an admin token or user session is present.
  useEffect(() => {
    if (!pollable || (!adminToken && !session)) return
    let cancelled = false
    const load = async () => {
      try {
        const headers: Record<string, string> = {}
        if (session) headers["x-session"] = session.token
        else if (adminToken) headers["x-token"] = adminToken
        const res = await fetch("api/sites", {
          cache: "no-store",
          headers,
        })
        if (res.status === 401) {
          // Session expired or invalid — clear it so the login form reappears.
          if (session) {
            saveSession(null)
            setSession(null)
          }
          return
        }
        if (!res.ok) return
        const body = (await res.json()) as { sites?: Site[]; authorized?: boolean }
        if (cancelled || !Array.isArray(body.sites)) return
        setSiteDetails(body.authorized ? body.sites : [])
        setSitesAuthorized(body.authorized === true)
      } catch {
        // A bad credential just leaves the redacted view in place.
      }
    }
    const timer = window.setTimeout(load, 500)
    return () => {
      window.clearTimeout(timer)
      cancelled = true
    }
  }, [pollable, adminToken, session, siteRevision])

  const saveSite = useCallback(
    async (id: string, patch: Partial<Site> | null, operation?: "create" | "edit") => {
      const headers: Record<string, string> = { "content-type": "application/json" }
      if (session) headers["x-session"] = session.token
      else if (adminToken) headers["x-token"] = adminToken
      const response = await fetch("api/sites", {
        method: "PUT",
        cache: "no-store",
        headers,
        body: JSON.stringify({ sites: { [id]: patch }, operation }),
      })
      if (!response.ok) throw new Error(await response.text() || "Site update failed")
      setSiteRevision((previous) => previous + 1)
      await poll()
    },
    [adminToken, session, poll],
  )

  const details = new Map(siteDetails.map((site) => [site.id, site]))
  return {
    status: siteDetails.length ? {
      ...status,
      sites: status.sites?.map((site) => ({ ...details.get(site.id), ...site })),
    } : status,
    events,
    activity,
    connection,
    lastUpdated,
    generatedAt: num(seed.generatedAt) > 0 ? num(seed.generatedAt) : null,
    demo,
    history,
    live,
    setLive,
    refresh: poll,
    saveSite,
    sitesAuthorized,
    adminToken,
    setAdminToken,
    session,
    login,
    logout,
  }
}

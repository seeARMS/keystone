import { useCallback, useEffect, useRef, useState } from "react"

import { num } from "@/lib/format"
import type { FeedEvent, InitialPayload, KeystoneStatus } from "@/lib/types"

export const POLL_INTERVAL_MS = 3000
const HISTORY_LIMIT = 40
const REQUEST_TIMEOUT_MS = 8000

export type Connection = "snapshot" | "connecting" | "live" | "paused" | "reconnecting"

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
  /** Rolling client-side samples used for live throughput sparklines. */
  history: Sample[]
  live: boolean
  setLive: (live: boolean) => void
  refresh: () => void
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

export function useKeystoneData(): KeystoneData {
  const [seed] = useState(readSeed)
  const pollable = canPoll()
  const hasSeed = Boolean(seed.status && Object.keys(seed.status).length)

  const [status, setStatus] = useState<KeystoneStatus>(seed.status ?? {})
  const [events, setEvents] = useState<FeedEvent[]>(seed.events ?? [])
  const [activity, setActivity] = useState<FeedEvent[]>(seed.activity ?? [])
  const [live, setLiveState] = useState(pollable)
  const [failed, setFailed] = useState(false)
  const [everLoaded, setEverLoaded] = useState(hasSeed)
  const [lastUpdated, setLastUpdated] = useState<number | null>(() => (hasSeed && pollable ? Date.now() : null))
  const [history, setHistory] = useState<Sample[]>(() =>
    hasSeed && pollable ? [{ t: Date.now(), ...sampleOf(seed.status ?? {}) }] : [],
  )
  const inflight = useRef<AbortController | null>(null)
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

  const setLive = useCallback(
    (next: boolean) => {
      setLiveState(next)
      if (next) void poll()
    },
    [poll],
  )

  let connection: Connection
  if (!pollable) connection = "snapshot"
  else if (!live) connection = "paused"
  else if (failed) connection = "reconnecting"
  else if (!everLoaded) connection = "connecting"
  else connection = "live"

  return {
    status,
    events,
    activity,
    connection,
    lastUpdated,
    generatedAt: num(seed.generatedAt) > 0 ? num(seed.generatedAt) : null,
    history,
    live,
    setLive,
    refresh: () => void poll(),
  }
}

// Demo mode: the hosted demo (keystone.armstr.ng/demo) and other sample-data
// renders have no API to poll, so the page animates its own sample data:
// counters advance like a busy AI Port and queued sample events "arrive".

import { num } from "@/lib/format"
import type { FeedEvent, KeystoneStatus } from "@/lib/types"

export interface DemoConfig {
  /** Where "Get Keystone" points, e.g. the project homepage. */
  link?: string | null
  /** Sample events released one at a time while the demo runs. */
  queue?: FeedEvent[]
}

/** Move sample timestamps so the newest one lands `ageMs` before `now`. */
export function shiftTimestamps(items: FeedEvent[], delta: number): FeedEvent[] {
  return items.map((e) => (num(e.timestamp) > 0 ? { ...e, timestamp: num(e.timestamp) + delta } : e))
}

/** Advance per-camera frame and relay counters by `dtSec` seconds of simulated work. */
export function advanceDemo(status: KeystoneStatus, dtSec: number, tSec: number): KeystoneStatus {
  const cams = status.aiport?.pairedCameras
  if (!Array.isArray(cams) || !cams.length) return status
  const pairedCameras = cams.map((cam, i) => {
    const channels = cam.channels ?? {}
    const live = Object.values(channels).some((c) => c?.connected) || cam.relayRunning
    if (!live) return cam
    // Analysis runs at roughly half the stream rate, drifting smoothly per camera.
    const rate = num(cam.fps, 15) * (0.45 + 0.15 * Math.sin(tSec / 9 + i * 1.7))
    const nextChannels = Object.fromEntries(
      Object.entries(channels).map(([k, c]) => [
        k,
        c?.connected ? { ...c, bytesSent: num(c.bytesSent) + Math.round(dtSec * 180_000) } : c,
      ]),
    )
    const added = Object.values(nextChannels).reduce((a, c) => a + num(c?.bytesSent), 0) -
      Object.values(channels).reduce((a, c) => a + num(c?.bytesSent), 0)
    return {
      ...cam,
      channels: nextChannels,
      framesAnalyzed: num(cam.framesAnalyzed) + Math.round(dtSec * rate),
      bytesSent: num(cam.bytesSent) + added,
    }
  })
  return { ...status, aiport: { ...status.aiport, pairedCameras } }
}

/** Count a newly arrived sample event in the matching subsystem totals. */
export function applyDemoEvent(status: KeystoneStatus, event: FeedEvent): KeystoneStatus {
  const kind = String(event.kind ?? event.type ?? "").toLowerCase()
  const ap = { ...status.aiport }
  const worker = { ...status.worker }
  const cams = (ap.pairedCameras ?? []).map((c) =>
    c.deviceId && c.deviceId === event.cameraId
      ? kind === "audio"
        ? { ...c, audioEventsEmitted: num(c.audioEventsEmitted) + 1 }
        : { ...c, eventsEmitted: num(c.eventsEmitted) + 1 }
      : c,
  )
  ap.pairedCameras = cams
  if (kind === "audio") ap.totalAudioEvents = num(ap.totalAudioEvents) + 1
  else ap.totalSmartEvents = num(ap.totalSmartEvents) + 1
  if (kind === "package") ap.totalPackages = num(ap.totalPackages) + 1
  if (kind === "" || kind === "caption") worker.completed = num(worker.completed) + 1
  return { ...status, aiport: ap, worker }
}

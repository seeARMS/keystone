// Demo mode: the hosted demo (keystone.armstr.ng/demo) and other sample-data
// renders have no API to poll, so the page animates its own sample data:
// counters advance like a busy AI Port and queued sample events "arrive".

import { uniquePlates } from "@/lib/derive"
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

/** Advance per-camera frame and relay counters, and the peers' frames, by `dtSec` seconds of simulated work. */
export function advanceDemo(status: KeystoneStatus, dtSec: number, tSec: number): KeystoneStatus {
  return advancePeers(advanceAiPort(status, dtSec, tSec), dtSec, tSec)
}

/** Other AI Ports analyze about 6 frames a second per camera, stamped as if the AI Key just polled them. */
function advancePeers(status: KeystoneStatus, dtSec: number, tSec: number): KeystoneStatus {
  if (!Array.isArray(status.peers) || !status.peers.length) return status
  const peers = status.peers.map((peer) => {
    if (!peer.reachable) return peer
    const cameras = (peer.cameras ?? []).map((cam, i) => ({
      ...cam,
      framesAnalyzed: num(cam.framesAnalyzed) + Math.round(dtSec * (6 + Math.sin(tSec / 7 + i))),
    }))
    return {
      ...peer,
      cameras,
      framesAnalyzed: cameras.reduce((a, c) => a + c.framesAnalyzed, 0),
      updatedAt: Math.round(tSec * 1000),
    }
  })
  return { ...status, peers }
}

function advanceAiPort(status: KeystoneStatus, dtSec: number, tSec: number): KeystoneStatus {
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

/** Count a newly arrived sample event in every total it would move on a real Keystone. */
export function applyDemoEvent(status: KeystoneStatus, event: FeedEvent): KeystoneStatus {
  const kind = String(event.kind ?? event.type ?? "").toLowerCase()
  const speech = kind === "stt" || kind === "speechtotext"
  const audio = kind === "audio"
  const smart = !speech && !audio
  const plates = uniquePlates(event).length
  const faceMatches = (event.identities ?? []).filter((i) => String(i?.source ?? "").toLowerCase() === "face").length
  // The AI Port counts every quality face it detects (aiport.py), matched or not;
  // only faces.facesMatched follows the named identities.
  const facesDetected = Math.max(num(event.faces?.qualityFaces), faceMatches)
  const faceScan = Boolean(event.faces && num(event.faces.framesScanned) > 0)

  const ap = { ...status.aiport }
  ap.pairedCameras = (ap.pairedCameras ?? []).map((c) => {
    if (!c.deviceId || c.deviceId !== event.cameraId || speech) return c
    return {
      ...c,
      eventsEmitted: num(c.eventsEmitted) + (smart ? 1 : 0),
      audioEventsEmitted: num(c.audioEventsEmitted) + (audio ? 1 : 0),
      platesRecognized: num(c.platesRecognized) + plates,
      facesDetected: num(c.facesDetected) + facesDetected,
      packagesDetected: num(c.packagesDetected) + (kind === "package" ? 1 : 0),
    }
  })
  if (smart) ap.totalSmartEvents = num(ap.totalSmartEvents) + 1
  if (audio) ap.totalAudioEvents = num(ap.totalAudioEvents) + 1
  if (kind === "package") ap.totalPackages = num(ap.totalPackages) + 1
  if (plates) ap.totalPlates = num(ap.totalPlates) + plates
  if (facesDetected) ap.totalFaces = num(ap.totalFaces) + facesDetected

  const next: KeystoneStatus = { ...status, aiport: ap }
  if (kind === "" || kind === "caption") {
    next.worker = { ...status.worker, completed: num(status.worker?.completed) + 1 }
  }
  if (speech) {
    const done = num(status.stt?.completed ?? status.stt?.transcriptions) + 1
    next.stt = { ...status.stt, completed: done, transcriptions: done, segments: num(status.stt?.segments) + num(event.sttSegments) }
  }
  if (plates) {
    next.lpr = { ...status.lpr, platesRecognized: num(status.lpr?.platesRecognized) + plates }
  }
  if (faceScan || faceMatches) {
    next.faces = {
      ...status.faces,
      eventsScanned: num(status.faces?.eventsScanned) + 1,
      facesMatched: num(status.faces?.facesMatched) + faceMatches,
    }
  }
  return next
}

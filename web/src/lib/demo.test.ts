import { describe, expect, it } from "vitest"

import demo from "@/test/fixtures/demo.json"
import { advanceDemo, applyDemoEvent, shiftTimestamps } from "@/lib/demo"
import type { KeystoneStatus } from "@/lib/types"

const status = demo.status as KeystoneStatus
const cams = () => status.aiport?.pairedCameras ?? []

describe("demo mode", () => {
  it("advances frames and relay bytes on streaming cameras only", () => {
    const idle: KeystoneStatus = {
      aiport: { pairedCameras: [{ deviceId: "x", fps: 20, framesAnalyzed: 5, channels: { video1: { connected: false, bytesSent: 9 } } }] },
    }
    expect(advanceDemo(idle, 3, 0)).toEqual(idle)

    const next = advanceDemo(status, 3, 42)
    const before = cams()
    const after = next.aiport?.pairedCameras ?? []
    after.forEach((cam, i) => {
      // 20 fps × 3 s × (0.3–0.6) → between 18 and 36 more frames.
      const df = (cam.framesAnalyzed ?? 0) - (before[i].framesAnalyzed ?? 0)
      expect(df).toBeGreaterThanOrEqual(Math.floor((before[i].fps ?? 0) * 3 * 0.3))
      expect(df).toBeLessThanOrEqual(Math.ceil((before[i].fps ?? 0) * 3 * 0.6))
      expect(cam.bytesSent).toBeGreaterThan(before[i].bytesSent ?? 0)
    })
    // Driveway East's idle video3 channel stays untouched.
    const idleChannel = after.find((c) => c.name === "Driveway East")?.channels?.video3
    expect(idleChannel).toEqual({ streamName: "cam02_low", connected: false, bytesSent: 0 })
    // The input is never mutated.
    expect(cams()[0].framesAnalyzed).toBe(48_120)
  })

  it("advances the frames of reachable peers and stamps the poll time", () => {
    const peers = [
      { url: "http://192.0.2.21:8088", reachable: true, framesAnalyzed: 10, updatedAt: 0, cameras: [{ framesAnalyzed: 4 }, { framesAnalyzed: 6 }] },
      { url: "http://192.0.2.22:8088", reachable: false, framesAnalyzed: 0, updatedAt: 0, cameras: [] },
    ]
    const next = advanceDemo({ peers }, 3, 42)
    const [up, down] = next.peers ?? []
    expect(up.updatedAt).toBe(42_000)
    expect(up.framesAnalyzed).toBeGreaterThan(10)
    expect(up.framesAnalyzed).toBe((up.cameras ?? []).reduce((a, c) => a + (c.framesAnalyzed ?? 0), 0))
    expect(down).toEqual(peers[1])
  })

  it("counts arriving events in every total they move", () => {
    const caption = applyDemoEvent(status, { kind: "caption", cameraId: "021122334407" })
    expect(caption.worker?.completed).toBe(187)
    expect(caption.aiport?.totalSmartEvents).toBe(313)
    expect(caption.aiport?.pairedCameras?.find((c) => c.deviceId === "021122334407")?.eventsEmitted).toBe(14)

    const audio = applyDemoEvent(status, { kind: "audio", cameraId: "021122334406" })
    expect(audio.aiport?.totalAudioEvents).toBe(25)
    expect(audio.aiport?.totalSmartEvents).toBe(312)
    expect(audio.aiport?.pairedCameras?.find((c) => c.deviceId === "021122334406")?.audioEventsEmitted).toBe(3)

    const pkg = applyDemoEvent(status, { kind: "package", cameraId: "021122334401" })
    expect(pkg.aiport?.totalPackages).toBe(9)
    expect(pkg.aiport?.pairedCameras?.find((c) => c.deviceId === "021122334401")?.packagesDetected).toBe(7)

    // Speech is a transcript, not a smart detection.
    const speech = applyDemoEvent(status, { kind: "stt", cameraId: "021122334401", sttSegments: 2 })
    expect(speech.stt).toMatchObject({ completed: 23, transcriptions: 23, segments: 50 })
    expect(speech.aiport?.totalSmartEvents).toBe(312)
    expect(speech.worker?.completed).toBe(186)
    expect(speech.aiport?.pairedCameras).toEqual(cams())

    const plate = applyDemoEvent(status, {
      kind: "caption",
      cameraId: "021122334405",
      identities: [{ name: "Sam's hatchback", source: "lpr", plate: "5DEF789" }],
      plates: { plates: [{ plate: "5DEF789", confidence: 0.96 }] },
    })
    expect(plate.aiport?.totalPlates).toBe(15)
    expect(plate.lpr?.platesRecognized).toBe(35)
    expect(plate.aiport?.pairedCameras?.find((c) => c.deviceId === "021122334405")?.platesRecognized).toBe(5)
    expect(plate.faces?.facesMatched).toBe(47)

    const face = applyDemoEvent(status, {
      kind: "caption",
      cameraId: "021122334401",
      identities: [{ name: "Alex", source: "face", similarity: 0.77 }],
      faces: { framesScanned: 4, detections: 2, qualityFaces: 2 },
    })
    // Two quality faces, one of them named: AI Port totals count both, matches count one.
    expect(face.faces).toMatchObject({ eventsScanned: 129, facesMatched: 48 })
    expect(face.aiport?.totalFaces).toBe(21)
    expect(face.aiport?.pairedCameras?.find((c) => c.deviceId === "021122334401")?.facesDetected).toBe(11)

    // A named identity without a scan summary still counts as at least one detected face.
    const named = applyDemoEvent(status, { kind: "caption", cameraId: "021122334401", identities: [{ name: "Alex", source: "face" }] })
    expect(named.aiport?.totalFaces).toBe(20)
  })

  it("keeps every counter consistent after the whole demo queue arrives", () => {
    const queue = [
      { kind: "caption", cameraId: "021122334407" },
      { kind: "stt", cameraId: "021122334401", sttSegments: 2 },
      { kind: "package", cameraId: "021122334401" },
      { kind: "caption", cameraId: "021122334405", plates: [{ plate: "5DEF789", confidence: 0.96 }] },
      { kind: "audio", cameraId: "021122334406" },
      { kind: "caption", cameraId: "021122334401", identities: [{ name: "Alex", source: "face" }] },
    ]
    const end = queue.reduce((s, e) => applyDemoEvent(s, e), status)
    const camSum = (key: "eventsEmitted" | "audioEventsEmitted") =>
      (end.aiport?.pairedCameras ?? []).reduce((a, c) => a + (c[key] ?? 0), 0) -
      cams().reduce((a, c) => a + (c[key] ?? 0), 0)
    expect((end.aiport?.totalSmartEvents ?? 0) - 312).toBe(camSum("eventsEmitted"))
    expect((end.aiport?.totalAudioEvents ?? 0) - 24).toBe(camSum("audioEventsEmitted"))
  })

  it("re-dates sample events while keeping their spacing", () => {
    const shifted = shiftTimestamps([{ timestamp: 1000 }, { timestamp: 4000 }, {}], 10_000)
    expect(shifted).toEqual([{ timestamp: 11_000 }, { timestamp: 14_000 }, {}])
  })
})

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

  it("counts arriving events in the matching totals", () => {
    const caption = applyDemoEvent(status, { kind: "caption", cameraId: "021122334407" })
    expect(caption.worker?.completed).toBe(187)
    expect(caption.aiport?.totalSmartEvents).toBe(313)
    expect(caption.aiport?.pairedCameras?.find((c) => c.deviceId === "021122334407")?.eventsEmitted).toBe(14)

    const audio = applyDemoEvent(status, { kind: "audio", cameraId: "021122334406" })
    expect(audio.aiport?.totalAudioEvents).toBe(25)
    expect(audio.aiport?.pairedCameras?.find((c) => c.deviceId === "021122334406")?.audioEventsEmitted).toBe(3)

    expect(applyDemoEvent(status, { kind: "package" }).aiport?.totalPackages).toBe(9)
  })

  it("re-dates sample events while keeping their spacing", () => {
    const shifted = shiftTimestamps([{ timestamp: 1000 }, { timestamp: 4000 }, {}], 10_000)
    expect(shifted).toEqual([{ timestamp: 11_000 }, { timestamp: 14_000 }, {}])
  })
})

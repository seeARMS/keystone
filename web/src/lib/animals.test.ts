import { expect, it, vi } from "vitest"

import { animalApi, refreshAnimals, animalCameras, displayScore, parseScore, outcome, reviewedCounts, reviewSearch, type Detection } from "./animals"

it.each(["/", "/api/hassio_ingress/session/"])("resolves animal requests under %s", (prefix) => {
  const dashboard = new URL(prefix, "https://dashboard.example")
  for (const suffix of ["", "/refs/ref", "/detections/miss", "/pet/photo"]) {
    expect(new URL(animalApi + suffix, dashboard).pathname).toBe(prefix + "api/animals" + suffix)
  }
})

it("distinguishes known misses, swaps, and rejection of foreign animals", () => {
  expect(outcome({ identity: "unknown", review: "one" })).toBe("missed")
  expect(outcome({ identity: "one", review: "two" })).toBe("wrong")
  expect(outcome({ identity: "unknown", review: "foreign" })).toBe("rejected")
  expect(outcome({ identity: "one", review: "foreign" })).toBe("accepted")
})

it("counts distinct reviewed events and leaves uncertainty out of success totals", () => {
  const rows = ["one", "one", null, "unsure", "invalid"].map(
    (review) => ({ identity: "one", review, eventId: "event" }) as Detection,
  )
  expect(reviewedCounts(rows).slice(0, 2)).toEqual([
    { label: "Reviewed", count: 4, events: 1 },
    { label: "Correct ID", count: 2, events: 1 },
  ])
})

it("uses camera metadata without replacing names with IDs", () => {
  const names = animalCameras(
    { first: "Porch" },
    [{ id: "second", name: "Yard" }],
    [
      { cameraId: "first", cameraName: "first" },
      { cameraId: "third", cameraName: "Door" },
    ],
  )
  expect(names).toEqual({ first: "Porch", second: "Yard", third: "Door" })
})
it("scales edits once, retaining unchanged values at full precision", () => {
  const precise = 0.361234567890123
  expect(displayScore(precise)).toBe("36.1")
  expect(displayScore(null)).toBe("—")
  expect(parseScore("min_similarity", "36.1", precise)).toBe(precise)
  expect(parseScore("min_margin", "4.5", null)).toBe(0.045)
  expect(parseScore("min_margin", "200", null)).toBe(2)
  expect(parseScore("min_similarity", "-100", null)).toBe(-1)
  for (const s of ["", "NaN", "Infinity", "100.1", "-100.1", "1.11"])
    expect(() => parseScore("min_similarity", s, null)).toThrow()
  expect(() => parseScore("min_margin", "-0.1", null)).toThrow()
})

it("requests only totals when closed and preserves the filtered review cursor on refresh", () => {
  expect(reviewSearch(null)).toBe("")
  const query = { filter: "wrong", animal: "cat & dog", cursors: ["100:52", "99:25"] }
  const path = animalApi + reviewSearch(query, 77)
  const url = new URL(path, "https://dashboard.example/api/hassio_ingress/session/")
  expect(url.pathname).toBe("/api/hassio_ingress/session/api/animals")
  expect(Object.fromEntries(url.searchParams)).toEqual({
    review: "wrong", animal: "cat & dog", anchor: "77", before: "99:25",
  })
  expect(reviewSearch({ filter: "all", animal: "", cursors: [] })).toBe("?review=all")
})

it("skips a three-second tick during a slow refresh and recovers after failure", async () => {
  vi.useFakeTimers()
  try {
    const load = vi.fn(async () => {})
      .mockImplementationOnce(() => new Promise<void>((resolve) => setTimeout(resolve, 4000)))
      .mockRejectedValueOnce(new Error("offline"))
    const pending = { current: null }
    const refresh = () => refreshAnimals(pending, load)
    const first = refresh()
    await vi.advanceTimersByTimeAsync(3000)
    await refresh()
    expect(load).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(3000)
    await first
    await expect(refresh()).rejects.toThrow("offline")
    await vi.advanceTimersByTimeAsync(3000)
    await refresh()
    expect(load).toHaveBeenCalledTimes(3)
  } finally {
    vi.useRealTimers()
  }
})

it("lets navigation start a new GET without an old response unlocking it", async () => {
  const pending = { current: null }
  const old = refreshAnimals(pending, async () => {})
  let finish!: () => void
  const page = new Promise<void>((resolve) => { finish = resolve })
  const loadPage = vi.fn(() => page)
  const next = refreshAnimals(pending, loadPage)
  await old
  expect(loadPage).toHaveBeenCalledTimes(1)
  await refreshAnimals(pending, loadPage)
  expect(loadPage).toHaveBeenCalledTimes(1)
  finish()
  await next
})

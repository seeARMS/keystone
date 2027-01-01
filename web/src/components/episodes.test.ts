import { createElement } from "react"
import { renderToStaticMarkup } from "react-dom/server"
import { expect, it } from "vitest"

import { EpisodeCard } from "@/components/episodes"
import { fmtClock } from "@/lib/format"

const start = new Date(2026, 11, 18, 8, 24).getTime()
const episode = {
  id: "sample",
  startMs: start,
  endMs: start + 81000,
  durationMs: 81000,
  cameraCount: 2,
  description: "A courier arrives. A parcel is left.",
  events: [
    { eventId: "a", timestamp: start, cameraName: "Gate", description: "A courier arrives.", thumbnail: "https://example.com/image.jpg" },
    { eventId: "b #1", timestamp: start + 75000, cameraName: "Door", description: "A parcel is left.", thumbnail: "data:image/jpeg;base64,AAAA", clipAvailable: true },
  ],
}

it("shows the time range and combined captions even when collapsed", () => {
  const html = renderToStaticMarkup(createElement(EpisodeCard, { episode, expanded: false }))
  expect(html).toContain(episode.description)
  expect(html).toContain("1m 21s")
  expect(html).toContain(fmtClock(episode.startMs))
  expect(html).toContain(fmtClock(episode.endMs))
  expect(html).not.toContain("Play clip")
})

it("shows the ordered events and only safe thumbnails and available clips", () => {
  const html = renderToStaticMarkup(createElement(EpisodeCard, { episode, expanded: true }))
  const timeline = html.slice(html.indexOf("<ol"))
  expect(timeline).toContain("Gate")
  expect(timeline.indexOf("Gate")).toBeLessThan(timeline.indexOf("Door"))
  expect(timeline).toContain(fmtClock(episode.events[1].timestamp))
  expect(timeline).not.toContain("example.com")
  expect(timeline).toContain("data:image/jpeg;base64,AAAA")
  expect(timeline).toContain('href="api/events/b%20%231/clip.mp4"')
  expect(timeline).not.toContain("api/events/a/")
})

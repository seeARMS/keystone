import { useEffect, useState } from "react"
import { ArrowRight, ChevronDown, ChevronLeft, ChevronRight, Clock3, Play, Video } from "lucide-react"

import { EventMedia } from "@/components/activity"
import { SectionHead } from "@/components/services"
import { SoftBadge } from "@/components/status"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { toFeedItem } from "@/lib/derive"
import { dayKey, fmtClock, fmtDateTime, fmtDayLabel } from "@/lib/format"
import type { FeedEvent } from "@/lib/types"

interface Episode {
  id: string
  startMs: number
  endMs: number
  durationMs: number
  cameraCount: number
  description: string
  events: (FeedEvent & { eventId: string; timestamp: number; clipAvailable?: boolean })[]
}

interface EpisodePage {
  items: Episode[]
  nextCursor: string | null
}

function duration(ms: number) {
  const seconds = Math.round(ms / 1000)
  return seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`
}

export function EpisodeCard({ episode, expanded }: { episode: Episode; expanded: boolean }) {
  const { startMs, endMs, events } = episode
  const label = (ts: number) => dayKey(ts) === dayKey(startMs) ? fmtClock(ts) : fmtDateTime(ts)
  return (
    <Collapsible defaultOpen={expanded} className="overflow-hidden rounded-xl border bg-card">
      <CollapsibleTrigger className="group flex w-full items-start gap-3 p-4 text-left hover:bg-muted/50 sm:p-5">
        <div className="min-w-0 flex-1 space-y-2.5">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <span className="text-sm font-semibold tabular" title={fmtDateTime(startMs)}>
              {fmtClock(startMs)} – {label(endMs)}
            </span>
            <SoftBadge mono><Clock3 className="size-3" />{duration(episode.durationMs)}</SoftBadge>
            <span className="text-xs text-muted-foreground">{episode.cameraCount} cameras · {events.length} events</span>
          </div>
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm font-medium text-info">
            {events.map((event, index) => (
              <span className="inline-flex min-w-0 items-center gap-2" key={event.eventId}>
                {index > 0 && <ArrowRight className="size-3.5 shrink-0 text-muted-foreground" />}
                <span className="truncate">{event.cameraName}</span>
              </span>
            ))}
          </div>
          <p className="text-sm leading-relaxed wrap-anywhere text-foreground/85">{episode.description}</p>
        </div>
        <ChevronDown className="mt-0.5 size-4 shrink-0 text-muted-foreground group-aria-expanded:rotate-180" />
      </CollapsibleTrigger>
      <CollapsibleContent>
        <ol className="border-t bg-muted/25 px-4 py-1 sm:px-5">
          {events.map((event, index) => (
            <li key={event.eventId} className="group relative flex items-center gap-3 py-3 pl-5 sm:gap-4">
              <span aria-hidden className="absolute left-1 top-0 h-full w-px bg-border group-first:top-1/2 group-first:h-1/2 group-last:h-1/2" />
              <span aria-hidden className="absolute left-0 size-[9px] rounded-full border-2 border-card bg-info" />
              <EventMedia item={toFeedItem(event, undefined, index)} />
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span className="font-mono text-xs text-muted-foreground" title={fmtDateTime(event.timestamp)}>{label(event.timestamp)}</span>
                  <span className="text-sm font-medium wrap-anywhere">{event.cameraName}</span>
                  {event.clipAvailable && (
                    <Button size="xs" variant="outline" asChild>
                      <a href={`api/events/${encodeURIComponent(event.eventId)}/clip.mp4`} target="_blank" rel="noopener noreferrer">
                        <Play /> Play clip
                      </a>
                    </Button>
                  )}
                </div>
                <p className="text-sm wrap-anywhere text-muted-foreground">{event.description}</p>
              </div>
            </li>
          ))}
        </ol>
      </CollapsibleContent>
    </Collapsible>
  )
}

export function Episodes({ now, refreshAt, latest }: { now: number; refreshAt: number | null; latest?: number }) {
  const [cursors, setCursors] = useState<string[]>([])
  const cursor = cursors.at(-1)
  const [page, setPage] = useState<EpisodePage | null>(null)
  const [failed, setFailed] = useState(false)
  const [retry, setRetry] = useState(0)
  // Refresh on activity and periodically for clip expiry, only on the newest page.
  const refresh = cursor ? null : Math.floor((refreshAt ?? 0) / 30_000)
  const activity = cursor ? null : latest
  useEffect(() => {
    const controller = new AbortController()
    const url = cursor ? `api/episodes?cursor=${encodeURIComponent(cursor)}` : "api/episodes"
    async function load() {
      try {
        const response = await fetch(url, { signal: controller.signal, cache: "no-store" })
        if (!response.ok) throw new Error(String(response.status))
        const data = await response.json() as EpisodePage
        if (!controller.signal.aborted) {
          setPage(data)
          setFailed(false)
        }
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      }
    }
    void load()
    return () => controller.abort()
  }, [cursor, activity, refresh, retry])

  function navigate(next: string[]) {
    setCursors(next)
    setPage(null)
    setFailed(false)
    window.scrollTo(0, 0)
  }

  return (
    <section id="episodes" className="scroll-mt-20 pt-10">
      <SectionHead title="Episodes" meta="Last 30 days · Newest first" />
      <p className="mb-6 text-sm text-muted-foreground">
        These events may be related. Cross-camera matches do not confirm identity.
      </p>
      {failed ? (
        <div role="alert" className="flex items-center gap-3 text-sm text-warning">
          Couldn’t load episodes.
          <Button size="sm" variant="outline" onClick={() => setRetry(retry + 1)}>Retry</Button>
        </div>
      ) : !page ? (
        <p role="status" className="py-14 text-center text-sm text-muted-foreground">Loading episodes…</p>
      ) : page.items.length === 0 ? (
        <Empty className="border bg-card py-14">
          <EmptyHeader>
            <EmptyMedia variant="icon"><Video /></EmptyMedia>
            <EmptyTitle>No episodes yet</EmptyTitle>
            <EmptyDescription>Episodes appear when Keystone links events from two or more cameras.</EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : page.items.map((episode, index) => (
        <div key={episode.id} className="mb-3">
          {(!index || dayKey(page.items[index - 1].startMs) !== dayKey(episode.startMs)) && (
            <h3 className="mt-6 mb-3 text-sm font-medium">{fmtDayLabel(episode.startMs, now)}</h3>
          )}
          <EpisodeCard episode={episode} expanded={index === 0} />
        </div>
      ))}
      {(cursor || page?.nextCursor) && (
        <nav aria-label="Episode pages" className="mt-4 flex justify-end gap-2">
          <Button variant="outline" size="sm" disabled={!cursor} onClick={() => navigate(cursors.slice(0, -1))}>
            <ChevronLeft /> Newer episodes
          </Button>
          <Button variant="outline" size="sm" disabled={!page?.nextCursor} onClick={() => page?.nextCursor && navigate([...cursors, page.nextCursor])}>
            Older episodes <ChevronRight />
          </Button>
        </nav>
      )}
    </section>
  )
}

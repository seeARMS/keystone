import { useEffect, useMemo, useRef, useState } from "react"
import type { LucideIcon } from "lucide-react"
import { AudioLines, Captions, CornerDownRight, Package, RectangleHorizontal, ScanFace, Search, X } from "lucide-react"
import { cn } from "cn"

import { SectionHead } from "@/components/services"
import { SoftBadge } from "@/components/status"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group"
import { Kbd } from "@/components/ui/kbd"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import type { Category, FeedItem, KindTone } from "@/lib/derive"
import { audioChip, CATEGORIES, countCategories, itemKind, matchesSearch, uniquePlates } from "@/lib/derive"
import { dayKey, fmtClock, fmtDayLabel, fmtLatency, fmtRelative, num } from "@/lib/format"

export const KIND_META: Record<KindTone, { icon: LucideIcon; tile: string; text: string }> = {
  caption: { icon: Captions, tile: "bg-info-soft text-info", text: "text-info" },
  face: { icon: ScanFace, tile: "bg-violet-500/10 text-violet-600 dark:text-violet-400", text: "text-violet-600 dark:text-violet-400" },
  lpr: { icon: RectangleHorizontal, tile: "bg-warning-soft text-warning", text: "text-warning" },
  audio: { icon: AudioLines, tile: "bg-teal-500/10 text-teal-700 dark:text-teal-400", text: "text-teal-700 dark:text-teal-400" },
  package: { icon: Package, tile: "bg-orange-500/10 text-orange-700 dark:text-orange-400", text: "text-orange-700 dark:text-orange-400" },
}

/** Bold-foreground match highlighting (appea.rs), no yellow. */
export function Highlight({ text, query }: { text: string; query: string }) {
  const q = query.trim()
  if (!q) return <>{text}</>
  const lower = text.toLowerCase()
  const needle = q.toLowerCase()
  const parts: React.ReactNode[] = []
  let i = 0
  let hit = lower.indexOf(needle)
  while (hit !== -1) {
    if (hit > i) parts.push(text.slice(i, hit))
    parts.push(
      <mark key={hit} className="bg-transparent font-semibold text-foreground underline decoration-info/50 underline-offset-2">
        {text.slice(hit, hit + q.length)}
      </mark>,
    )
    i = hit + q.length
    hit = lower.indexOf(needle, i)
  }
  if (i < text.length) parts.push(text.slice(i))
  return <>{parts}</>
}

export function EventMedia({ item, size = "md" }: { item: FeedItem; size?: "md" | "lg" }) {
  const kind = itemKind(item)
  const meta = KIND_META[kind.tone]
  const Icon = meta.icon
  const cls = size === "lg" ? "size-24 rounded-lg" : "size-11 rounded-md"
  if (item.thumbnail) {
    return (
      <img
        src={item.thumbnail}
        alt=""
        loading="lazy"
        className={cn(cls, "shrink-0 border bg-muted object-cover")}
      />
    )
  }
  return (
    <div className={cn(cls, "grid shrink-0 place-items-center", meta.tile)} aria-hidden="true">
      <Icon className={size === "lg" ? "size-8" : "size-[18px]"} strokeWidth={1.75} />
    </div>
  )
}

export function PlateBadge({ plate, confidence }: { plate: string; confidence: number }) {
  return (
    <span
      className="inline-flex h-5 items-center gap-1 rounded-[4px] border border-foreground/25 bg-background px-1.5 font-mono text-[11px] font-semibold tracking-wider text-foreground uppercase"
      title={confidence > 0 ? `OCR confidence ${Math.round(confidence * 100)}%` : "License plate"}
    >
      {plate}
      {confidence > 0 && <span className="font-normal tracking-normal text-muted-foreground">{Math.round(confidence * 100)}%</span>}
    </span>
  )
}

export function IdentityBadges({ item }: { item: FeedItem }) {
  return (
    <>
      {(item.identities ?? []).map((id, i) => {
        const name = String(id?.name ?? "").trim()
        if (!name) return null
        const src = String(id?.source ?? "face").toLowerCase()
        if (src === "propagated") {
          return (
            <SoftBadge key={`${name}-${i}`} tone="info" title={id.fromCamera ? `Propagated from ${id.fromCamera}` : "Propagated identity"}>
              <CornerDownRight className="size-3" />
              {name}
            </SoftBadge>
          )
        }
        if (src === "lpr") {
          return (
            <SoftBadge key={`${name}-${i}`} tone="warn" title="Vehicle matched by license plate">
              {name}
            </SoftBadge>
          )
        }
        const sim = num(id?.similarity)
        return (
          <SoftBadge key={`${name}-${i}`} tone="ok" title={`Matched by ${src}${sim > 0 ? ` · ${Math.round(sim * 100)}% similarity` : ""}`}>
            {name}
          </SoftBadge>
        )
      })}
    </>
  )
}

function EventRow({
  item,
  query,
  now,
  fresh,
  onOpen,
}: {
  item: FeedItem
  query: string
  now: number
  fresh: boolean
  onOpen: () => void
}) {
  const kind = itemKind(item)
  const plates = uniquePlates(item)
  const audio = audioChip(item)
  const transcript = String(item.transcript ?? "").trim()
  const desc = String(item.description ?? "").trim()
  const tags = (Array.isArray(item.tags) ? item.tags : []).map(String).filter(Boolean)
  const rejected = Object.entries(item.faces?.rejectedReasons ?? {})
  const ts = num(item.timestamp)

  return (
    <li>
      <button
        type="button"
        onClick={onOpen}
        className={cn(
          "group grid w-full grid-cols-[auto_minmax(0,1fr)_auto] items-start gap-3.5 px-4 py-3 text-left transition-colors hover:bg-muted/60 focus-visible:bg-muted focus-visible:outline-none sm:gap-4",
          fresh && "animate-arrive",
        )}
      >
        <EventMedia item={item} />
        <div className="min-w-0 space-y-1">
          <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
            <span className={cn("text-xs font-medium", KIND_META[kind.tone].text)}>{kind.label}</span>
            <span className="truncate text-sm font-medium">
              <Highlight text={item.cameraName} query={query} />
            </span>
            {plates.map((p) => (
              <PlateBadge key={p.plate} {...p} />
            ))}
            <IdentityBadges item={item} />
            {audio && <SoftBadge tone="warn">{audio}</SoftBadge>}
          </div>
          {transcript ? (
            <p className="line-clamp-2 text-sm text-foreground/90 italic">
              “<Highlight text={transcript} query={query} />”
            </p>
          ) : (
            <p className={cn("line-clamp-2 text-sm", desc ? "text-foreground/90" : "text-muted-foreground")}>
              {desc ? <Highlight text={desc} query={query} /> : "No description"}
            </p>
          )}
          {(tags.length > 0 || rejected.length > 0) && (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
              {tags.length > 0 && (
                <span className="truncate">
                  {tags.slice(0, 8).map((t, i) => (
                    <span key={t}>
                      {i > 0 && <span className="px-1 text-muted-foreground/50">·</span>}
                      <Highlight text={t} query={query} />
                    </span>
                  ))}
                  {tags.length > 8 && <span className="pl-1 text-muted-foreground/70">+{tags.length - 8}</span>}
                </span>
              )}
              {rejected.length > 0 && (
                <span className="text-warning">
                  Face rejected: {rejected.map(([k, v]) => `${k} ×${num(v)}`).join(", ")}
                </span>
              )}
            </div>
          )}
        </div>
        <div className="flex flex-col items-end gap-0.5 pt-0.5 text-right">
          <span className="font-mono text-xs tabular">{fmtClock(ts)}</span>
          <span className="text-xs text-muted-foreground tabular">{fmtRelative(ts, now)}</span>
          {num(item.elapsedMs) > 0 && (
            <span className="font-mono text-[11px] text-muted-foreground/80 tabular" title="Processing time">
              {fmtLatency(item.elapsedMs)}
            </span>
          )}
        </div>
      </button>
    </li>
  )
}

export function Activity({
  feed,
  now,
  onOpen,
  live,
}: {
  feed: FeedItem[]
  now: number
  onOpen: (item: FeedItem) => void
  live: boolean
}) {
  const [filter, setFilter] = useState<"all" | Category>("all")
  const [query, setQuery] = useState("")
  const inputRef = useRef<HTMLInputElement>(null)
  const counts = useMemo(() => countCategories(feed), [feed])

  // Briefly highlight rows that arrived since the previous poll.
  const [prevFeed, setPrevFeed] = useState(feed)
  const [fresh, setFresh] = useState<Set<string>>(() => new Set())
  if (feed !== prevFeed) {
    const before = new Set(prevFeed.map((f) => f.key))
    setFresh(new Set(feed.filter((f) => !before.has(f.key)).map((f) => f.key)))
    setPrevFeed(feed)
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const typing = target?.closest("input, textarea, [contenteditable=true]")
      if (e.key === "/" && !typing && !e.metaKey && !e.ctrlKey) {
        e.preventDefault()
        inputRef.current?.focus()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  const filtered = feed.filter((item) => (filter === "all" || item.categories.includes(filter)) && matchesSearch(item, query))

  const groups: { key: string; label: string; items: FeedItem[] }[] = []
  for (const item of filtered) {
    const ts = num(item.timestamp)
    const key = ts > 0 ? dayKey(ts) : "unknown"
    let g = groups[groups.length - 1]
    if (!g || g.key !== key) {
      g = { key, label: ts > 0 ? fmtDayLabel(ts, now) : "Unknown time", items: [] }
      groups.push(g)
    }
    g.items.push(item)
  }

  const meta =
    filtered.length === feed.length
      ? `${feed.length} recent event${feed.length === 1 ? "" : "s"}`
      : `${filtered.length} of ${feed.length} events`

  return (
    <section id="activity" className="scroll-mt-28">
      <SectionHead title="Activity" meta={meta} />
      <div className="overflow-hidden rounded-lg border bg-card">
        <div className="flex flex-col gap-3 border-b p-3 md:flex-row md:items-center md:justify-between">
          <div className="-mx-3 overflow-x-auto px-3 md:mx-0 md:px-0">
            <ToggleGroup
              type="single"
              variant="outline"
              size="sm"
              value={filter}
              onValueChange={(v) => v && setFilter(v as "all" | Category)}
              aria-label="Filter events"
            >
              {CATEGORIES.map((c) => (
                <ToggleGroupItem key={c.key} value={c.key} className="gap-1.5 px-2.5 text-[13px]">
                  {c.label}
                  <span className="font-mono text-[11px] text-muted-foreground tabular">{counts[c.key]}</span>
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
          </div>
          <InputGroup className="h-8 md:w-72">
            <InputGroupAddon>
              <Search className="size-3.5" />
            </InputGroupAddon>
            <InputGroupInput
              ref={inputRef}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setQuery("")
                  e.currentTarget.blur()
                }
              }}
              id="activity-search"
              name="q"
              autoComplete="off"
              placeholder="Search cameras, captions, plates…"
              aria-label="Search events"
              type="search"
            />
            <InputGroupAddon align="inline-end">
              {query ? (
                <InputGroupButton size="icon-xs" aria-label="Clear search" onClick={() => setQuery("")}>
                  <X />
                </InputGroupButton>
              ) : (
                <Kbd>/</Kbd>
              )}
            </InputGroupAddon>
          </InputGroup>
        </div>

        {filtered.length === 0 ? (
          <Empty className="rounded-none py-14">
            <EmptyHeader>
              <EmptyMedia variant="icon">
                <Captions strokeWidth={1.75} />
              </EmptyMedia>
              <EmptyTitle>{feed.length ? "No matching events" : "No events yet"}</EmptyTitle>
              <EmptyDescription>
                {feed.length
                  ? "Try another filter or search term."
                  : live
                    ? "Captions, faces, plates and audio events appear here as Protect sends them. Trigger a detection or wait for AI Port activity."
                    : "This snapshot has no recorded events."}
              </EmptyDescription>
            </EmptyHeader>
          </Empty>
        ) : (
          <div>
            {groups.map((g) => (
              <div key={g.key}>
                <p className="sticky top-14 z-10 border-b bg-card/95 px-4 py-1.5 text-[11.5px] font-medium text-muted-foreground backdrop-blur">
                  {g.label}
                </p>
                <ul className="divide-y">
                  {g.items.map((item) => (
                    <EventRow
                      key={item.key}
                      item={item}
                      query={query}
                      now={now}
                      fresh={fresh.has(item.key)}
                      onOpen={() => onOpen(item)}
                    />
                  ))}
                </ul>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  )
}

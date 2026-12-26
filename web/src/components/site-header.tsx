import { useEffect, useState } from "react"
import { AlertTriangle, Cpu, Monitor, Moon, Pause, Play, RefreshCw, Sun } from "lucide-react"
import { cn } from "cn"

import { SoftBadge, StatusDot } from "@/components/status"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Separator } from "@/components/ui/separator"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { Connection } from "@/hooks/use-keystone-data"
import { POLL_INTERVAL_MS } from "@/hooks/use-keystone-data"
import type { ThemePreference } from "@/hooks/use-theme"
import type { AccelView } from "@/lib/derive"
import { fmtClock } from "@/lib/format"

/**
 * Keystone's mark: an archway of three stones, the blue one at the crown the
 * keystone that holds it. Same artwork as the project site (keystone.armstr.ng,
 * Mark.astro and favicon.svg); tile and stones swap in dark mode.
 */
export function KeystoneMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={cn("size-6 shrink-0", className)} aria-hidden="true">
      <rect width="24" height="24" rx="6" className="fill-foreground" />
      <g transform="translate(0 0.2)">
        <path d="M4 18.6L4 15.2A8 8 0 0 1 8.37 8.07L10.18 11.64A4 4 0 0 0 8 15.2L8 18.6Z" className="fill-background" />
        <path d="M9.53 7.59A8 8 0 0 1 14.47 7.59L13.24 11.4A4 4 0 0 0 10.76 11.4Z" className="fill-mark-key" />
        <path d="M15.63 8.07A8 8 0 0 1 20 15.2L20 18.6L16 18.6L16 15.2A4 4 0 0 0 13.82 11.64Z" className="fill-background" />
      </g>
    </svg>
  )
}

const CONNECTION_COPY: Record<Connection, { label: string; tone: "ok" | "warn" | "off" | "info" }> = {
  live: { label: "Live", tone: "ok" },
  demo: { label: "Demo", tone: "info" },
  connecting: { label: "Connecting", tone: "info" },
  reconnecting: { label: "Reconnecting", tone: "warn" },
  paused: { label: "Paused", tone: "off" },
  snapshot: { label: "Snapshot", tone: "off" },
}

function LiveToggle({
  connection,
  live,
  setLive,
  lastUpdated,
}: {
  connection: Connection
  live: boolean
  setLive: (v: boolean) => void
  lastUpdated: number | null
}) {
  const copy = CONNECTION_COPY[connection]
  if (connection === "snapshot") {
    return (
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="inline-flex h-7 items-center gap-2 rounded-md border px-2.5 text-xs font-medium text-muted-foreground">
            <StatusDot tone="off" />
            Snapshot
          </span>
        </TooltipTrigger>
        <TooltipContent>Static export. Open the served dashboard for live data.</TooltipContent>
      </Tooltip>
    )
  }
  const secs = Math.round(POLL_INTERVAL_MS / 1000)
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          variant="outline"
          size="sm"
          onClick={() => setLive(!live)}
          aria-pressed={live}
          className="gap-2 font-medium tabular"
        >
          <StatusDot tone={copy.tone} pulse={connection === "live" || connection === "demo"} />
          {copy.label}
          {live ? (
            <Pause className="size-3 text-muted-foreground" />
          ) : (
            <Play className="size-3 text-muted-foreground" />
          )}
        </Button>
      </TooltipTrigger>
      <TooltipContent>
        {connection === "demo"
          ? "Sample data, animated in your browser · click to pause"
          : live
            ? `Refreshing every ${secs}s · click to pause`
            : "Paused · click to resume"}
        {lastUpdated && connection !== "demo" ? ` · updated ${fmtClock(lastUpdated)}` : ""}
      </TooltipContent>
    </Tooltip>
  )
}

function AccelerationPopover({ accel }: { accel: AccelView }) {
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button
          variant="ghost"
          size="sm"
          className={cn(
            "gap-1.5 font-mono text-xs font-normal",
            accel.warning ? "text-warning" : accel.hardware ? "text-info" : "text-muted-foreground",
          )}
        >
          {accel.warning ? (
            <AlertTriangle className="size-3.5" strokeWidth={1.75} />
          ) : (
            <Cpu className="size-3.5" strokeWidth={1.75} />
          )}
          <span className="sr-only lg:not-sr-only">{accel.label}</span>
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="max-h-[var(--radix-popover-content-available-height)] w-80 overflow-y-auto p-0">
        <div className="flex items-start justify-between gap-3 border-b px-4 py-3">
          <div>
            <p className="text-sm font-medium tracking-tight">Inference acceleration</p>
            <p className="font-mono text-xs text-muted-foreground">{accel.detail}</p>
          </div>
          {accel.precision && <SoftBadge mono>{accel.precision}</SoftBadge>}
        </div>
        {(accel.warning || accel.note) && (
          <p
            className={cn(
              "mx-3 mt-3 rounded-md px-2.5 py-2 text-xs leading-relaxed",
              accel.warning ? "bg-warning-soft text-warning" : "bg-muted text-muted-foreground",
            )}
          >
            {accel.warning ?? accel.note}
          </p>
        )}
        {(accel.devices.length > 0 || accel.videoDecode) && (
          <dl className="space-y-2 border-b px-4 py-3 text-xs">
            {accel.devices.length > 0 && (
              <div>
                <dt className="font-medium">Detected hardware</dt>
                <dd className="text-muted-foreground">{accel.devices.join(", ")}</dd>
              </div>
            )}
            {accel.videoDecode && (
              <div>
                <dt className="font-medium">Video decode</dt>
                <dd className="text-muted-foreground">{accel.videoDecode}</dd>
              </div>
            )}
          </dl>
        )}
        {accel.models.length ? (
          <ul className="p-1.5">
            {accel.models.map((m) => (
              <li
                key={m.key}
                className="flex items-center justify-between gap-3 rounded-md px-2.5 py-1.5 text-sm hover:bg-muted"
              >
                <span className={cn(!m.loaded && "text-muted-foreground")}>{m.label}</span>
                <SoftBadge mono tone={!m.loaded ? "off" : m.hardware ? "info" : "neutral"}>
                  {m.provider}
                </SoftBadge>
              </li>
            ))}
          </ul>
        ) : (
          <p className="px-4 py-3 text-sm text-muted-foreground">
            This runtime doesn’t report per-model execution providers.
          </p>
        )}
        {accel.fallbacks.length > 0 && (
          <ul aria-label="CPU fallbacks" className="space-y-2 border-t px-4 py-3 text-xs">
            {accel.fallbacks.map(({ model, requestedProvider, reason }) => (
              <li key={model} className="break-words">
                <p className="font-medium">{model} <SoftBadge tone="warn">CPU fallback</SoftBadge></p>
                <p className="mt-1 text-muted-foreground">{requestedProvider}. {reason}</p>
              </li>
            ))}
          </ul>
        )}
        {!!accel.diagnostics?.length && (
          <ul aria-label="Acceleration diagnostics" className="space-y-2 border-t px-4 py-3 text-xs leading-relaxed text-warning">
            {accel.diagnostics.map((hint) => <li key={hint}>{hint}</li>)}
          </ul>
        )}
      </PopoverContent>
    </Popover>
  )
}

function ThemeMenu({
  preference,
  setPreference,
}: {
  preference: ThemePreference
  setPreference: (p: ThemePreference) => void
}) {
  const Icon = preference === "dark" ? Moon : preference === "light" ? Sun : Monitor
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" size="icon-sm" aria-label="Theme">
          <Icon className="size-4" strokeWidth={1.75} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-40">
        <DropdownMenuLabel>Appearance</DropdownMenuLabel>
        <DropdownMenuSeparator />
        <DropdownMenuRadioGroup value={preference} onValueChange={(v) => setPreference(v as ThemePreference)}>
          <DropdownMenuRadioItem value="system">
            <Monitor strokeWidth={1.75} /> System
          </DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="light">
            <Sun strokeWidth={1.75} /> Light
          </DropdownMenuRadioItem>
          <DropdownMenuRadioItem value="dark">
            <Moon strokeWidth={1.75} /> Dark
          </DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

export interface NavSection {
  id: string
  label: string
  tone?: "ok" | "info" | "warn" | "error" | "off"
  count?: number
  current?: boolean
}

function useActiveSection(ids: string[]): string | null {
  const [active, setActive] = useState<string | null>(null)
  const key = ids.join("|")
  useEffect(() => {
    const els = key
      .split("|")
      .map((id) => document.getElementById(id))
      .filter((el): el is HTMLElement => Boolean(el))
    if (!els.length || !("IntersectionObserver" in window)) return
    const visible = new Map<string, number>()
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) visible.set(e.target.id, e.isIntersecting ? e.intersectionRatio : 0)
        let best: string | null = null
        let bestRatio = 0
        for (const el of els) {
          const r = visible.get(el.id) ?? 0
          if (r > bestRatio) {
            best = el.id
            bestRatio = r
          }
        }
        setActive(best)
      },
      { rootMargin: "-96px 0px -45% 0px", threshold: [0, 0.1, 0.25, 0.5] },
    )
    els.forEach((el) => io.observe(el))
    return () => io.disconnect()
  }, [key])
  return active
}

function SectionNav({ sections }: { sections: NavSection[] }) {
  const tab = sections.find((s) => s.current)
  const visible = useActiveSection(tab ? [] : sections.map((s) => s.id))
  const active = tab?.id ?? visible
  return (
    <nav aria-label="Sections" className="flex h-full items-stretch lg:ml-4">
      {sections.map((s) => (
        <a
          key={s.id}
          href={`#${s.id}`}
          aria-current={active === s.id ? "location" : undefined}
          className={cn(
            s.id === "episodes" ? "flex" : "hidden md:flex",
            "relative items-center gap-1.5 px-2 lg:px-3 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground",
            "after:absolute after:inset-x-3 after:bottom-[-1px] after:h-0.5 after:rounded-t after:bg-foreground after:opacity-0 after:transition-opacity",
            active === s.id && "text-foreground after:opacity-100",
          )}
        >
          {s.label}
          {s.tone && s.tone !== "ok" && <StatusDot tone={s.tone} />}
          {s.count != null && s.count > 0 && (
            <span className="font-mono text-[11px] text-muted-foreground tabular">{s.count}</span>
          )}
        </a>
      ))}
    </nav>
  )
}

export function SiteHeader({
  appName,
  version,
  accel,
  connection,
  live,
  setLive,
  lastUpdated,
  refresh,
  theme,
  setTheme,
  sections,
}: {
  appName: string
  version: string
  accel: AccelView
  connection: Connection
  live: boolean
  setLive: (v: boolean) => void
  lastUpdated: number | null
  refresh: () => void
  theme: ThemePreference
  setTheme: (p: ThemePreference) => void
  sections: NavSection[]
}) {
  return (
    <header className="sticky top-0 z-40 border-b bg-background/85 backdrop-blur-md backdrop-saturate-150">
      <div className="mx-auto flex h-14 max-w-[1200px] items-center gap-3 px-4 sm:px-6">
        <a href="#top" className="flex items-center gap-2.5 rounded-md outline-offset-4">
          <KeystoneMark />
          <span className="text-[15px] font-semibold tracking-[-0.03em]">{appName}</span>
        </a>
        <SoftBadge mono className="hidden lg:inline-flex">
          v{version}
        </SoftBadge>
        <SectionNav sections={sections} />
        <div className="ml-auto flex items-center gap-1.5">
          <div className="hidden md:block">
            <AccelerationPopover accel={accel} />
          </div>
          <Separator orientation="vertical" className="mx-1 hidden h-5 md:block" />
          {connection === "reconnecting" && (
            <Button variant="ghost" size="icon-sm" onClick={refresh} aria-label="Retry now">
              <RefreshCw className="size-3.5" />
            </Button>
          )}
          <LiveToggle connection={connection} live={live} setLive={setLive} lastUpdated={lastUpdated} />
          <ThemeMenu preference={theme} setPreference={setTheme} />
        </div>
      </div>
    </header>
  )
}

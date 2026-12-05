import type * as React from "react"
import { useState } from "react"
import { AlertTriangle, Check, CheckCircle2, ChevronRight, Copy, Cpu, XCircle } from "lucide-react"
import { cn } from "cn"

import { Sparkline } from "@/components/sparkline"
import { StatusBadge, toneText } from "@/components/status"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { Scope } from "@/hooks/use-scope"
import type { Sample } from "@/hooks/use-keystone-data"
import type { AccelView, CameraView, InstanceView, HealthView, ServiceView } from "@/lib/derive"
import { cameraTotals, instanceTotals, captionFailureStreak, JOB_FAILING_AFTER, overviewSummary } from "@/lib/derive"
import { fmtInt, fmtLatency, fmtRelative, fmtShortDateTime, num } from "@/lib/format"
import type { KeystoneStatus } from "@/lib/types"

function CopyChip({ label, value }: { label: string; value: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1400)
    } catch {
      // Clipboard needs a secure context; plain-HTTP LAN access may refuse it.
    }
  }
  return (
    <Tooltip open={copied || undefined}>
      <TooltipTrigger asChild>
        <button
          type="button"
          onClick={copy}
          className="group inline-flex h-7 items-center gap-2 rounded-md border bg-card px-2.5 text-xs transition-colors hover:border-border-strong"
        >
          <span className="text-muted-foreground">{label}</span>
          <span className="font-mono text-foreground">{value}</span>
          {copied ? (
            <Check className="size-3 text-success" />
          ) : (
            <Copy className="size-3 text-muted-foreground/60 transition-colors group-hover:text-muted-foreground" />
          )}
        </button>
      </TooltipTrigger>
      <TooltipContent>{copied ? "Copied" : `Copy ${label}`}</TooltipContent>
    </Tooltip>
  )
}

const HEALTH_ICON = { ok: CheckCircle2, info: CheckCircle2, warn: AlertTriangle, error: XCircle, off: CheckCircle2 }

export function Overview({
  status,
  health,
  cameras,
  aiPorts,
  scope,
  onScope,
  history,
  lastUpdated,
  generatedAt,
  demo,
  accel,
  now,
  onOpenService,
}: {
  status: KeystoneStatus
  health: HealthView
  cameras: CameraView[]
  /** Instances the tiles count; empty for this instance alone. */
  aiPorts: InstanceView[]
  /** Set when there are other instances to filter by. */
  scope: Scope | null
  onScope: (next: Scope) => void
  history: Sample[]
  lastUpdated: number | null
  generatedAt: number | null
  demo: boolean
  accel: AccelView
  now: number
  onOpenService: (s: ServiceView) => void
}) {
  const ctrl = status.control ?? {}
  const protect = (ctrl.protectVersion ?? "").trim()
  const HealthIcon = HEALTH_ICON[health.tone]
  const overview = overviewSummary(status)

  const summary: string[] = [overview.adoption]
  if (protect) summary.push(`Protect ${protect}`)
  summary.push(health.detail)
  if (demo) summary.push("sample data")
  else if (generatedAt) summary.push(`snapshot from ${fmtShortDateTime(generatedAt)}`)
  else if (lastUpdated) summary.push(`updated ${fmtRelative(lastUpdated, now)}`)

  const ids: { label: string; value: string }[] = []
  if (status.mac) ids.push({ label: "MAC", value: status.mac })
  if (status.advertiseIp) ids.push({ label: "IP", value: status.advertiseIp })
  if (status.controllerHost) ids.push({ label: "Controller", value: status.controllerHost })

  return (
    <section id="top" className="scroll-mt-20 pt-10 pb-2 sm:pt-14">
      <p className="text-[13px] font-medium text-muted-foreground">{overview.subtitle}</p>
      <h1 className="mt-2 flex items-center gap-3 text-3xl font-semibold tracking-[-0.045em] text-balance sm:text-[40px] sm:leading-[1.1]">
        <HealthIcon className={cn("size-7 shrink-0 sm:size-8", toneText[health.tone])} strokeWidth={2} />
        {health.title}
      </h1>
      <p className="mt-3 max-w-[68ch] text-base text-muted-foreground">{summary.join(" · ")}</p>

      {health.attention.length > 0 && (
        <div className="mt-4 flex flex-wrap gap-2">
          {health.attention.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => onOpenService(s)}
              className="group inline-flex h-7 items-center gap-2 rounded-md border bg-card pr-1.5 pl-2 text-xs transition-colors hover:border-border-strong"
            >
              <StatusBadge tone={s.tone} className="-ml-1 h-5">
                {s.state}
              </StatusBadge>
              <span className="font-medium">{s.title}</span>
              <ChevronRight className="size-3.5 text-muted-foreground transition-transform group-hover:translate-x-0.5" />
            </button>
          ))}
        </div>
      )}

      {ids.length > 0 && (
        <div className="mt-5 flex flex-wrap gap-2">
          {ids.map((i) => (
            <CopyChip key={i.label} {...i} />
          ))}
          <span
            className={cn(
              "inline-flex h-7 items-center gap-1.5 rounded-md border bg-card px-2.5 font-mono text-xs md:hidden",
              accel.warning ? "text-warning" : accel.hardware ? "text-info" : "text-muted-foreground",
            )}
          >
            <Cpu className="size-3.5" strokeWidth={1.75} />
            {accel.label}
          </span>
          {accel.warning && (
            // The header popover that explains this is hidden on small screens.
            <p className="w-full rounded-md bg-warning-soft px-2.5 py-2 text-xs leading-relaxed text-warning md:hidden">
              {accel.warning}
            </p>
          )}
        </div>
      )}

      {scope && (
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          value={scope}
          onValueChange={(v) => v && onScope(v as Scope)}
          aria-label="Show instances"
          className="mt-8"
        >
          <ToggleGroupItem value="all" className="px-2.5 text-[13px]">All instances</ToggleGroupItem>
          <ToggleGroupItem value="this" className="px-2.5 text-[13px]">This instance</ToggleGroupItem>
        </ToggleGroup>
      )}

      <StatTiles status={status} cameras={cameras} aiPorts={aiPorts} scoped={Boolean(scope)} history={history} snapshot={Boolean(generatedAt)} />
    </section>
  )
}

function Tile({
  label,
  value,
  unit,
  sub,
  children,
  tone,
}: {
  label: string
  value: string
  unit?: string
  sub?: React.ReactNode
  children?: React.ReactNode
  tone?: "error" | "warn"
}) {
  return (
    <div className="flex min-h-[116px] flex-col rounded-lg border bg-card px-5 pt-4 pb-4">
      <p className="text-[13px] font-medium text-muted-foreground">{label}</p>
      <p className="mt-2.5 flex items-baseline gap-1.5 truncate">
        <span className="text-xl font-medium tracking-[-0.025em] tabular">{value}</span>
        {unit && <span className="text-sm text-muted-foreground">{unit}</span>}
      </p>
      {children}
      {sub && (
        <p className={cn("mt-auto pt-1 text-[13px] text-muted-foreground tabular", tone && toneText[tone])}>{sub}</p>
      )}
    </div>
  )
}

function rate(history: Sample[], key: "frames" | "events" | "captions"): number[] {
  const out: number[] = []
  for (let i = 1; i < history.length; i++) {
    const dt = (history[i].t - history[i - 1].t) / 1000
    const dv = history[i][key] - history[i - 1][key]
    out.push(dt > 0 && dv >= 0 ? dv / dt : 0)
  }
  return out
}

function StatTiles({
  status,
  cameras,
  aiPorts,
  scoped,
  history,
  snapshot,
}: {
  scoped: boolean
  status: KeystoneStatus
  cameras: CameraView[]
  aiPorts: InstanceView[]
  history: Sample[]
  snapshot: boolean
}) {
  const totals = cameraTotals(cameras)
  const fps = rate(history, "frames")
  const currentFps = fps.length ? fps[fps.length - 1] : null
  const wrk = status.worker ?? {}
  const done = num(wrk.completed)
  const failed = num(wrk.failed)
  const ap = status.aiport ?? {}
  // With other AI Ports, the cameras tile counts them all; the frames tile stays local.
  const all = instanceTotals(aiPorts)
  const others = `${all.others} other AI Port${all.others === 1 ? "" : "s"}`
  const here = all.others ? "This instance · " : ""

  return (
    <div className={cn("grid grid-cols-2 gap-3 sm:gap-4 lg:grid-cols-4", scoped ? "mt-4" : "mt-8")}>
      <Tile
        label="Cameras"
        value={fmtInt(all.others ? all.cameras : totals.count)}
        unit={all.others || totals.count ? "paired" : undefined}
        sub={
          all.others
            ? ap.enabled ? `${fmtInt(totals.count)} on this AI Port · ${others}` : `On ${others}`
            : totals.count ? `${totals.streaming} streaming · ${totals.bytesLabel} relayed` : "No AI Port cameras yet"
        }
      />
      <Tile
        label="Frames analyzed"
        value={currentFps != null ? currentFps.toFixed(1) : fmtInt(totals.frames)}
        unit={currentFps != null ? "fps" : undefined}
        sub={
          here +
          (currentFps != null
            ? `${fmtInt(totals.frames)} total`
            : snapshot || !totals.count
              ? `Across ${totals.count} camera${totals.count === 1 ? "" : "s"}`
              : "Live rate appears after a few seconds")
        }
      >
        {fps.length >= 2 && <Sparkline values={fps} className="mt-2" label="Frames analyzed per second" />}
      </Tile>
      <Tile
        label="Captions"
        value={fmtInt(done)}
        unit="done"
        tone={captionFailureStreak(wrk) >= JOB_FAILING_AFTER ? "error" : undefined}
        sub={`${fmtLatency(wrk.avgLatencyMs)} avg${failed ? ` · ${fmtInt(failed)} failed` : ""}`}
      />
      <Tile
        label="Smart detections since startup"
        value={fmtInt(ap.totalSmartEvents)}
        sub={`${fmtInt(ap.totalAudioEvents)} audio · ${fmtInt(ap.totalFaces)} faces · ${fmtInt(ap.totalPlates)} plates`}
      />
    </div>
  )
}

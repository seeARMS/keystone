import type * as React from "react"
import { cn } from "cn"

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { Chip, Tone } from "@/lib/derive"

export const toneText: Record<Tone | "neutral", string> = {
  ok: "text-success",
  info: "text-info",
  warn: "text-warning",
  error: "text-danger",
  off: "text-muted-foreground",
  neutral: "text-muted-foreground",
}

export const toneSoft: Record<Tone | "neutral", string> = {
  ok: "bg-success-soft text-success",
  info: "bg-info-soft text-info",
  warn: "bg-warning-soft text-warning",
  error: "bg-danger-soft text-danger",
  off: "bg-muted text-muted-foreground",
  neutral: "bg-muted text-muted-foreground shadow-[inset_0_0_0_1px_var(--border)]",
}

export const toneDot: Record<Tone, string> = {
  ok: "bg-success",
  info: "bg-info",
  warn: "bg-warning",
  error: "bg-danger",
  off: "bg-muted-foreground/50",
}

export function StatusDot({
  tone,
  pulse = false,
  className,
}: {
  tone: Tone
  pulse?: boolean
  className?: string
}) {
  return (
    <span className={cn("relative inline-flex size-1.5 shrink-0", className)} aria-hidden="true">
      {pulse && (
        <span className={cn("absolute inset-0 rounded-full animate-ping-slow", toneDot[tone])} />
      )}
      <span className={cn("relative inline-flex size-full rounded-full", toneDot[tone])} />
    </span>
  )
}

/** Soft, fully-rounded status pill with a leading dot (heade.rs Badge). */
export function StatusBadge({
  tone,
  children,
  pulse,
  className,
}: {
  tone: Tone
  children: React.ReactNode
  pulse?: boolean
  className?: string
}) {
  return (
    <span
      className={cn(
        "inline-flex h-5 shrink-0 items-center gap-1.5 rounded-full px-2 text-xs font-medium whitespace-nowrap",
        toneSoft[tone],
        className,
      )}
    >
      <StatusDot tone={tone} pulse={pulse} />
      {children}
    </span>
  )
}

export function SoftBadge({
  tone = "neutral",
  mono = false,
  className,
  children,
  title,
}: {
  tone?: Tone | "neutral"
  mono?: boolean
  className?: string
  children: React.ReactNode
  title?: string
}) {
  const badge = (
    <span
      className={cn(
        "inline-flex h-5 max-w-full shrink-0 items-center gap-1 truncate rounded-full px-2 text-xs font-medium whitespace-nowrap",
        mono && "font-mono text-[11px] font-normal",
        toneSoft[tone],
        className,
      )}
    >
      {children}
    </span>
  )
  if (!title) return badge
  return (
    <Tooltip>
      <TooltipTrigger asChild>{badge}</TooltipTrigger>
      <TooltipContent className="max-w-72">{title}</TooltipContent>
    </Tooltip>
  )
}

export function ChipList({ chips, className }: { chips: Chip[]; className?: string }) {
  if (!chips.length) return null
  return (
    <div className={cn("flex flex-wrap gap-1.5", className)}>
      {chips.map((c) => (
        <SoftBadge key={c.label} tone={c.tone} title={c.title}>
          {c.label}
        </SoftBadge>
      ))}
    </div>
  )
}

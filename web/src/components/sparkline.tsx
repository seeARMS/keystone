import { useId } from "react"
import { cn } from "cn"

/** Minimal SVG sparkline (heade.rs LiveSpark): soft area, 1.5px line, pulsing newest point. */
export function Sparkline({
  values,
  className,
  label,
}: {
  values: number[]
  className?: string
  label?: string
}) {
  const id = useId()
  if (values.length < 2) {
    return <div className={cn("h-7", className)} aria-hidden="true" />
  }
  const w = 120
  const h = 28
  const max = Math.max(...values, 1)
  const min = Math.min(...values, 0)
  const span = max - min || 1
  const step = w / (values.length - 1)
  const pts = values.map((v, i) => [i * step, h - 3 - ((v - min) / span) * (h - 7)] as const)
  const line = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ")
  const area = `${line} L${w},${h} L0,${h} Z`
  const lastY = pts[pts.length - 1][1]
  return (
    <div className={cn("relative h-7 w-full text-info", className)} role="img" aria-label={label}>
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" className="absolute inset-0 size-full overflow-visible">
        <defs>
          <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="currentColor" stopOpacity="0.2" />
            <stop offset="100%" stopColor="currentColor" stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={area} fill={`url(#${id})`} />
        <path d={line} fill="none" stroke="currentColor" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      </svg>
      <span
        className="absolute size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-current"
        style={{ left: "100%", top: `${(lastY / h) * 100}%` }}
        aria-hidden="true"
      >
        <span className="absolute inset-0 rounded-full bg-current animate-ping-slow" />
      </span>
    </div>
  )
}

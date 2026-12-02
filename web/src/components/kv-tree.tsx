import { useState } from "react"
import { Check, Copy } from "lucide-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v)
}

function humanizeKey(key: string): string {
  return key
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_-]+/g, " ")
    .replace(/^./, (c) => c.toUpperCase())
}

function Value({ value }: { value: unknown }) {
  if (value === null || value === undefined || value === "") {
    return <span className="text-muted-foreground/70">—</span>
  }
  if (typeof value === "boolean") {
    return <span className={value ? "text-success" : "text-muted-foreground"}>{value ? "true" : "false"}</span>
  }
  if (typeof value === "number") {
    return <span className="tabular">{Number.isInteger(value) ? value.toLocaleString("en-US") : value}</span>
  }
  if (Array.isArray(value)) {
    if (!value.length) return <span className="text-muted-foreground/70">[]</span>
    return <span className="[overflow-wrap:anywhere]">{value.map((v) => (typeof v === "object" ? JSON.stringify(v) : String(v))).join(", ")}</span>
  }
  if (typeof value === "object") {
    const json = JSON.stringify(value)
    return <span className={cn("[overflow-wrap:anywhere]", json === "{}" && "text-muted-foreground/70")}>{json}</span>
  }
  return <span className="[overflow-wrap:anywhere]">{String(value)}</span>
}

/** Recursive key/value view of a raw status object, for diagnostics drawers. */
export function KvTree({ data, depth = 0 }: { data: Record<string, unknown>; depth?: number }) {
  const entries = Object.entries(data)
  if (!entries.length) return <p className="py-2 text-sm text-muted-foreground">No fields reported.</p>
  return (
    <dl className={cn("text-sm", depth > 0 && "ml-1 border-l pl-3")}>
      {entries.map(([k, v]) => {
        if (isPlainObject(v) && Object.keys(v).length) {
          return (
            <div key={k} className="py-1.5">
              <dt className="mb-1 text-[13px] font-medium text-foreground">{humanizeKey(k)}</dt>
              <dd>
                <KvTree data={v} depth={depth + 1} />
              </dd>
            </div>
          )
        }
        return (
          <div key={k} className="flex items-baseline justify-between gap-4 border-b border-dashed py-1.5 last:border-b-0">
            <dt className="shrink-0 text-muted-foreground" title={k}>
              {humanizeKey(k)}
            </dt>
            <dd className="min-w-0 text-right font-mono text-xs">
              <Value value={v} />
            </dd>
          </div>
        )
      })}
    </dl>
  )
}

export function CopyButton({
  text,
  label = "Copy",
  size = "sm",
  className,
}: {
  text: string
  label?: string
  size?: "sm" | "xs"
  className?: string
}) {
  const [copied, setCopied] = useState(false)
  return (
    <Button
      variant="outline"
      size={size}
      className={className}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          setCopied(true)
          window.setTimeout(() => setCopied(false), 1400)
        } catch {
          // Clipboard unavailable outside secure contexts.
        }
      }}
    >
      {copied ? <Check className="text-success" /> : <Copy />}
      {copied ? "Copied" : label}
    </Button>
  )
}

export function CopyJsonButton({ data }: { data: unknown }) {
  return <CopyButton text={JSON.stringify(data, null, 2)} label="Copy JSON" />
}

/** Focus the sheet panel itself on open (keeps focus trapped, avoids a ring on the first button). */
export function focusSheet(e: Event) {
  e.preventDefault()
  ;(e.currentTarget as HTMLElement | null)?.focus()
}

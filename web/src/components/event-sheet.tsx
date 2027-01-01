import type * as React from "react"
import { ChevronDown } from "lucide-react"
import { cn } from "cn"

import { EventMedia, IdentityBadges, KIND_META, PlateBadge } from "@/components/activity"
import { CopyJsonButton, focusSheet, KvTree } from "@/components/kv-tree"
import { SoftBadge } from "@/components/status"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet"
import type { FeedItem } from "@/lib/derive"
import { audioChip, FACE_REJECT_HINTS, itemKind, uniquePlates } from "@/lib/derive"
import { fmtDateTime, fmtLatency, fmtPercent, num } from "@/lib/format"

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="space-y-2">
      <h3 className="text-[13px] font-medium text-muted-foreground">{title}</h3>
      {children}
    </section>
  )
}

function Rows({ rows }: { rows: [string, React.ReactNode][] }) {
  const visible = rows.filter(([, v]) => v !== null && v !== undefined && v !== "")
  if (!visible.length) return null
  return (
    <dl className="divide-y rounded-lg border bg-card text-sm">
      {visible.map(([k, v]) => (
        <div key={k} className="flex items-baseline justify-between gap-4 px-3 py-2">
          <dt className="text-muted-foreground">{k}</dt>
          <dd className="text-right font-mono text-xs tabular">{v}</dd>
        </div>
      ))}
    </dl>
  )
}

export function EventSheet({ item, onOpenChange }: { item: FeedItem | null; onOpenChange: (open: boolean) => void }) {
  return (
    <Sheet open={Boolean(item)} onOpenChange={onOpenChange}>
      <SheetContent className="w-full gap-0 outline-none sm:max-w-lg" onOpenAutoFocus={focusSheet}>{item && <EventDetail item={item} />}</SheetContent>
    </Sheet>
  )
}

function EventDetail({ item }: { item: FeedItem }) {
  const kind = itemKind(item)
  const plates = uniquePlates(item)
  const audio = audioChip(item)
  const transcript = String(item.transcript ?? "").trim()
  const desc = String(item.description ?? "").trim()
  const tags = (Array.isArray(item.tags) ? item.tags : []).map(String).filter(Boolean)
  const identities = (item.identities ?? []).filter((i) => i && String(i.name ?? "").trim())
  const faces = item.faces
  const rejected = Object.entries(faces?.rejectedReasons ?? {})
  const { thumbnail: _thumb, categories: _cats, key: _key, ...raw } = item

  return (
    <>
      <SheetHeader className="border-b">
        <div className="flex items-start gap-4 pr-8">
          <EventMedia item={item} size="lg" />
          <div className="min-w-0 space-y-1.5">
            <p className={cn("text-xs font-medium", KIND_META[kind.tone].text)}>{kind.label}</p>
            <SheetTitle className="text-lg leading-tight tracking-[-0.02em]">{item.cameraName}</SheetTitle>
            <SheetDescription className="tabular">{fmtDateTime(item.timestamp)}</SheetDescription>
            <div className="flex flex-wrap gap-1.5 pt-0.5">
              {plates.map((p) => (
                <PlateBadge key={p.plate} {...p} />
              ))}
              <IdentityBadges item={item} />
              {audio && <SoftBadge tone="warn">{audio}</SoftBadge>}
            </div>
          </div>
        </div>
      </SheetHeader>

      <div className="flex-1 space-y-6 overflow-y-auto p-4">
        {transcript ? (
          <Section title="Transcript">
            <blockquote className="border-l-2 border-info/50 pl-3 text-[15px] leading-relaxed">“{transcript}”</blockquote>
          </Section>
        ) : (
          <Section title="Description">
            <p className={cn("text-[15px] leading-relaxed", !desc && "text-muted-foreground")}>{desc || "No description"}</p>
          </Section>
        )}

        {tags.length > 0 && (
          <Section title="Tags">
            <div className="flex flex-wrap gap-1.5">
              {tags.map((t) => (
                <SoftBadge key={t}>{t}</SoftBadge>
              ))}
            </div>
          </Section>
        )}

        {identities.length > 0 && (
          <Section title="Identities">
            <div className="divide-y rounded-lg border bg-card text-sm">
              {identities.map((id, i) => (
                <div key={`${id.name}-${i}`} className="flex items-center justify-between gap-3 px-3 py-2">
                  <div className="min-w-0">
                    <p className="truncate font-medium">{id.name}</p>
                    <p className="text-xs text-muted-foreground">
                      {String(id.source ?? "face")}
                      {id.fromCamera ? ` from ${id.fromCamera}` : ""}
                      {num(id.secondsAgo) > 0 ? ` · ${num(id.secondsAgo)}s earlier` : ""}
                    </p>
                  </div>
                  <div className="text-right font-mono text-xs tabular">
                    {num(id.similarity) > 0 && <p>{fmtPercent(id.similarity)}</p>}
                    {num(id.margin) > 0 && <p className="text-muted-foreground">margin {num(id.margin).toFixed(2)}</p>}
                  </div>
                </div>
              ))}
            </div>
          </Section>
        )}

        {plates.length > 0 && (
          <Section title="License plates">
            <Rows rows={plates.map((p) => [p.plate, p.confidence > 0 ? fmtPercent(p.confidence) : "—"])} />
          </Section>
        )}

        {faces && (num(faces.framesScanned) > 0 || num(faces.detections) > 0) && (
          <Section title="Face scan">
            <Rows
              rows={[
                ["Frames scanned", num(faces.framesScanned)],
                ["Faces detected", num(faces.detections)],
                ["Passed quality gate", num(faces.qualityFaces)],
                ["Scan time", num(faces.elapsedMs) > 0 ? fmtLatency(faces.elapsedMs) : null],
              ]}
            />
            {rejected.length > 0 && (
              <ul className="space-y-1.5 pt-1">
                {rejected.map(([k, v]) => (
                  <li key={k} className="flex gap-2 text-xs">
                    <SoftBadge tone="warn">
                      {k} ×{num(v)}
                    </SoftBadge>
                    <span className="pt-0.5 text-muted-foreground">{FACE_REJECT_HINTS[k] ?? "Quality gate"}</span>
                  </li>
                ))}
              </ul>
            )}
          </Section>
        )}

        <Section title="Processing">
          <Rows
            rows={[
              ["Total time", num(item.elapsedMs) > 0 ? fmtLatency(item.elapsedMs) : null],
              [
                "Caption model",
                item.answeredBy ? `${item.answeredBy.model} (${item.answeredBy.role})` : null,
              ],
              ["Objects indexed", num(item.indexedObjects) > 0 ? num(item.indexedObjects) : null],
              ["Speech segments", num(item.sttSegments) > 0 ? num(item.sttSegments) : null],
              ["Audio length", num(item.audioSeconds) > 0 ? `${num(item.audioSeconds).toFixed(1)}s` : null],
              ["Packages", num(item.packageCount) > 0 ? num(item.packageCount) : null],
              ["Source", item.source ? String(item.source) : null],
              ["Event ID", item.eventId ? String(item.eventId) : null],
            ]}
          />
        </Section>

        <Collapsible>
          <CollapsibleTrigger className="group flex items-center gap-1 text-[13px] font-medium text-muted-foreground hover:text-foreground">
            <ChevronDown className="size-3.5 transition-transform group-data-[state=closed]:-rotate-90" />
            Raw event
          </CollapsibleTrigger>
          <CollapsibleContent className="pt-2">
            <div className="rounded-lg border bg-card px-3 py-1.5">
              <KvTree data={raw as Record<string, unknown>} />
            </div>
          </CollapsibleContent>
        </Collapsible>
      </div>

      <SheetFooter className="border-t">
        <CopyJsonButton data={raw} />
      </SheetFooter>
    </>
  )
}

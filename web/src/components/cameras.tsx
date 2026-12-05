import type { LucideIcon } from "lucide-react"
import { ArrowUpRight, AudioLines, Car, Cctv, Package, PawPrint, RectangleHorizontal, ScanFace, User } from "lucide-react"
import { cn } from "cn"

import { SectionHead } from "@/components/services"
import { SoftBadge, StatusBadge, StatusDot } from "@/components/status"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { HistoryRange } from "@/lib/activity-history"
import { RANGES } from "@/lib/activity-history"
import type { CameraView, DetectionKey, InstanceView, PeerCameraView } from "@/lib/derive"
import { cameraTotals, instanceTotals } from "@/lib/derive"
import { fmtBytes, fmtInt } from "@/lib/format"

const DETECTION_META: Record<DetectionKey, { icon: LucideIcon; label: string }> = {
  person: { icon: User, label: "Person" },
  vehicle: { icon: Car, label: "Vehicle" },
  animal: { icon: PawPrint, label: "Animal" },
  face: { icon: ScanFace, label: "Face" },
  licensePlate: { icon: RectangleHorizontal, label: "License plate" },
  package: { icon: Package, label: "Package" },
}

function DetectionIcons({ cam }: { cam: CameraView }) {
  return (
    <div className="flex flex-wrap items-center gap-1">
      {cam.detections.map(({ key, count }) => {
        const meta = DETECTION_META[key]
        const Icon = meta.icon
        return (
          <Tooltip key={key}>
            <TooltipTrigger asChild>
              <span
                className={cn(
                  "inline-flex h-6 items-center gap-1 rounded-md border bg-background px-1.5 text-muted-foreground",
                  count > 0 && "border-info/30 bg-info-soft text-info",
                )}
              >
                <Icon className="size-3.5" strokeWidth={1.75} />
                {count > 0 && <span className="font-mono text-[11px] tabular">{fmtInt(count)}</span>}
              </span>
            </TooltipTrigger>
            <TooltipContent>
              {meta.label}
              {count > 0 ? ` · ${fmtInt(count)} detected` : ""}
            </TooltipContent>
          </Tooltip>
        )
      })}
      {cam.audio.length > 0 && (
        <Tooltip>
          <TooltipTrigger asChild>
            <span className="inline-flex h-6 items-center gap-1 rounded-md border bg-background px-1.5 text-muted-foreground">
              <AudioLines className="size-3.5" strokeWidth={1.75} />
              <span className="text-[11px]">{cam.audio.length}</span>
            </span>
          </TooltipTrigger>
          <TooltipContent>Audio: {cam.audio.join(", ")}</TooltipContent>
        </Tooltip>
      )}
    </div>
  )
}

function Channels({ cam }: { cam: CameraView }) {
  return (
    <div className="flex flex-wrap gap-1">
      {cam.channels.map((ch) => (
        <Tooltip key={ch.name}>
          <TooltipTrigger asChild>
            <span
              className={cn(
                "inline-flex h-6 items-center gap-1.5 rounded-md border bg-background px-2 font-mono text-[11px]",
                !ch.connected && "text-muted-foreground",
              )}
            >
              <StatusDot tone={ch.connected ? "ok" : "off"} />
              {ch.name}
            </span>
          </TooltipTrigger>
          <TooltipContent>
            {ch.connected ? "Streaming" : "Idle"} · {fmtBytes(ch.bytes)} relayed
            <span className="block font-mono opacity-70">{ch.stream}</span>
          </TooltipContent>
        </Tooltip>
      ))}
    </div>
  )
}

const STATE_COPY = { live: "All channels streaming", partial: "Some channels idle", idle: "Not streaming" }

const plural = (n: number, word: string) => `${fmtInt(n)} ${word}${n === 1 ? "" : "s"}`

function hostOf(url: string): string {
  try {
    return new URL(url).host
  } catch {
    return url
  }
}

const HEAD = "h-10 text-xs font-medium text-muted-foreground"

export function Instances({ instances }: { instances: InstanceView[] }) {
  const totals = instanceTotals(instances)
  return (
    <section id="instances" className="scroll-mt-28">
      <SectionHead
        title="Instances"
        meta={`${plural(totals.aiPorts, "AI Port")} · ${plural(totals.cameras, "camera")} paired`}
      />
      <div className="overflow-hidden rounded-lg border bg-card">
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead className={cn(HEAD, "pl-4")}>Instance</TableHead>
              <TableHead className={cn(HEAD, "hidden md:table-cell")}>Role</TableHead>
              <TableHead className={HEAD}>Status</TableHead>
              <TableHead className={cn(HEAD, "text-right")}>Cameras</TableHead>
              <TableHead className={cn(HEAD, "hidden text-right sm:table-cell")} title="Frames analyzed since each Keystone started">
                Analyzed
              </TableHead>
              <TableHead className={cn(HEAD, "pr-4 text-right")}>
                <span className="sr-only">Dashboard</span>
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {instances.map((port) => (
              <TableRow key={port.key} className="h-14">
                <TableCell className="max-w-64 pl-4">
                  <div className="flex min-w-0 items-center gap-2">
                    <p className="truncate font-medium">{port.name}</p>
                    {port.local && port.name !== "This instance" && <SoftBadge tone="info">This instance</SoftBadge>}
                  </div>
                  {port.url && <p className="truncate font-mono text-[11px] text-muted-foreground">{hostOf(port.url)}</p>}
                  <p className="truncate text-[11px] text-muted-foreground md:hidden">{port.roleLabel}</p>
                </TableCell>
                <TableCell className="hidden text-[13px] text-muted-foreground md:table-cell">{port.roleLabel}</TableCell>
                <TableCell className="max-w-72">
                  <StatusBadge tone={port.tone}>{port.state}</StatusBadge>
                  {port.error && (
                    <p className="mt-1 truncate text-[11px] text-muted-foreground" title={port.error}>
                      {port.error}
                    </p>
                  )}
                </TableCell>
                <TableCell className="text-right font-mono text-xs tabular">
                  {port.reachable ? fmtInt(port.cameras) : "—"}
                </TableCell>
                <TableCell
                  className="hidden text-right font-mono text-xs tabular sm:table-cell"
                  title={port.reachable ? `${fmtInt(port.frames)} frames analyzed` : undefined}
                >
                  {!port.reachable ? (
                    "—"
                  ) : port.fps != null ? (
                    <>
                      {port.fps.toFixed(1)} <span className="text-muted-foreground">fps</span>
                    </>
                  ) : (
                    <>
                      {fmtInt(port.frames)} <span className="text-muted-foreground">frames</span>
                    </>
                  )}
                </TableCell>
                <TableCell className="pr-4 text-right">
                  {port.url && (
                    <a
                      href={port.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      aria-label={`Open the ${port.name} dashboard in a new tab`}
                      className="inline-flex h-8 items-center gap-1 rounded-md border bg-background px-2.5 text-xs font-medium transition-colors hover:border-border-strong focus-visible:ring-3 focus-visible:ring-ring/40 focus-visible:outline-none"
                    >
                      <span className="hidden sm:inline">Open</span>
                      <ArrowUpRight className="size-3.5 text-muted-foreground" strokeWidth={1.75} aria-hidden="true" />
                    </a>
                  )}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </section>
  )
}

const DASH = <span className="text-muted-foreground">—</span>

export function Cameras({ cameras, aiportEnabled, title, fleet, range, cameraCounts, incomplete }: {
  cameras: CameraView[]
  aiportEnabled: boolean
  title: string
  /** With every instance shown: this instance's name and the other instances' cameras. */
  fleet: { localName: string; peers: PeerCameraView[] } | null
  range: HistoryRange | null
  incomplete: boolean
  cameraCounts: Record<string, number> | null
}) {
  const totals = cameraTotals(cameras)
  return (
    <section id="cameras" className="scroll-mt-28">
      <SectionHead
        title={title}
        meta={
          fleet
            ? `${plural(cameras.length + fleet.peers.length, "camera")} · ${totals.streaming} of ${totals.count} here streaming`
            : cameras.length ? `${totals.streaming} of ${totals.count} streaming · ${totals.bytesLabel} relayed` : undefined
        }
      />
      {cameras.length + (fleet?.peers.length ?? 0) === 0 ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <Cctv strokeWidth={1.75} />
            </EmptyMedia>
            <EmptyTitle>No paired cameras</EmptyTitle>
            <EmptyDescription>
              {aiportEnabled
                ? "Adopt the virtual AI Port in UniFi Protect and pair ONVIF cameras to it. They’ll show up here."
                : "The virtual AI Port is off. Set aiport.enabled: true to run smart detections on ONVIF cameras."}
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : (
        <div className="overflow-hidden rounded-lg border bg-card">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-10 pl-4 text-xs font-medium text-muted-foreground">Camera</TableHead>
                {fleet && <TableHead className={cn(HEAD, "hidden md:table-cell")}>AI Port</TableHead>}
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground sm:table-cell">Stream</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground lg:table-cell">Channels</TableHead>
                <TableHead className="h-10 text-xs font-medium text-muted-foreground">Detections</TableHead>
                <TableHead className="hidden h-10 text-right text-xs font-medium text-muted-foreground md:table-cell" title="Frames analyzed since Keystone started">Frames</TableHead>
                <TableHead className="h-10 pr-4 text-right text-xs font-medium text-muted-foreground"
                  title={range ? `AI Port events emitted · ${RANGES[range].label}` : "AI Port events emitted since startup"}>
                  Events <span className="font-normal">· {range ?? "session"}</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {cameras.map((cam) => (
                <TableRow key={cam.id || cam.name} className="h-14">
                  <TableCell className="max-w-56 pl-4">
                    <div className="flex items-center gap-2.5">
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="grid size-4 place-items-center">
                            <StatusDot tone={cam.state === "live" ? "ok" : cam.state === "partial" ? "warn" : "off"} />
                          </span>
                        </TooltipTrigger>
                        <TooltipContent>{STATE_COPY[cam.state]}</TooltipContent>
                      </Tooltip>
                      <div className="min-w-0">
                        <p className="truncate font-medium">{cam.name}</p>
                        {cam.showId && <p className="truncate font-mono text-[11px] text-muted-foreground">{cam.id}</p>}
                      </div>
                    </div>
                  </TableCell>
                  {fleet && <TableCell className="hidden text-[13px] text-muted-foreground md:table-cell">{fleet.localName}</TableCell>}
                  <TableCell className="hidden sm:table-cell">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs tabular">
                        {cam.resolution}
                        {cam.fps ? <span className="text-muted-foreground"> · {cam.fps} fps</span> : null}
                      </span>
                      {cam.hwaccelLabel && (
                        <SoftBadge tone="info" title={`Hardware video decode via ${cam.hwaccelLabel}`}>
                          {cam.hwaccelLabel}
                        </SoftBadge>
                      )}
                    </div>
                  </TableCell>
                  <TableCell className="hidden lg:table-cell">
                    <Channels cam={cam} />
                  </TableCell>
                  <TableCell>
                    <DetectionIcons cam={cam} />
                  </TableCell>
                  <TableCell className="hidden text-right font-mono text-xs tabular md:table-cell">
                    {fmtInt(cam.frames)}
                  </TableCell>
                  <TableCell className="pr-4 text-right font-mono text-xs tabular"
                    title={incomplete ? "Some events in this period could not be saved" : undefined}>
                    {incomplete && "≥"}
                    {range
                      ? cameraCounts ? fmtInt(cameraCounts[cam.id] ?? 0) : "—"
                      : fmtInt(cam.events + cam.audioEvents)}
                  </TableCell>
                </TableRow>
              ))}
              {fleet?.peers.map((cam) => (
                <TableRow key={`${cam.instance}/${cam.id || cam.name}`} className="h-14">
                  <TableCell className="max-w-56 pl-4">
                    <div className="flex items-center gap-2.5">
                      <span className="size-4 shrink-0" />
                      <div className="min-w-0">
                        <p className="truncate font-medium">{cam.name}</p>
                        {cam.name !== cam.id && <p className="truncate font-mono text-[11px] text-muted-foreground">{cam.id}</p>}
                        <p className="truncate text-[11px] text-muted-foreground md:hidden">{cam.instance}</p>
                      </div>
                    </div>
                  </TableCell>
                  <TableCell className="hidden text-[13px] text-muted-foreground md:table-cell">{cam.instance}</TableCell>
                  <TableCell className="hidden sm:table-cell">{DASH}</TableCell>
                  <TableCell className="hidden lg:table-cell">{DASH}</TableCell>
                  <TableCell>{DASH}</TableCell>
                  <TableCell className="hidden text-right font-mono text-xs tabular md:table-cell">{fmtInt(cam.frames)}</TableCell>
                  <TableCell className="pr-4 text-right">{DASH}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      )}
    </section>
  )
}

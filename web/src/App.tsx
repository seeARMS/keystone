import { useEffect, useMemo, useState } from "react"

import { Activity } from "@/components/activity"
import { Cameras, Instances } from "@/components/cameras"
import { EventSheet } from "@/components/event-sheet"
import { Overview } from "@/components/overview"
import { ServiceSheet, Services } from "@/components/services"
import { SiteFooter } from "@/components/site-footer"
import { SiteHeader } from "@/components/site-header"
import { TooltipProvider } from "@/components/ui/tooltip"
import { useActivityHistory } from "@/hooks/use-activity-history"
import { useKeystoneData } from "@/hooks/use-keystone-data"
import { useScope } from "@/hooks/use-scope"
import { useNow, useTheme } from "@/hooks/use-theme"
import type { FeedItem, ServiceId } from "@/lib/derive"
import { deriveCameras, deriveInstances, derivePeerCameras, deriveServices, detectAcceleration, mergeFeed, overallHealth } from "@/lib/derive"

export default function App() {
  const data = useKeystoneData()
  const { preference, setPreference } = useTheme()
  const clock = useNow(1000)
  const { status, events, activity } = data

  // A static snapshot renders relative times against when it was captured, not today.
  const now = data.connection === "snapshot" && data.generatedAt ? data.generatedAt : clock

  const feed = useMemo(() => mergeFeed(events, activity, status.cameras), [events, activity, status.cameras])
  const localHistory = Boolean(data.demo) || data.connection === "snapshot"
  const historyTime = data.connection === "snapshot" ? now : data.lastUpdated ?? now
  const history = useActivityHistory(localHistory, feed, status.cameras, historyTime, data.live, data.refresh)
  const services = useMemo(() => deriveServices(status, events, feed), [status, events, feed])
  const cameras = useMemo(() => deriveCameras(status), [status])
  const instances = useMemo(() => deriveInstances(status, data.history), [status, data.history])
  const peerCameras = useMemo(() => derivePeerCameras(status), [status])
  const [scope, setScope] = useScope()
  // Without peers there is nothing to filter, and every view stays as on a lone install.
  const fleet = instances.length > 0
  const everyInstance = fleet && scope === "all"
  const local = instances.find((i) => i.local)
  const health = useMemo(() => overallHealth(services), [services])
  const accel = useMemo(() => detectAcceleration(status), [status])

  const [openServiceId, setOpenServiceId] = useState<ServiceId | null>(null)
  const [openEvent, setOpenEvent] = useState<FeedItem | null>(null)
  const openService = services.find((s) => s.id === openServiceId) ?? null

  const appName = String(status.app || "Keystone")
  const consoleName = String(status.control?.consoleName ?? "").trim()
  useEffect(() => {
    const prefix = health.tone === "error" ? "● " : ""
    document.title = `${prefix}${appName}${consoleName ? ` · ${consoleName}` : ""}`
  }, [appName, consoleName, health.tone])

  return (
    <TooltipProvider delayDuration={200}>
      <div className="min-h-svh">
        <SiteHeader
          appName={appName}
          version={String(status.version || "—")}
          accel={accel}
          connection={data.connection}
          live={data.live}
          setLive={data.setLive}
          lastUpdated={data.lastUpdated}
          refresh={() => { data.refresh(); history.refresh() }}
          theme={preference}
          setTheme={setPreference}
          sections={[
            { id: "services", label: "Services", tone: health.tone === "ok" ? undefined : health.tone },
            ...(fleet ? [{ id: "instances", label: "Instances" }] : []),
            { id: "cameras", label: "Cameras" },
            { id: "activity", label: "Activity", count: history.counts?.all },
          ]}
        />
        <main className="mx-auto max-w-[1200px] space-y-12 px-4 pb-16 sm:px-6">
          <Overview
            status={status}
            health={health}
            cameras={cameras}
            aiPorts={everyInstance ? instances : []}
            scope={fleet ? scope : null}
            onScope={setScope}
            history={data.history}
            lastUpdated={data.lastUpdated}
            generatedAt={data.connection === "snapshot" ? data.generatedAt : null}
            demo={Boolean(data.demo)}
            accel={accel}
            now={now}
            onOpenService={(s) => setOpenServiceId(s.id)}
          />
          <Services services={services} onOpen={(s) => setOpenServiceId(s.id)} />
          {fleet && <Instances instances={everyInstance ? instances : instances.filter((i) => i.local)} />}
          <Cameras
            cameras={cameras}
            aiportEnabled={Boolean(status.aiport?.enabled)}
            title={fleet && !everyInstance ? "Cameras on this instance" : "Cameras"}
            fleet={everyInstance && local ? { localName: local.name, peers: peerCameras } : null}
            range={localHistory || history.fallback ? null : history.range}
            cameraCounts={history.cameraCounts}
            incomplete={history.incomplete}
          />
          <Activity
            history={history}
            now={now}
            onOpen={setOpenEvent}
          />
        </main>
        <SiteFooter
          appName={appName}
          version={String(status.version || "")}
          snapshot={data.connection === "snapshot"}
          demoLink={data.demo ? (data.demo.link ?? null) : undefined}
        />
      </div>
      <ServiceSheet service={openService} onOpenChange={(open) => !open && setOpenServiceId(null)} />
      <EventSheet item={openEvent} onOpenChange={(open) => !open && setOpenEvent(null)} />
    </TooltipProvider>
  )
}

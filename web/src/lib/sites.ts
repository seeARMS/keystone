import type { Site } from "./types"

export function siteState(site: Site, connected: Record<string, boolean> | undefined) {
  if (site.enabled === false) return "Disabled"
  if (!connected) return "Unknown"
  if (connected[site.id] === true) return "Connected"
  return site.adopted ? "Disconnected" : "Awaiting adoption"
}

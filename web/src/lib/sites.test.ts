import { expect, it } from "vitest"

import { siteState } from "./sites"

it("distinguishes configured sites from active control connections", () => {
  const site = { id: "remote", enabled: true }
  expect(siteState(site, undefined)).toBe("Unknown")
  expect(siteState(site, {})).toBe("Awaiting adoption")
  expect(siteState({ ...site, adopted: true }, { remote: false })).toBe("Disconnected")
  expect(siteState(site, { remote: true })).toBe("Connected")
  expect(siteState({ ...site, enabled: false }, { remote: true })).toBe("Disabled")
})

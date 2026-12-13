import { describe, expect, it } from "vitest"

import type { RJSFSchema } from "@rjsf/utils"

import {
  buildUiSchema,
  formatJsonObject,
  getPath,
  parseJsonObject,
  resolveDropdownOptions,
  settingsAvailable,
  splitSections,
  stripSchemaExtensions,
} from "@/lib/settings"

const synthetic = {
  type: "object",
  properties: {
    state_dir: { type: "string", title: "State directory" },
    vision: {
      type: "object",
      title: "Vision",
      properties: {
        provider: { type: "string", enum: ["ollama", "openai"] },
        api_key: { type: "string", "x-secret": true, "x-secret-ref": true },
        extra_body: { type: "object", "x-widget": "json" },
        saved_configs: {
          type: "array",
          items: {
            type: "object",
            properties: {
              id: { type: "string" },
              api_key: { type: "string", "x-secret": true },
            },
          },
        },
        camera_overrides: {
          type: "object",
          additionalProperties: {
            type: "object",
            properties: {
              config: {
                type: "string",
                "x-options-from": "vision.saved_configs",
                "x-options-from-field": "id",
              },
              max_tokens: { type: ["integer", "null"] },
            },
          },
        },
      },
    },
  },
} as unknown as RJSFSchema

describe("stripSchemaExtensions", () => {
  it("removes x-* keywords recursively and leaves the rest alone", () => {
    const stripped = stripSchemaExtensions(synthetic)
    const apiKey = (
      stripped.properties as Record<string, RJSFSchema>
    ).vision.properties?.api_key as RJSFSchema
    expect(apiKey["x-secret"]).toBeUndefined()
    expect(apiKey.type).toBe("string")
    // The input schema is not mutated.
    const original = (synthetic.properties as Record<string, RJSFSchema>).vision
      .properties?.api_key as RJSFSchema
    expect(original["x-secret"]).toBe(true)
  })
})

describe("resolveDropdownOptions", () => {
  it("injects saved-config ids as titled options plus an inherit option", () => {
    const values = {
      vision: {
        saved_configs: [
          { id: "local-fast", provider: "ollama" },
          { id: "cloud-big", provider: "openai" },
          { id: "local-fast", provider: "ollama" },
        ],
        camera_overrides: { cam1: { config: "local-fast" } },
      },
    }
    const resolved = resolveDropdownOptions(synthetic, values)
    const overrides = (resolved.properties as Record<string, RJSFSchema>).vision
      .properties?.camera_overrides as RJSFSchema
    const config = (
      (overrides.additionalProperties as RJSFSchema).properties as Record<string, RJSFSchema>
    ).config
    expect(config.oneOf).toEqual([
      { const: "", title: "(none — inherit)" },
      { const: "local-fast", title: "local-fast" },
      { const: "cloud-big", title: "cloud-big" },
    ])
  })

  it("renders only the inherit option when no saved configs exist", () => {
    const resolved = resolveDropdownOptions(synthetic, { vision: { saved_configs: [] } })
    const overrides = (resolved.properties as Record<string, RJSFSchema>).vision
      .properties?.camera_overrides as RJSFSchema
    const config = (
      (overrides.additionalProperties as RJSFSchema).properties as Record<string, RJSFSchema>
    ).config
    expect(config.oneOf).toEqual([{ const: "", title: "(none — inherit)" }])
  })

  it("tracks newly added saved configs without a schema change", () => {
    // The dropdown mechanism is data-driven: adding a saved config to
    // the values (as the saved-configs form does) re-renders the
    // per-camera dropdowns. This is the synthetic-spec proof for the
    // Track A contract before the rebase adds the real fields.
    const before = resolveDropdownOptions(synthetic, { vision: { saved_configs: [] } })
    const after = resolveDropdownOptions(synthetic, {
      vision: { saved_configs: [{ id: "printer-cam" }] },
    })
    const oneOfOf = (schema: RJSFSchema) => {
      const vision = (schema.properties as Record<string, RJSFSchema>).vision
      const visionProps = vision.properties as Record<string, RJSFSchema>
      const overrides = visionProps.camera_overrides
      const entry = overrides.additionalProperties as RJSFSchema
      const entryProps = entry.properties as Record<string, RJSFSchema>
      return entryProps.config.oneOf
    }
    expect(oneOfOf(before)).toHaveLength(1)
    expect(oneOfOf(after)).toHaveLength(2)
  })
})

describe("buildUiSchema", () => {
  it("maps secrets, JSON editors and nested map entries to widgets", () => {
    const ui = buildUiSchema(synthetic, ["vision.api_key", "vision.saved_configs[].api_key"])
    const vision = ui.vision as Record<string, unknown>
    expect(vision.api_key).toEqual({
      "ui:widget": "secret",
      "ui:options": { masked: true },
    })
    expect(vision.extra_body).toEqual({ "ui:widget": "json" })
    const saved = vision.saved_configs as Record<string, unknown>
    const itemApiKey = (saved.items as Record<string, unknown>).api_key as Record<string, unknown>
    expect(itemApiKey["ui:widget"]).toBe("secret")
    // A map whose entries need no widget overrides gets no uiSchema entry.
    expect(vision.camera_overrides).toBeUndefined()
  })

  it("marks unmasked secrets as not masked", () => {
    const ui = buildUiSchema(synthetic, [])
    const vision = ui.vision as Record<string, unknown>
    expect(vision.api_key).toEqual({
      "ui:widget": "secret",
      "ui:options": { masked: false },
    })
  })
})

describe("parseJsonObject / formatJsonObject", () => {
  it("parses objects, blanks and rejects non-objects", () => {
    expect(parseJsonObject("")).toEqual({ ok: true, value: {} })
    expect(parseJsonObject('{"think": false}')).toEqual({ ok: true, value: { think: false } })
    expect(parseJsonObject("[1, 2]")).toEqual({
      ok: false,
      error: "Must be a JSON object, not an array or value",
    })
    expect(parseJsonObject("{nope")).toMatchObject({ ok: false })
    expect(formatJsonObject({ think: false })).toBe('{\n  "think": false\n}')
    expect(formatJsonObject(undefined)).toBe("{}")
  })
})

describe("splitSections", () => {
  it("groups scalar top-level fields into General and keeps sections in order", () => {
    const sections = splitSections(synthetic)
    expect(sections.map((s) => s.key)).toEqual(["__general", "vision"])
    expect(sections[0].title).toBe("General")
    expect(Object.keys(sections[0].schema.properties ?? {})).toEqual(["state_dir"])
    expect(sections[1].title).toBe("Vision")
  })
})

describe("getPath / settingsAvailable", () => {
  it("reads dotted paths", () => {
    expect(getPath({ a: { b: [1] } }, "a.b")).toEqual([1])
    expect(getPath({}, "a.b")).toBeUndefined()
  })

  it("is unavailable without a served window", () => {
    expect(settingsAvailable()).toBe(false)
  })
})

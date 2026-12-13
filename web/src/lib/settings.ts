// Schema-driven settings helpers: the dashboard renders its settings forms
// dynamically from the JSON Schema the server derives from Keystone's config
// dataclasses (GET /api/settings). The server's `x-*` keywords are metadata
// for this module and are stripped before the schema reaches RJSF/AJV.

import type { RJSFSchema, UiSchema } from "@rjsf/utils"

export type Dict = Record<string, unknown>

export interface SettingsSnapshot {
  schema: RJSFSchema
  values: Dict
  masked: string[]
  configPath: string | null
  writable: boolean
  revision: string | null
  restartRequired: boolean
  warnings: string[]
}

export interface SectionSchema {
  key: string
  title: string
  description?: string
  schema: RJSFSchema
}

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T
}

function isRecord(value: unknown): value is Dict {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

/** Remove every `x-*` metadata keyword (recursively) before handing a schema to RJSF/AJV. */
export function stripSchemaExtensions(schema: RJSFSchema): RJSFSchema {
  const out = clone(schema)
  const walk = (node: unknown): void => {
    if (Array.isArray(node)) {
      node.forEach(walk)
      return
    }
    if (!isRecord(node)) return
    for (const key of Object.keys(node)) {
      if (key.startsWith("x-")) delete node[key]
      else walk(node[key])
    }
  }
  walk(out)
  return out
}

/** Read a dotted path (e.g. `vision.saved_configs`) from a values object. */
export function getPath(values: unknown, path: string): unknown {
  let node: unknown = values
  for (const part of path.split(".")) {
    if (!isRecord(node) && !Array.isArray(node)) return undefined
    node = (node as Dict)[part]
  }
  return node
}

interface DropdownNode extends Dict {
  "x-options-from"?: string
  "x-options-from-field"?: string
}

/**
 * Inject dropdown options into every schema node carrying `x-options-from`,
 * reading the option values out of the current form values. The option
 * source is a list at that path (an array of objects with an id field, or
 * an array of strings). The first option is always the empty value, meaning
 * "inherit / none", matching the server's empty-means-inherit semantics.
 * Options are expressed as `oneOf` so RJSF renders titled select options.
 */
export function resolveDropdownOptions(schema: RJSFSchema, values: Dict): RJSFSchema {
  const out = clone(schema)
  const walk = (node: unknown): void => {
    if (Array.isArray(node)) {
      node.forEach(walk)
      return
    }
    if (!isRecord(node)) return
    const dropdown = node as DropdownNode
    const sourcePath = dropdown["x-options-from"]
    if (typeof sourcePath === "string") {
      const field = dropdown["x-options-from-field"] ?? "id"
      const source = getPath(values, sourcePath)
      const ids: string[] = []
      if (Array.isArray(source)) {
        for (const item of source) {
          const id = typeof item === "string" ? item : isRecord(item) ? item[field] : undefined
          if (typeof id === "string" && id && !ids.includes(id)) ids.push(id)
        }
      }
      node.oneOf = [
        { const: "", title: "(none — inherit)" },
        ...ids.map((id) => ({ const: id, title: id })),
      ]
      delete node.enum
    }
    for (const key of Object.keys(node)) walk(node[key])
  }
  walk(out)
  return out
}

/**
 * Build the RJSF uiSchema for a settings schema: secret fields use the
 * password widget (with the masked flag so it can say the value is saved),
 * `x-widget: json` fields use the JSON object editor, and `x-widget:
 * textarea` fields use a textarea. `masked` holds the dotted paths the
 * server masked on read.
 */
export function buildUiSchema(
  schema: RJSFSchema,
  masked: string[],
  prefix = "",
): UiSchema {
  const build = (node: RJSFSchema, path: string): UiSchema => {
    const ui: UiSchema = {}
    const widget = node["x-widget"]
    if (node["x-secret"]) {
      ui["ui:widget"] = "secret"
      ui["ui:options"] = { masked: masked.includes(path) }
    } else if (widget === "json") {
      ui["ui:widget"] = "json"
    } else if (widget === "textarea") {
      ui["ui:widget"] = "textarea"
    }
    const properties = isRecord(node.properties) ? node.properties : undefined
    if (properties) {
      for (const [name, child] of Object.entries(properties)) {
        const childPath = path ? `${path}.${name}` : name
        const childUi = build(child as RJSFSchema, childPath)
        if (Object.keys(childUi).length > 0) ui[name] = childUi
      }
    }
    const additional = node.additionalProperties
    if (isRecord(additional)) {
      const childUi = build(additional as RJSFSchema, `${path}[]`)
      if (Object.keys(childUi).length > 0) ui.additionalProperties = childUi
    }
    const items = node.items
    if (isRecord(items)) {
      const childUi = build(items as RJSFSchema, `${path}[]`)
      if (Object.keys(childUi).length > 0) ui.items = childUi
    }
    return ui
  }
  return build(schema, prefix)
}

/** Parse free-form JSON object text (the `extra_body` editor). */
export function parseJsonObject(
  text: string,
): { ok: true; value: Dict } | { ok: false; error: string } {
  const trimmed = text.trim()
  if (!trimmed) return { ok: true, value: {} }
  let parsed: unknown
  try {
    parsed = JSON.parse(trimmed)
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : "Invalid JSON" }
  }
  if (!isRecord(parsed)) return { ok: false, error: "Must be a JSON object, not an array or value" }
  return { ok: true, value: parsed }
}

export function formatJsonObject(value: unknown): string {
  if (!isRecord(value)) return "{}"
  return JSON.stringify(value, null, 2)
}

/** Split the root schema into one per-section schema for per-section forms. */
export function splitSections(schema: RJSFSchema): SectionSchema[] {
  const sections: SectionSchema[] = []
  const generalProperties: Dict = {}
  const properties = isRecord(schema.properties) ? schema.properties : {}
  for (const [key, node] of Object.entries(properties)) {
    if (isRecord(node) && isRecord(node.properties)) {
      sections.push({
        key,
        title: typeof node.title === "string" ? node.title : key,
        description: typeof node.description === "string" ? node.description : undefined,
        schema: node as RJSFSchema,
      })
    } else {
      generalProperties[key] = node
    }
  }
  if (Object.keys(generalProperties).length > 0) {
    sections.unshift({
      key: "__general",
      title: "General",
      description: "Top-level settings: state directory, logging and caption queues.",
      schema: {
        type: "object",
        title: "General",
        additionalProperties: false,
        properties: generalProperties as RJSFSchema["properties"],
      },
    })
  }
  return sections
}

/** True when the page was served by Keystone (not a saved snapshot or demo). */
export function settingsAvailable(): boolean {
  try {
    if (typeof window === "undefined") return false
    if (window.location.protocol !== "http:" && window.location.protocol !== "https:") {
      return false
    }
    const el = document.getElementById("keystone-initial-data")
    if (el?.textContent) {
      const seed = JSON.parse(el.textContent) as { demo?: unknown }
      if (seed && typeof seed === "object" && "demo" in seed) return false
    }
    return true
  } catch {
    return false
  }
}

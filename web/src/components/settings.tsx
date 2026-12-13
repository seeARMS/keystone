import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import Form from "@rjsf/shadcn"
import type { UiSchema } from "@rjsf/utils"
import validator from "@rjsf/validator-ajv8"

import { Button } from "@/components/ui/button"
import { JsonWidget, SecretWidget } from "@/components/settings-widgets"
import {
  buildUiSchema,
  resolveDropdownOptions,
  settingsAvailable,
  splitSections,
  stripSchemaExtensions,
  type Dict,
  type SectionSchema,
  type SettingsSnapshot,
} from "@/lib/settings"

const REQUEST_TIMEOUT_MS = 8000

async function fetchSettings(signal: AbortSignal): Promise<SettingsSnapshot> {
  const res = await fetch("api/settings", { cache: "no-store", signal })
  const payload = (await res.json()) as SettingsSnapshot & { error?: string }
  if (!res.ok) throw new Error(payload.error ?? `api/settings → HTTP ${res.status}`)
  return payload
}

async function saveSettings(
  values: Dict,
  revision: string | null,
  signal: AbortSignal,
): Promise<SettingsSnapshot> {
  const res = await fetch("api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ values, revision }),
    signal,
  })
  const payload = (await res.json()) as SettingsSnapshot & { error?: string }
  if (!res.ok) throw new Error(payload.error ?? `api/settings → HTTP ${res.status}`)
  return payload
}

function sectionValues(values: Dict, section: SectionSchema): Dict {
  if (section.key === "__general") {
    const out: Dict = {}
    for (const key of Object.keys(section.schema.properties ?? {})) out[key] = values[key]
    return out
  }
  const sectionValue = values[section.key]
  return sectionValue && typeof sectionValue === "object" && !Array.isArray(sectionValue)
    ? { ...(sectionValue as Dict) }
    : {}
}

function mergeSection(values: Dict, section: SectionSchema, formData: Dict): Dict {
  if (section.key === "__general") return { ...values, ...formData }
  return { ...values, [section.key]: formData }
}

function isDirty(a: unknown, b: unknown): boolean {
  return JSON.stringify(a ?? null) !== JSON.stringify(b ?? null)
}

function SectionForm({
  section,
  snapshot,
  draft,
  onDraftChange,
  onSave,
  saving,
}: {
  section: SectionSchema
  snapshot: SettingsSnapshot
  draft: Dict
  onDraftChange: (sectionKey: string, formData: Dict) => void
  onSave: (section: SectionSchema, formData: Dict) => void
  saving: boolean
}) {
  const displaySchema = useMemo(
    () => stripSchemaExtensions(resolveDropdownOptions(section.schema, draft)),
    [section.schema, draft],
  )
  const uiSchema = useMemo<UiSchema>(
    () => buildUiSchema(section.schema, snapshot.masked, section.key === "__general" ? "" : section.key),
    [section.schema, snapshot.masked, section.key],
  )
  const formData = sectionValues(draft, section)
  const original = sectionValues(snapshot.values, section)
  const dirty = isDirty(formData, original)
  const disabled = !snapshot.writable || saving

  return (
    <div className="rounded-xl border bg-card p-4 sm:p-5">
      <h3 className="text-base font-semibold tracking-tight">{section.title}</h3>
      {section.description && (
        <p className="mt-1 text-sm leading-relaxed text-muted-foreground">{section.description}</p>
      )}
      <div className="mt-4">
        <Form
          schema={displaySchema}
          uiSchema={uiSchema}
          formData={formData}
          validator={validator}
          widgets={{ secret: SecretWidget, json: JsonWidget }}
          disabled={disabled}
          noHtml5Validate
          onChange={({ formData: next }) => onDraftChange(section.key, (next ?? {}) as Dict)}
          onSubmit={({ formData: next }) => onSave(section, (next ?? {}) as Dict)}
        >
          <div className="flex justify-end pt-2">
            <Button type="submit" disabled={disabled || !dirty}>
              {saving ? "Saving…" : "Save changes"}
            </Button>
          </div>
        </Form>
      </div>
    </div>
  )
}

export function Settings() {
  const [available] = useState(settingsAvailable)
  const [snapshot, setSnapshot] = useState<SettingsSnapshot | null>(null)
  const [draft, setDraft] = useState<Dict | null>(null)
  const [loading, setLoading] = useState(available)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [savedNotice, setSavedNotice] = useState(false)
  const [saving, setSaving] = useState(false)
  const inflight = useRef<AbortController | null>(null)

  const load = useCallback(async () => {
    inflight.current?.abort()
    const ctrl = new AbortController()
    inflight.current = ctrl
    const timer = window.setTimeout(() => ctrl.abort(), REQUEST_TIMEOUT_MS)
    try {
      const next = await fetchSettings(ctrl.signal)
      setSnapshot(next)
      setDraft(next.values)
      setLoadError(null)
    } catch (err) {
      if (!(err instanceof DOMException)) {
        setLoadError(err instanceof Error ? err.message : "Could not load settings")
      }
    } finally {
      window.clearTimeout(timer)
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!available) return
    // Deferred first fetch, matching use-keystone-data's first-tick shape.
    const first = window.setTimeout(() => void load(), 0)
    return () => {
      window.clearTimeout(first)
      inflight.current?.abort()
    }
  }, [available, load])

  const sections = useMemo(
    () => (snapshot ? splitSections(snapshot.schema) : []),
    [snapshot],
  )

  const handleDraftChange = useCallback((sectionKey: string, formData: Dict) => {
    setSavedNotice(false)
    setSaveError(null)
    setDraft((prev) => {
      if (!prev || !snapshot) return prev
      const section = sections.find((s) => s.key === sectionKey)
      if (!section) return prev
      return mergeSection(prev, section, formData)
    })
  }, [sections, snapshot])

  const handleSave = useCallback(
    async (section: SectionSchema, formData: Dict) => {
      if (!snapshot || !draft) return
      const merged = mergeSection(draft, section, formData)
      setSaving(true)
      setSaveError(null)
      setSavedNotice(false)
      const ctrl = new AbortController()
      const timer = window.setTimeout(() => ctrl.abort(), REQUEST_TIMEOUT_MS)
      try {
        const next = await saveSettings(merged, snapshot.revision, ctrl.signal)
        setSnapshot(next)
        setDraft(next.values)
        setSavedNotice(true)
      } catch (err) {
        if (!(err instanceof DOMException)) {
          setSaveError(err instanceof Error ? err.message : "Could not save settings")
        }
      } finally {
        window.clearTimeout(timer)
        setSaving(false)
      }
    },
    [snapshot, draft],
  )

  return (
    <section id="settings" className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold tracking-tight">Settings</h2>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-muted-foreground">
          Edit Keystone&apos;s configuration file from the dashboard. Forms are
          generated from the running build&apos;s settings schema, so new
          settings appear here automatically. Changes take effect only after
          Keystone restarts, and{" "}
          <code className="font-mono text-xs">KEYSTONE_*</code> environment
          variables override the file at startup. Anyone who can open this
          dashboard can change these settings.
        </p>
      </div>

      {!available && (
        <div className="rounded-xl border bg-card p-4 text-sm text-muted-foreground">
          Settings editing is available on the served dashboard, not in a saved
          snapshot or the sample-data demo.
        </div>
      )}

      {available && loading && (
        <div className="rounded-xl border bg-card p-4 text-sm text-muted-foreground">
          Loading settings…
        </div>
      )}

      {available && loadError && (
        <div className="rounded-xl border border-destructive/40 bg-destructive/5 p-4 text-sm">
          <p className="font-medium text-destructive">Could not load settings</p>
          <p className="mt-1 text-muted-foreground">{loadError}</p>
          <Button variant="outline" size="sm" className="mt-3" onClick={() => void load()}>
            Retry
          </Button>
        </div>
      )}

      {available && snapshot && draft && (
        <>
          {snapshot.warnings.length > 0 && (
            <div className="rounded-xl border bg-card p-4 text-sm leading-relaxed text-muted-foreground">
              <ul className="list-disc space-y-1 pl-5">
                {snapshot.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
              {snapshot.configPath && (
                <p className="mt-2 font-mono text-xs">Config file: {snapshot.configPath}</p>
              )}
            </div>
          )}
          {!snapshot.writable && (
            <div className="rounded-xl border bg-warning-soft p-4 text-sm text-warning">
              This config file is read-only here. Edit it directly on the host
              instead — for Docker Compose, that means the mounted file, since
              the container mount is read-only.
            </div>
          )}
          {saveError && (
            <div className="rounded-xl border border-destructive/40 bg-destructive/5 p-4 text-sm" role="alert">
              <p className="font-medium text-destructive">Could not save settings</p>
              <p className="mt-1 text-muted-foreground">{saveError}</p>
            </div>
          )}
          {savedNotice && (
            <div className="rounded-xl border bg-success-soft p-4 text-sm text-success" role="status">
              Saved. Restart Keystone for the changes to take effect.
            </div>
          )}
          <div className="space-y-4">
            {sections.map((section) => (
              <SectionForm
                key={section.key}
                section={section}
                snapshot={snapshot}
                draft={draft}
                onDraftChange={handleDraftChange}
                onSave={(s, formData) => void handleSave(s, formData)}
                saving={saving}
              />
            ))}
          </div>
        </>
      )}
    </section>
  )
}

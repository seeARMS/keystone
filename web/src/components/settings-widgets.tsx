import { useState } from "react"

import type { WidgetProps } from "@rjsf/utils"

import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { formatJsonObject, parseJsonObject } from "@/lib/settings"

/**
 * Secret fields (API keys, passwords): rendered as a password input. The
 * server returns "" for a saved value, so an empty submission keeps it;
 * the placeholder says so when the value is masked (saved).
 */
export function SecretWidget(props: WidgetProps) {
  const masked = Boolean(props.options?.masked)
  const value = typeof props.value === "string" ? props.value : ""
  return (
    <Input
      id={props.id}
      type="password"
      autoComplete="off"
      spellCheck={false}
      disabled={props.disabled}
      readOnly={props.readonly}
      required={props.required}
      value={value}
      placeholder={
        masked
          ? "Saved value — leave empty to keep it"
          : "Enter a value, or a ${VAR} reference where supported"
      }
      onChange={(event) => props.onChange(event.target.value)}
      onBlur={(event) => props.onBlur?.(props.id, event.target.value)}
      onFocus={(event) => props.onFocus?.(props.id, event.target.value)}
    />
  )
}

/**
 * Free-form JSON object editor (extra_body fields). The text is kept
 * locally; valid JSON is passed up as an object. Invalid JSON passes up
 * `null`, which fails the schema's object type so RJSF blocks the submit
 * and shows the field error, while the typed text stays in the box: the
 * render-time sync below only overwrites the text when a new valid
 * object value arrives (e.g. after a save reloads the snapshot).
 */
export function JsonWidget(props: WidgetProps) {
  const recordValue =
    props.value !== null && typeof props.value === "object" && !Array.isArray(props.value)
      ? (props.value as Record<string, unknown>)
      : {}
  const [text, setText] = useState(() => formatJsonObject(recordValue))
  const [error, setError] = useState<string | null>(null)
  // Adjust local text when a new object value arrives from above (React's
  // "adjusting state when a prop changes" pattern). Invalid input passes
  // up `null`, which never overwrites the text being typed.
  const [syncedValue, setSyncedValue] = useState<unknown>(props.value)
  if (props.value !== syncedValue) {
    setSyncedValue(props.value)
    if (props.value !== null && typeof props.value === "object" && !Array.isArray(props.value)) {
      setText(formatJsonObject(props.value))
      setError(null)
    }
  }

  return (
    <div className="space-y-1.5">
      <Textarea
        id={props.id}
        className="min-h-24 font-mono"
        spellCheck={false}
        disabled={props.disabled}
        readOnly={props.readonly}
        required={props.required}
        value={text}
        placeholder="{}"
        aria-invalid={error !== null}
        onChange={(event) => {
          const next = event.target.value
          setText(next)
          const parsed = parseJsonObject(next)
          if (parsed.ok) {
            setError(null)
            props.onChange(parsed.value)
          } else {
            setError(parsed.error)
            props.onChange(null)
          }
        }}
        onBlur={(event) => props.onBlur?.(props.id, event.target.value)}
        onFocus={(event) => props.onFocus?.(props.id, event.target.value)}
      />
      {error && (
        <p className="text-xs text-destructive" role="alert">
          Invalid JSON: {error}
        </p>
      )}
      <p className="text-xs text-muted-foreground">
        JSON object merged into the request body. Leave empty for no extra fields.
      </p>
    </div>
  )
}

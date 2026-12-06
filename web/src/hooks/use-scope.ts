import { useCallback, useState } from "react"

/** Whether the overview, instances and cameras cover every instance or only this one. */
export type Scope = "all" | "this"

const STORAGE_KEY = "keystone-scope"

function readScope(): Scope {
  try {
    if (window.localStorage.getItem(STORAGE_KEY) === "this") return "this"
  } catch {
    // Storage can be unavailable (private mode, file://); default to every instance.
  }
  return "all"
}

export function useScope(): [Scope, (next: Scope) => void] {
  const [scope, setScopeState] = useState<Scope>(readScope)
  const setScope = useCallback((next: Scope) => {
    setScopeState(next)
    try {
      window.localStorage.setItem(STORAGE_KEY, next)
    } catch {
      // Keep the choice for this visit only.
    }
  }, [])
  return [scope, setScope]
}

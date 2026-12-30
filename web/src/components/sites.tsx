import { Globe, Power } from "lucide-react"

import { useState, type FormEvent } from "react"

import { siteState } from "@/lib/sites"
import { SectionHead } from "@/components/services"
import { StatusDot } from "@/components/status"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import type { Site } from "@/lib/types"

function joinList(values: unknown[] | undefined): string {
  const items = (values ?? []).map((v) => String(v ?? "").trim()).filter(Boolean)
  return items.length ? items.join(", ") : "—"
}


const topologyInputs = [
  ["controller_host", "Protect console hostname or IP"],
  ["controller_ips", "Console IPs"],
  ["trusted_peers", "Adoption source IPs or CIDRs"],
  ["aliases", "Protect host aliases"],
  ["attach_mac", "AI Key discovery MAC"],
] as const

function listInput(form: FormData, name: string) {
  return String(form.get(name) ?? "").split(/[\s,]+/).filter(Boolean)
}

export function Sites({ sites, connected, canWrite, onSave, adminToken, onTokenChange, session, onLogin, onLogout }: {
  sites: Site[]
  connected?: Record<string, boolean>
  canWrite: boolean
  onSave: (id: string, patch: Partial<Site> | null, operation?: "create" | "edit") => Promise<void>
  adminToken: string
  onTokenChange: (token: string) => void
  session?: { username: string; role: string } | null
  onLogin?: (username: string, password: string) => Promise<void>
  onLogout?: () => void
}) {
  const [pending, setPending] = useState<string | null>(null)
  const [error, setError] = useState("")
  const [editor, setEditor] = useState<Site | null>(null)
  const [removing, setRemoving] = useState<string | null>(null)

  async function change(id: string, patch: Partial<Site> | null, operation?: "create" | "edit") {
    if (pending !== null) return
    setPending(id)
    setError("")
    try {
      await onSave(id, patch, operation)
      setEditor(null)
      setRemoving(null)
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Site update failed")
    } finally {
      setPending(null)
    }
  }

  function save(event: FormEvent<HTMLFormElement>, site: Site) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const patch: Partial<Site> = { mask_prefix: String(form.get("mask_prefix") ?? "").trim() }
    if (!site.topology_locked) {
      patch.controller_host = String(form.get("controller_host") ?? "").trim()
      patch.controller_ips = listInput(form, "controller_ips")
      patch.trusted_peers = listInput(form, "trusted_peers")
      patch.aliases = listInput(form, "aliases")
      patch.attach_mac = String(form.get("attach_mac") ?? "").trim()
    }
    const id = site.id || String(form.get("id") ?? "").trim()
    void change(id, patch, site.id ? "edit" : "create")
  }

  return (
    <section id="sites" className="scroll-mt-28">
      <SectionHead
        title="Sites"
        meta={sites.length && connected ? `${sites.filter((s) => siteState(s, connected) === "Connected").length} of ${sites.length} connected` : undefined}
      />
      {sites.length === 0 ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <Globe strokeWidth={1.75} />
            </EmptyMedia>
            <EmptyTitle>No remote sites</EmptyTitle>
            <EmptyDescription>
              Authorize site edits to add a remote Protect console.
            </EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : (
        <div className="overflow-hidden rounded-lg border bg-card">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-10 pl-4 text-xs font-medium text-muted-foreground">Site</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground sm:table-cell">Console</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground lg:table-cell">Mask</TableHead>
                <TableHead className="hidden h-10 text-xs font-medium text-muted-foreground lg:table-cell">Aliases</TableHead>
                <TableHead className="h-10 pr-4 text-right text-xs font-medium text-muted-foreground">AI Key connection</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {sites.map((site) => {
                const enabled = site.enabled !== false
                const state = siteState(site, connected)
                return (
                  <TableRow key={String(site.id)}>
                    <TableCell className="max-w-56 pl-4">
                      <div className="flex items-center gap-2.5">
                        <span className="grid size-4 place-items-center text-muted-foreground">
                          <Globe className="size-4" strokeWidth={1.75} />
                        </span>
                        <span className="truncate font-medium">{String(site.id)}</span>
                      </div>
                    </TableCell>
                    <TableCell className="hidden font-mono text-[13px] sm:table-cell">
                      {String(site.controller_host ?? "—")}
                    </TableCell>
                    <TableCell className="hidden text-[13px] lg:table-cell">
                      {String(site.mask_prefix ?? "") || "—"}
                    </TableCell>
                    <TableCell className="hidden text-[13px] text-muted-foreground lg:table-cell" title={`Aliases: ${joinList(site.aliases)}`}>
                      {joinList(site.aliases)}
                    </TableCell>
                    <TableCell className="pr-4 text-right">
                      <div className="flex items-center justify-end gap-2">
                        <StatusDot tone={state === "Connected" ? "ok" : "off"} />
                        <span className="text-[13px]">{state}</span>
                        {canWrite && site.controller_host && (
                          <Button variant="ghost" size="sm" disabled={pending !== null}
                            onClick={() => { setEditor(site); setRemoving(null); setError("") }}>
                            Edit
                          </Button>
                        )}
                        {canWrite && site.removable && (
                          <Button variant="ghost" size="sm" disabled={pending !== null}
                            onClick={() => { setRemoving(site.id); setEditor(null); setError("") }}>
                            Remove
                          </Button>
                        )}
                        {canWrite && (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-7 gap-1.5 px-2 text-[13px]"
                            disabled={pending !== null}
                            onClick={() => void change(site.id, { enabled: !enabled }, "edit")}
                          >
                            <Power className="size-3.5" strokeWidth={1.75} />
                            {pending === site.id ? "Saving…" : enabled ? "Disable" : "Enable"}
                          </Button>
                        )}
                      </div>
                    </TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        </div>
      )}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {session ? (
          <>
            <span className="text-xs text-muted-foreground">
              Signed in as <span className="font-medium text-foreground">{session.username}</span>
            </span>
            {onLogout && (
              <Button variant="ghost" size="sm" className="h-7 px-2 text-xs" onClick={onLogout}>
                Sign out
              </Button>
            )}
          </>
        ) : (
          <LoginForm onLogin={onLogin} adminToken={adminToken} onTokenChange={onTokenChange} />
        )}
      </div>
      {canWrite && (
        <div className="mt-3 space-y-3">
          <Button size="sm" disabled={pending !== null}
            onClick={() => { setEditor({ id: "" }); setRemoving(null); setError("") }}>
            Add site
          </Button>
          {editor && (
            <form key={editor.id} className="space-y-3 rounded-lg border bg-card p-4"
              onSubmit={(event) => save(event, editor)}>
              <h3 className="font-medium">{editor.id ? `Edit ${editor.id}` : "Add a Protect site"}</h3>
              <p className="text-sm text-muted-foreground">
                {editor.topology_locked
                  ? "Topology is locked while adoption is active or when credentials are managed in config.yaml."
                  : "Enter addresses reachable through your site tunnel. Separate multiple addresses or aliases with commas."}
              </p>
              <div className="grid gap-3 sm:grid-cols-2">
                {!editor.id && (
                  <label className="grid gap-1 text-sm">
                    Site ID
                    <input name="id" required pattern="[a-z0-9._\-]{1,64}" maxLength={64}
                      className="rounded-md border bg-background px-2 py-1.5" />
                  </label>
                )}
                {topologyInputs.map(([name, label]) => {
                  const value = editor[name]
                  return (
                    <label key={name} className="grid gap-1 text-sm">
                      {label}
                      <input name={name} required={name === "controller_host"} disabled={editor.topology_locked}
                        defaultValue={Array.isArray(value) ? value.join(", ") : value}
                        className="rounded-md border bg-background px-2 py-1.5 disabled:opacity-60" />
                    </label>
                  )
                })}
                <label className="grid gap-1 text-sm">
                  Camera label prefix
                  <input name="mask_prefix" maxLength={32} defaultValue={editor.mask_prefix}
                    className="rounded-md border bg-background px-2 py-1.5" />
                </label>
              </div>
              <div className="flex gap-2">
                <Button type="submit" size="sm" disabled={pending !== null}>Save site</Button>
                <Button type="button" size="sm" variant="outline" disabled={pending !== null}
                  onClick={() => setEditor(null)}>Cancel</Button>
              </div>
            </form>
          )}
          {removing && (
            <div className="space-y-2 rounded-lg border bg-card p-4">
              <p className="text-sm">Remove the saved topology for <strong>{removing}</strong>?</p>
              <div className="flex gap-2">
                <Button size="sm" variant="destructive" disabled={pending !== null}
                  onClick={() => void change(removing, null, "edit")}>Remove site</Button>
                <Button size="sm" variant="outline" disabled={pending !== null}
                  onClick={() => setRemoving(null)}>Cancel</Button>
              </div>
            </div>
          )}
          {sites.some((site) => !site.adopted && site.enabled !== false) && (
            <details className="text-sm text-muted-foreground">
              <summary className="cursor-pointer font-medium text-foreground">Adopt a remote AI Key</summary>
              <ol className="mt-2 list-decimal space-y-1 pl-5">
                <li>Verify the tunnel routes and the console source IP that Keystone sees. Route the remote console’s adoption and readoption requests to <code>/api/sites/SITE_ID/adopt</code> and <code>/api/sites/SITE_ID/readopt</code> on Keystone.</li>
                <li>With a discovery MAC configured, run <code>keystone announce --site SITE_ID --target aikey --port UDP_PORT</code> using the site console’s discovery port.</li>
                <li>In the remote console, open UniFi Protect → UniFi Devices and adopt the AI Key. Connected appears after Keystone verifies the site’s control session.</li>
              </ol>
              <p className="mt-2">Configure per-site API keys and TLS fingerprints in <code>config.yaml</code>.</p>
            </details>
          )}
        </div>
      )}
      {error && <p role="alert" className="mt-2 text-xs text-destructive">{error}</p>}
    </section>
  )
}

function LoginForm({ onLogin, adminToken, onTokenChange }: {
  onLogin?: (username: string, password: string) => Promise<void>
  adminToken: string
  onTokenChange: (token: string) => void
}) {
  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)

  async function submit(event: React.FormEvent) {
    event.preventDefault()
    if (!onLogin || !username || !password) return
    setBusy(true)
    setError("")
    try {
      await onLogin(username, password)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed")
    } finally {
      setBusy(false)
    }
  }

  if (onLogin) {
    return (
      <form onSubmit={submit} className="flex flex-wrap items-center gap-2">
        <input
          type="text"
          autoComplete="username"
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          placeholder="Username"
          className="h-7 w-32 rounded-md border bg-background px-2 text-xs outline-none focus-visible:ring-2 focus-visible:ring-ring"
        />
        <input
          type="password"
          autoComplete="current-password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          placeholder="Password"
          className="h-7 w-32 rounded-md border bg-background px-2 text-xs outline-none focus-visible:ring-2 focus-visible:ring-ring"
        />
        <Button type="submit" variant="outline" size="sm" disabled={busy} className="h-7 px-3 text-xs">
          {busy ? "Signing in…" : "Sign in"}
        </Button>
        {error && <span className="text-xs text-destructive">{error}</span>}
      </form>
    )
  }

  return (
    <>
      <label className="text-xs text-muted-foreground" htmlFor="site-admin-token">
        Admin token
      </label>
      <input
        id="site-admin-token"
        type="password"
        autoComplete="off"
        spellCheck={false}
        value={adminToken}
        onChange={(event) => onTokenChange(event.target.value)}
        placeholder="web.admin_token"
        className="h-7 w-48 rounded-md border bg-background px-2 font-mono text-xs outline-none focus-visible:ring-2 focus-visible:ring-ring"
      />
      <span className="text-xs text-muted-foreground">
        {adminToken
          ? "Site edits require a valid token over HTTPS or loopback."
          : "Set web.admin_token on the server, then paste it here to enable site edits."}
      </span>
    </>
  )
}

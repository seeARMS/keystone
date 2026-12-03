import { readFileSync } from "node:fs"
import path from "node:path"
import type { Plugin } from "vite"

export const licenseReport = "dashboard-licenses.json"
const marker = "<!--keystone:third-party-notices-->"

interface LicenseEntry {
  name: string
  version?: string
  text?: string
}

// Vite reports the JavaScript module graph. CSS imports and inlined font
// binaries are processed separately. Vite and Rolldown inject runtime helpers.
const assetLicenses = {
  "@fontsource-variable/geist": ["LICENSE"],
  "@fontsource-variable/geist-mono": ["LICENSE"],
  tailwindcss: ["LICENSE"],
  "tw-animate-css": ["LICENSE"],
  shadcn: ["LICENSE.md"],
  rolldown: ["LICENSE", "THIRD-PARTY-LICENSE"],
  vite: ["LICENSE.md"],
}

export function dashboardNotices(): Plugin {
  return {
    name: "dashboard-notices",
    apply: "build",
    generateBundle: {
      order: "post",
      handler(_, bundle) {
        const report = bundle[licenseReport]
        const html = bundle["index.html"]
        if (report?.type !== "asset" || html?.type !== "asset" || !String(html.source).includes(marker)) {
          throw new Error("Missing dashboard license report or HTML insertion point")
        }

        const entries: LicenseEntry[] = JSON.parse(String(report.source))
        for (const [name, files] of Object.entries(assetLicenses)) {
          const dir = path.join(import.meta.dirname, "node_modules", name)
          const { version } = JSON.parse(readFileSync(path.join(dir, "package.json"), "utf8"))
          let text = files.map(file => readFileSync(path.join(dir, file), "utf8").trim()).join("\n\n")
          // Only the Vite module-preload polyfill ships to the browser.
          if (name === "vite") text = text.split("\n# Licenses of bundled dependencies")[0]
          entries.push({ name, version, text })
        }

        // Tailwind Preflight incorporates modern-normalize. See
        // sindresorhus/modern-normalize@076c61bd806ba4770a8d766d8e63903e4fb0dfa6.
        entries.push({
          name: "modern-normalize (Tailwind Preflight)",
          text: readFileSync(path.join(import.meta.dirname, "licenses/modern-normalize.txt"), "utf8"),
        })

        const groups = new Map<string, string[]>()
        for (const entry of entries) {
          // The 2.3.8 tarball omits the MIT license. The fallback is from
          // theKashey/react-remove-scroll-bar@8ca9ba5ea52de03308fe8ced94f7b159a44d28ff.
          if (!entry.text && entry.name === "react-remove-scroll-bar" && entry.version === "2.3.8") {
            entry.text = readFileSync(path.join(import.meta.dirname, "licenses/react-remove-scroll-bar-2.3.8.txt"), "utf8")
          }
          if (!entry.text?.trim()) throw new Error(`Missing license text for ${entry.name}@${entry.version}`)
          const text = entry.text.trim().replaceAll("\r\n", "\n")
          const names = groups.get(text) ?? []
          names.push(entry.version ? `${entry.name}@${entry.version}` : entry.name)
          groups.set(text, names)
        }

        const notices = Array.from(groups, ([text, names]) => `${names.join(", ")}\n\n${text}`).join("\n\n---\n\n")
        const escaped = notices.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
        html.source = String(html.source).replace(marker, () => `<details id="third-party-notices">
  <summary>Third-party notices</summary>
  <pre>${escaped}</pre>
</details>`)
        delete bundle[licenseReport]
      },
    },
  }
}

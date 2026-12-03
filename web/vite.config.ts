/// <reference types="vitest/config" />
import path from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"
import { viteSingleFile } from "vite-plugin-singlefile"
import { dashboardNotices, licenseReport } from "./dashboard-notices.ts"

// The dashboard ships inside the Python package as ONE self-contained HTML file
// (no CDN, no extra routes): src/keystone/ui/index.html. Keystone injects the
// initial JSON payload at <!--keystone:initial-data--> when serving it.
const keystone = process.env.KEYSTONE_URL ?? "http://127.0.0.1:8088"

export default defineConfig({
  plugins: [react(), tailwindcss(), dashboardNotices(), viteSingleFile({ removeViteModuleLoader: true })],
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname, "./src") },
  },
  publicDir: false,
  build: {
    outDir: path.resolve(import.meta.dirname, "../src/keystone/ui"),
    emptyOutDir: true,
    reportCompressedSize: false,
    license: { fileName: licenseReport },
  },
  server: {
    proxy: {
      "/api": { target: keystone, changeOrigin: true },
      "/healthz": { target: keystone, changeOrigin: true },
    },
  },
  test: {
    include: ["src/**/*.test.ts"],
    environment: "node",
  },
})

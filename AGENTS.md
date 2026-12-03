# Keystone Agent Guide

Operational and development rules for working in this repository.

## Development workflow

- **Work on branches/PRs targeting `main`.** Do not commit unreviewed work directly to production.
- **Simplify before committing:** after writing code and before every commit, run the `simplify` skill (the built-in `/simplify` in Claude Code; `.agents/skills/simplify/SKILL.md` for Codex and other agents). It covers reuse, simplification, efficiency, and altitude. on your changes. Then run the checks below.
- **Run local checks before pushing:**
  - Python: `ruff check src tests` and `pytest -q`
  - Dashboard (`web/`): whenever files under `web/` change, run `npm run typecheck && npm run lint && npm test && npm run build` inside `web/` and commit the updated `src/keystone/ui/index.html` bundle.
- **Keep `ram_tags.txt` mappings valid:** every tag emitted into Protect `ramTags` or `keyTags` must exist verbatim in `src/keystone/data/ram_tags.txt` (enforced by `tests/test_search.py`).
- **Keep this repo open-source-safe:** never commit private LAN/VLAN IPs, hostnames, MAC addresses, credentials, keys, tokens, or personal environment details into tracked files. Use RFC 5737 documentation IPs (`192.0.2.x`) in examples.

## Deploying to production (mandatory)

Multiple workstations and agents may work on this repository concurrently. **Never push local working trees, tarballs, or `rsync` copies directly into a production host or edit `/opt/keystone` directly.**

Always deploy strictly through GitHub `origin/main`:

1. Merge your changes into `main` (rebasing/merging cleanly if `origin/main` moved) and wait for GitHub Actions CI (`lint-and-test` + `dashboard`) to pass.
2. Trigger the target host's locked deployer (`keystone-deploy`), which:
   - serializes concurrent deploys with `flock`,
   - pulls directly from `origin/main` using a read-only deploy key,
   - enforces monotonic fast-forward ordering (so a stale workstation can never overwrite a newer deploy),
   - extracts into an immutable release directory, syncs dependencies when `pyproject.toml` changes (preserving `onnxruntime-openvino`), swaps the `current` symlink atomically, restarts the service, and auto-rolls back if health checks fail.
3. For target-host SSH/container coordinates and rollback commands, consult your infrastructure guide (e.g. a sibling `homeserver/AGENTS.md` or a gitignored `AGENTS.local.md` if present).

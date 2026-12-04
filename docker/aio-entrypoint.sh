#!/usr/bin/env bash
# Runs PostgreSQL (Protect's Find Anything database) and Keystone in one container.
# Starts as root to prepare /data, then runs each as its own user. If either exits,
# the container stops so its restart policy brings both back.
set -euo pipefail

: "${KEYSTONE_CONTROLLER_HOST:?Set KEYSTONE_CONTROLLER_HOST to your UniFi Protect controller IP address.}"
trusted_peer_rules=$(python3 -I -m keystone.peer_networks)
SOCKET_DIR=/run/postgresql

as_postgres() { setpriv --reuid=postgres --regid=postgres --init-groups -- "$@"; }
pg() { as_postgres psql -h "$SOCKET_DIR" -v ON_ERROR_STOP=1 -qtA "$@"; }

install -d -m 0700 -o keystone -g keystone "$KEYSTONE_STATE_DIR"
install -d -m 0700 -o postgres -g postgres "$PGDATA"
install -d -m 0755 -o postgres -g postgres "$SOCKET_DIR"
if [ ! -f "$KEYSTONE_CONFIG" ]; then
  # Template fields (KEYSTONE_* variables) override what this file says.
  install -m 0640 -o root -g keystone /app/config.example.yaml "$KEYSTONE_CONFIG"
  echo "Wrote $KEYSTONE_CONFIG for settings the container template doesn't cover."
fi

if [ ! -s "$PGDATA/PG_VERSION" ]; then
  echo "Creating the Find Anything database in $PGDATA"
  as_postgres initdb -D "$PGDATA" --encoding=UTF8 --locale=C.UTF-8 \
    --auth-local=peer --auth-host=scram-sha-256 >/dev/null
  as_postgres openssl req -new -x509 -days 3650 -nodes -subj "/CN=keystone-postgres" \
    -out "$PGDATA/server.crt" -keyout "$PGDATA/server.key" 2>/dev/null
  chmod 600 "$PGDATA/server.key"
  cat >>"$PGDATA/postgresql.conf" <<EOF
# Keystone: Protect connects over TLS on 5432 for Find Anything.
listen_addresses = '*'
unix_socket_directories = '$SOCKET_DIR'
ssl = on
ssl_min_protocol_version = 'TLSv1.2'
EOF
fi

# Rewritten on every start to pick up changes to the controller and trusted peers.
case "$KEYSTONE_CONTROLLER_HOST" in
  */*) cidr=$KEYSTONE_CONTROLLER_HOST ;;
  *:*) cidr=$KEYSTONE_CONTROLLER_HOST/128 ;;
  *) cidr=$KEYSTONE_CONTROLLER_HOST/32 ;;
esac
{
  cat <<EOF
local   all             postgres                                peer
local   all             keystone                                peer
hostssl unifi-protect   unifi-protect   $cidr   scram-sha-256
EOF
  [ -z "$trusted_peer_rules" ] || printf '%s\n' "$trusted_peer_rules"
} >"$PGDATA/pg_hba.conf"
chown postgres:postgres "$PGDATA/pg_hba.conf"

as_postgres postgres -D "$PGDATA" &
pg_pid=$!
until as_postgres pg_isready -q -h "$SOCKET_DIR"; do
  kill -0 "$pg_pid" 2>/dev/null || { echo "PostgreSQL failed to start." >&2; exit 1; }
  sleep 1
done
if [ "$(pg -c "SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'")" != 1 ]; then
  pg -f /app/docker/init-protect-db.sql
fi
# Keystone sets the password Protect rotates for unifi-protect by entering that role,
# so the runtime role is a member with SET only: no CREATEROLE and no ADMIN.
pg <<'EOF'
SET client_min_messages = warning;
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'keystone') THEN
    CREATE ROLE keystone LOGIN;
  END IF;
  IF EXISTS (
    SELECT 1
      FROM pg_auth_members m
      JOIN pg_roles r ON r.oid = m.roleid
      JOIN pg_roles u ON u.oid = m.member
     WHERE r.rolname = 'unifi-protect' AND u.rolname = 'keystone'
  ) THEN
    EXECUTE 'REVOKE "unifi-protect" FROM keystone CASCADE';
  END IF;
END $$;
ALTER ROLE keystone NOCREATEROLE;
GRANT "unifi-protect" TO keystone WITH ADMIN FALSE, INHERIT FALSE, SET TRUE;
EOF

# Use the host's numeric device groups even if the container has no matching names.
dri_gids=()
for device in /dev/dri/renderD* /dev/dri/card*; do
  [ -c "$device" ] || continue
  if gid=$(stat -Lc '%g' "$device"); then
    dri_gids+=("$gid")
  fi
done
keystone_groups=--init-groups
if (( ${#dri_gids[@]} )); then
  existing_gids=$(id -G keystone)
  gids=$(printf '%s\n' "${dri_gids[@]}" "$existing_gids" | tr ' ' '\n' | sort -un | paste -sd, -)
  keystone_groups="--groups=$gids"
fi

# Resolve container-only vision defaults on every start. The YAML stays editable
# and adding a URL later takes effect without undoing a persisted setting.
setpriv --reuid=keystone --regid=keystone "$keystone_groups" -- python3 - <<'PY' &
import os
from pathlib import Path

import yaml

provider = os.environ.get("KEYSTONE_VISION_PROVIDER", "").strip().lower()

if not os.environ.get("KEYSTONE_VISION_BASE_URL") and provider != "disabled":
    config = yaml.safe_load(Path(os.environ["KEYSTONE_CONFIG"]).read_text(encoding="utf-8")) or {}
    vision = config.get("vision") or {}
    file_url = vision.get("base_url")
    is_example_url = file_url == "http://192.0.2.20:11434"
    has_custom_url = bool(file_url) and not is_example_url
    effective_provider = provider or str(vision.get("provider") or "ollama").strip().lower()
    if effective_provider != "disabled" and not has_custom_url:
        cloud_url = {
            "openai": "https://api.openai.com",
            "anthropic": "https://api.anthropic.com",
        }.get(effective_provider)
        if cloud_url:
            os.environ["KEYSTONE_VISION_BASE_URL"] = cloud_url
        elif effective_provider == "openai-compatible" or (
            effective_provider == "ollama" and is_example_url
        ):
            os.environ["KEYSTONE_VISION_PROVIDER"] = "disabled"
            print("Vision is disabled. Set a vision server URL to enable event descriptions.", flush=True)

os.execvp("keystone", ["keystone", "run"])
PY
ks_pid=$!

stop_all() {
  kill -TERM "$ks_pid" 2>/dev/null || true
  wait "$ks_pid" 2>/dev/null || true
  as_postgres pg_ctl -D "$PGDATA" -m fast -w stop >/dev/null 2>&1 || true
}
trap 'stop_all; exit 0' TERM INT

status=0
wait -n "$pg_pid" "$ks_pid" || status=$?
echo "A process exited (status $status); stopping the container." >&2
stop_all
exit "$status"

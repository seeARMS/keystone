#!/usr/bin/env bash
# Install or update Keystone on Debian 13+ or Ubuntu 24.04+, such as a Proxmox LXC
# container or a VM. Run it as root on that machine:
#
#   bash -c "$(curl -fsSL https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/install.sh)"
#
# It installs PostgreSQL with pgvector for Find Anything, Keystone in /opt/keystone,
# its settings in /etc/keystone/config.yaml, and a `keystone` systemd service. Run it
# again to update: it keeps your config, database and state.
#
# Optional environment variables:
#   KEYSTONE_CONTROLLER_IP    UniFi Protect's IPv4 address (asked for on first install)
#   KEYSTONE_VISION_BASE_URL  Ollama or OpenAI-compatible URL (empty disables event descriptions)
#   KEYSTONE_OLLAMA_URL       Fallback for KEYSTONE_VISION_BASE_URL when unset
#   KEYSTONE_REF              Git tag or branch to install (default: the newest release)
#   KEYSTONE_SRC              Install from this local checkout instead of GitHub
set -euo pipefail

REPO_URL=https://github.com/seeARMS/keystone.git
APP_DIR=/opt/keystone
SRC_DIR=$APP_DIR/src
VENV=$APP_DIR/venv
CONFIG=/etc/keystone/config.yaml
UNIT=/etc/systemd/system/keystone.service
# Keystone runs as the `keystone` user and connects over the local socket as the
# `keystone` role to set the password Protect rotates for its search database
# (device.sync_postgres_password). PostgreSQL only lets a role with CREATEROLE and
# ADMIN on `unifi-protect` do that, so the role is not a superuser but can take over
# `unifi-protect`.
ADMIN_URL="postgresql:///postgres?host=/var/run/postgresql"

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

ask() {  # ask PROMPT: prints the answer, read from the terminal
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -p "$1" answer </dev/tty
  printf '%s' "$answer"
}

# write_if_changed DEST MODE OWNER: replace DEST with stdin; succeeds only if it changed.
write_if_changed() {
  local tmp
  tmp=$(mktemp)
  cat >"$tmp"
  if [ -f "$1" ] && cmp -s "$tmp" "$1"; then
    rm -f "$tmp"
    return 1
  fi
  install -m "$2" -o "${3%:*}" -g "${3#*:}" "$tmp" "$1"
  rm -f "$tmp"
}

write_config() {
  local controller vision_url contents
  controller=${KEYSTONE_CONTROLLER_IP:-$(ask "UniFi Protect controller IPv4 address: ")}
  "$VENV/bin/python" -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$controller" 2>/dev/null ||
    die "Enter a single IPv4 address for the Protect controller (got '$controller')."
  vision_url=${KEYSTONE_VISION_BASE_URL-${KEYSTONE_OLLAMA_URL-$(ask "Ollama or OpenAI-compatible URL for event descriptions, e.g. http://192.0.2.20:11434 (Enter to disable descriptions for now): ")}}
  case "$vision_url" in "" | http://* | https://*) ;; *) die "The vision server URL must start with http:// or https://." ;; esac

  contents=$("$VENV/bin/python" - "$SRC_DIR/config.example.yaml" "$controller" "$vision_url" <<'PY'
import re
import sys
from pathlib import Path

import yaml

template, controller, vision_url = sys.argv[1:]
contents = Path(template).read_text(encoding="utf-8")
vision_field, vision_value = "provider", "disabled"
if vision_url:
    vision_field = "base_url"
    vision_value = yaml.safe_dump(vision_url, default_style='"', width=float("inf")).strip()
for section, field, value in (
    ("controller", "host", f'"{controller}"'),
    ("vision", vision_field, vision_value),
):
    contents, count = re.subn(
        rf"(?m)^({section}:\n(?:  .*\n)*?  {field}:) .+$",
        lambda match: f"{match[1]} {value}",
        contents,
    )
    if count != 1:
        sys.exit(f"Could not set {section}.{field} from {template}.")
print(contents, end="")
PY
  )
  mkdir -p "$(dirname "$CONFIG")"
  printf '%s\n' "$contents" | write_if_changed "$CONFIG" 0640 root:keystone
}

pg() { (cd / && runuser -u postgres -- psql -v ON_ERROR_STOP=1 -qtA "$@"); }

[ "$(id -u)" -eq 0 ] || die "Run this as root."
# shellcheck source=/dev/null
. /etc/os-release
case "${ID:-}:${VERSION_ID:-}" in
  debian:1[3-9]* | debian:[2-9][0-9]* | ubuntu:2[4-9].* | ubuntu:[3-9][0-9].*) ;;
  *) die "Keystone needs Debian 13+ or Ubuntu 24.04+ (this is ${PRETTY_NAME:-unknown})." ;;
esac
say "Installing packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# Debian creates the PostgreSQL cluster in the system locale, which a fresh container
# often leaves as C (SQL_ASCII). Protect's search database needs UTF-8.
mkdir -p /etc/postgresql-common/createcluster.d
echo "initdb_options = '--encoding=UTF8 --locale=C.UTF-8'" >/etc/postgresql-common/createcluster.d/keystone.conf
# ssl-cert first, so the PostgreSQL cluster is created with its TLS certificate.
apt-get install -y -qq --no-install-recommends ssl-cert >/dev/null
apt-get install -y -qq --no-install-recommends \
  ca-certificates curl ffmpeg git postgresql python3 python3-venv >/dev/null
# Protect connects to port 5432, so use the cluster there.
read -r pg_major pg_cluster < <(pg_lsclusters --no-header | awk '$3 == 5432 {print $1, $2; exit}') ||
  die "No PostgreSQL cluster uses port 5432, which Protect connects to. See: pg_lsclusters"
apt-get install -y -qq --no-install-recommends "postgresql-$pg_major-pgvector" >/dev/null

say "Installing Keystone"
id keystone >/dev/null 2>&1 ||
  useradd --system --home-dir /var/lib/keystone --no-create-home --shell /usr/sbin/nologin keystone
mkdir -p "$APP_DIR"
if [ -n "${KEYSTONE_SRC:-}" ]; then
  rm -rf "$SRC_DIR"
  cp -a "$KEYSTONE_SRC" "$SRC_DIR"
else
  ref=${KEYSTONE_REF:-$(GIT_TERMINAL_PROMPT=0 git ls-remote --tags --refs "$REPO_URL" 'v*' |
    sed 's|.*refs/tags/||' | sort -V | tail -n1 || true)}
  ref=${ref:-main}
  if [ -d "$SRC_DIR/.git" ]; then
    git -C "$SRC_DIR" fetch --quiet --depth 1 origin "$ref"
    git -C "$SRC_DIR" checkout --quiet --force FETCH_HEAD
  else
    rm -rf "$SRC_DIR"
    git clone --quiet --depth 1 --branch "$ref" "$REPO_URL" "$SRC_DIR"
  fi
fi
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --quiet --disable-pip-version-check --upgrade "${SRC_DIR}[mqtt]"

if [ ! -f "$CONFIG" ]; then
  say "Writing $CONFIG"
  write_config
fi

# Settings this script manages for Keystone; config.yaml can't override them.
write_if_changed "$UNIT" 0644 root:root <<EOF || true
[Unit]
Description=Keystone, a virtual AI Key and AI Port for UniFi Protect
Documentation=https://github.com/seeARMS/keystone
After=network-online.target postgresql.service
Wants=network-online.target postgresql.service

[Service]
User=keystone
Group=keystone
Environment=KEYSTONE_CONFIG=$CONFIG
Environment=KEYSTONE_STATE_DIR=/var/lib/keystone
Environment=KEYSTONE_DEVICE_SYNC_POSTGRES_PASSWORD=true
Environment="KEYSTONE_DEVICE_POSTGRES_ADMIN_URL=$ADMIN_URL"
ExecStart=$VENV/bin/keystone run
Restart=on-failure
RestartSec=5
StateDirectory=keystone
StateDirectoryMode=0700
# Binds the AI Port's adoption port, 443, without running as root.
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
EOF

# Read settings back through Keystone's own loader with a clean environment so shell
# KEYSTONE_* variables can't differ from what the systemd unit will actually load.
read -r controller web_host web_port web_enabled vision_provider < <(env -i PATH="$PATH" KEYSTONE_CONFIG="$CONFIG" "$VENV/bin/python" -c '
from keystone.config import load_config
c = load_config()
print(c.controller.host, c.web.bind_host or "127.0.0.1", c.web.port, int(c.web.enabled), c.vision.provider.lower())
') || die "Could not read $CONFIG."

say "Setting up PostgreSQL $pg_major/$pg_cluster for Find Anything"
pg_conf=/etc/postgresql/$pg_major/$pg_cluster
restart_pg=false
write_if_changed "$pg_conf/conf.d/keystone.conf" 0644 postgres:postgres <<'EOF' && restart_pg=true
# Managed by Keystone's install.sh. Protect connects over TLS on 5432 for Find Anything.
listen_addresses = '*'
ssl = on
ssl_min_protocol_version = 'TLSv1.2'
ssl_cert_file = '/etc/ssl/certs/ssl-cert-snakeoil.pem'
ssl_key_file = '/etc/ssl/private/ssl-cert-snakeoil.key'
EOF
case "$controller" in
  */*) cidr=$controller ;;
  *:*) cidr=$controller/128 ;;
  *[!0-9.]*) cidr=$controller ;;  # a hostname
  *) cidr=$controller/32 ;;
esac
{
  sed '/^# BEGIN keystone/,/^# END keystone/d' "$pg_conf/pg_hba.conf"
  printf '%s\n' "# BEGIN keystone: managed by install.sh from controller.host. Add other rules outside this block." \
    "hostssl unifi-protect   unifi-protect   $cidr   scram-sha-256" \
    "# END keystone"
} | write_if_changed "$pg_conf/pg_hba.conf" 0640 postgres:postgres && restart_pg=true
if $restart_pg; then
  systemctl restart "postgresql@$pg_major-$pg_cluster"
fi
if [ "$(pg -c "SELECT 1 FROM pg_database WHERE datname = 'unifi-protect'")" != 1 ]; then
  [ "$(pg -c 'SHOW server_encoding')" = UTF8 ] ||
    die "PostgreSQL cluster $pg_major/$pg_cluster isn't UTF-8. Recreate it with: pg_dropcluster --stop $pg_major $pg_cluster && pg_createcluster --locale C.UTF-8 --start $pg_major $pg_cluster"
  pg -f "$SRC_DIR/docker/init-protect-db.sql"
fi
pg <<'EOF'
SET client_min_messages = warning;
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'keystone') THEN
    CREATE ROLE keystone LOGIN CREATEROLE;
  END IF;
END $$;
GRANT "unifi-protect" TO keystone WITH ADMIN TRUE, INHERIT FALSE, SET FALSE;
EOF

say "Starting Keystone (the first start downloads about 1.6 GB of models)"
systemctl daemon-reload
systemctl enable --quiet keystone
systemctl restart keystone
pid=$(systemctl show -p MainPID --value keystone)
case "$web_host" in 0.0.0.0 | :: | "") web_host=127.0.0.1 ;; esac
healthy=false
for _ in $(seq 450); do  # up to 15 minutes, for the model download on slow links
  sleep 2
  [ "$(systemctl show -p MainPID --value keystone)" = "$pid" ] || break  # it exited
  if [ "$web_enabled" = 1 ]; then
    curl -fsS -o /dev/null "http://$web_host:$web_port/healthz" 2>/dev/null && healthy=true && break
  elif systemctl is-active --quiet keystone; then
    healthy=true && break
  fi
done

ip=$(hostname -I | awk '{print $1}')
version=$("$VENV/bin/keystone" --version)
if ! $healthy; then
  journalctl -u keystone -n 20 --no-pager || true
  die "$version is installed but didn't start. Check controller.host in $CONFIG, then: journalctl -u keystone -f"
fi
say "$version is running on $ip"
if [ "$vision_provider" = disabled ]; then
  echo "Event descriptions are disabled. Find Anything and detections work without a vision server."
  echo "To enable descriptions later, set vision.provider, vision.base_url, and vision.model in $CONFIG."
else
  echo "Confirm vision.model in $CONFIG. For an OpenAI-compatible server, set vision.provider to openai-compatible."
fi
cat <<EOF

Next:
  1. In UniFi Protect, open UniFi Devices and adopt the AI Key named "keystone".
  2. Optional: set aiport.enabled: true in $CONFIG to pair ONVIF cameras.

Apply config changes: systemctl restart keystone
Dashboard: ssh -L 8088:127.0.0.1:8088 root@$ip, then open http://127.0.0.1:8088
Logs:      journalctl -u keystone -f
Update:    run this script again.
EOF

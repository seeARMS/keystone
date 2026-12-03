#!/bin/sh
set -eu

# Generate a self-signed TLS certificate for PostgreSQL so UniFi Protect 7.3+
# can connect over TLS (hostssl) on TCP 5432, while restricting the postgres
# admin role to localhost and unifi-protect to the controller and any trusted peers.
if [ -z "${KEYSTONE_CONTROLLER_IP:-}" ]; then
  echo "ERROR: KEYSTONE_CONTROLLER_IP must be set (e.g. 192.168.1.1 or 192.168.1.1/32)." >&2
  exit 1
fi
trusted_peer_rules=
if [ -n "${KEYSTONE_CONTROLLER_TRUSTED_PEERS:-}" ]; then
  trusted_peer_rules=$(python3 -I -m keystone.peer_networks)
fi

if ! command -v openssl >/dev/null 2>&1; then
  echo "ERROR: openssl is required to generate PostgreSQL TLS certificates." >&2
  exit 1
fi

openssl req -new -x509 -days 3650 -nodes \
  -subj "/CN=keystone-postgres" \
  -out "$PGDATA/server.crt" \
  -keyout "$PGDATA/server.key"
chmod 600 "$PGDATA/server.key"
chown postgres:postgres "$PGDATA/server.crt" "$PGDATA/server.key"

cat >> "$PGDATA/postgresql.conf" <<'EOF'
ssl = on
ssl_min_protocol_version = 'TLSv1.2'
ssl_cert_file = 'server.crt'
ssl_key_file = 'server.key'
EOF

cat > "$PGDATA/pg_hba.conf" <<'EOF'
local   all             all                                     trust
host    all             postgres        127.0.0.1/32            scram-sha-256
host    all             postgres        ::1/128                 scram-sha-256
EOF

# Support one or more comma-separated IPv4/IPv6 addresses or CIDRs (useful across VLANs).
OLD_IFS=$IFS
IFS=','
count=0
for raw in $KEYSTONE_CONTROLLER_IP; do
  entry=$(printf '%s' "$raw" | tr -d '[:space:]')
  [ -n "$entry" ] || continue
  case "$entry" in
    *[!0-9a-fA-F.:/]*)
      echo "ERROR: Invalid KEYSTONE_CONTROLLER_IP entry: $entry" >&2
      exit 1
      ;;
  esac
  case "$entry" in
    */*) cidr="$entry" ;;
    *:*) cidr="${entry}/128" ;;
    *)   cidr="${entry}/32" ;;
  esac
  printf 'hostssl unifi-protect   unifi-protect   %-23s scram-sha-256\n' "$cidr" >> "$PGDATA/pg_hba.conf"
  count=$((count + 1))
done
IFS=$OLD_IFS

if [ "$count" -eq 0 ]; then
  echo "ERROR: KEYSTONE_CONTROLLER_IP contained no valid entries." >&2
  exit 1
fi

[ -z "$trusted_peer_rules" ] || printf '%s\n' "$trusted_peer_rules" >> "$PGDATA/pg_hba.conf"

cat >> "$PGDATA/pg_hba.conf" <<'EOF'
host    all             all             0.0.0.0/0               reject
host    all             all             ::/0                    reject
EOF

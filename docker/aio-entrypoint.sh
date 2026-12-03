#!/usr/bin/env bash
# Runs PostgreSQL (Protect's Find Anything database) and Keystone in one container.
# Starts as root to prepare /data, then runs each as its own user. If either exits,
# the container stops so its restart policy brings both back.
set -euo pipefail

: "${KEYSTONE_CONTROLLER_HOST:?Set KEYSTONE_CONTROLLER_HOST to your UniFi Protect controller IP address.}"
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

# Rewritten on every start, so a new KEYSTONE_CONTROLLER_HOST takes effect.
case "$KEYSTONE_CONTROLLER_HOST" in
  */*) cidr=$KEYSTONE_CONTROLLER_HOST ;;
  *:*) cidr=$KEYSTONE_CONTROLLER_HOST/128 ;;
  *) cidr=$KEYSTONE_CONTROLLER_HOST/32 ;;
esac
cat >"$PGDATA/pg_hba.conf" <<EOF
local   all             postgres                                peer
local   all             keystone                                peer
hostssl unifi-protect   unifi-protect   $cidr   scram-sha-256
EOF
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
# Keystone sets the password Protect rotates for unifi-protect. PostgreSQL only lets a
# role with CREATEROLE and ADMIN on unifi-protect do that; it is not a superuser.
pg <<'EOF'
SET client_min_messages = warning;
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'keystone') THEN
    CREATE ROLE keystone LOGIN CREATEROLE;
  END IF;
END $$;
GRANT "unifi-protect" TO keystone WITH ADMIN TRUE, INHERIT FALSE, SET FALSE;
EOF

setpriv --reuid=keystone --regid=keystone --init-groups -- keystone run &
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

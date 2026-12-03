#!/bin/sh
set -eu

# Reject invalid peers before initdb creates PG_VERSION. A restart after that
# point would otherwise skip the init scripts, including pg_hba.conf setup.
case "${1:-}" in
  postgres|-*)
    if [ -n "${KEYSTONE_CONTROLLER_TRUSTED_PEERS:-}" ]; then
      python3 -I -m keystone.peer_networks >/dev/null
    fi
    ;;
esac

exec docker-entrypoint.sh "$@"

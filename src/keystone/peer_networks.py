"""Validate trusted peer networks for Keystone and the Docker PostgreSQL images."""

from __future__ import annotations

import os
import re
import sys
from ipaddress import IPv4Network, IPv6Address, IPv6Network, ip_network


def parse_peer_network(value: str) -> IPv4Network | IPv6Network:
    address, slash, prefix = value.partition("/")
    if address.startswith("[") and address.endswith("]") and ":" in address:
        address = address[1:-1]
    literal = address + slash + prefix
    # Require numeric prefixes and unscoped addresses. The result is also used in pg_hba.conf.
    if not re.fullmatch(r"[0-9a-fA-F:.]+(?:/[0-9]{1,3})?", literal):
        raise ValueError("expected an IP address or CIDR")
    network = ip_network(literal, strict=False)
    if (
        isinstance(network, IPv6Network)
        and (mapped := IPv6Address(address).ipv4_mapped) is not None
    ):
        if network.prefixlen <= 96:
            raise ValueError("IPv4-mapped CIDRs must be narrower than /96")
        network = IPv4Network((mapped, network.prefixlen - 96), strict=False)
    if network.prefixlen == 0:
        raise ValueError("wildcard /0 networks are not allowed")
    return network


def normalize_trusted_peers(value: str | list[str]) -> list[str]:
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, list) or any(not isinstance(entry, str) for entry in value):
        raise ValueError("expected a list or comma-separated string of IP addresses or CIDRs")

    peers = []
    for raw in value:
        entry = raw.strip()
        if not entry:
            continue
        try:
            peers.append(str(parse_peer_network(entry)))
        except ValueError as exc:
            raise ValueError(f"invalid entry {entry!r}: {exc}") from exc
    return peers


if __name__ == "__main__":
    # Validate the entire list before returning rules to either Docker entrypoint.
    var = "KEYSTONE_CONTROLLER_TRUSTED_PEERS"
    try:
        peers = normalize_trusted_peers(os.environ.get(var, ""))
    except ValueError as exc:
        sys.exit(f"ERROR: {var}: {exc}")
    for peer in peers:
        print(f"hostssl unifi-protect   unifi-protect   {peer}   scram-sha-256")

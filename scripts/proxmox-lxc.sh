#!/usr/bin/env bash
# Create a Debian 13 LXC container on a Proxmox VE host and install Keystone in it.
# Run it as root in the Proxmox host's shell:
#
#   bash -c "$(curl -fsSL https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/proxmox-lxc.sh)"
#
# It asks for your UniFi Protect controller's IP and an optional vision server URL,
# creates the container (2 cores, 4 GiB RAM, 16 GiB disk) and runs scripts/install.sh inside it.
# To update Keystone later, run install.sh again inside the container.
#
# Optional environment variables:
#   KEYSTONE_CTID     Container ID (default: the next free ID)
#   KEYSTONE_STORAGE  Storage for the root disk (default: local-lvm, else the first that holds containers)
#   KEYSTONE_BRIDGE   Network bridge (default: vmbr0)
#   KEYSTONE_VLAN     VLAN tag (default: none)
#   KEYSTONE_IP       Static IPv4 address in CIDR form, e.g. 192.0.2.50/24 (default: DHCP)
#   KEYSTONE_GATEWAY  Gateway for a static address
#   KEYSTONE_CONTROLLER_IP and KEYSTONE_REF are passed to install.sh.
#   KEYSTONE_VISION_BASE_URL  Ollama or OpenAI-compatible URL (empty disables event descriptions)
#   KEYSTONE_OLLAMA_URL       Fallback for KEYSTONE_VISION_BASE_URL when unset
set -euo pipefail

INSTALL_URL=https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/install.sh

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

ask() {  # ask PROMPT: prints the answer, read from the terminal
  [ -r /dev/tty ] || die "No terminal to ask on. Set the KEYSTONE_* variables described at the top of this script."
  local answer
  read -r -p "$1" answer </dev/tty
  printf '%s' "$answer"
}

first_storage() {  # first_storage CONTENT PREFERRED: an active storage for CONTENT
  local all
  all=$(pvesm status --content "$1" | awk 'NR > 1 && $3 == "active" {print $1}')
  grep -x "$2" <<<"$all" || head -n1 <<<"$all"
}

command -v pct >/dev/null || die "Run this on a Proxmox VE host. Inside a container or VM, use install.sh instead."
[ "$(id -u)" -eq 0 ] || die "Run this as root."

ctid=${KEYSTONE_CTID:-$(pvesh get /cluster/nextid)}
storage=${KEYSTONE_STORAGE:-$(first_storage rootdir local-lvm)}
template_storage=$(first_storage vztmpl local)
[ -n "$storage" ] || die "No active storage holds containers. Set KEYSTONE_STORAGE."
[ -n "$template_storage" ] || die "No active storage holds container templates."

controller=${KEYSTONE_CONTROLLER_IP:-$(ask "UniFi Protect controller IPv4 address: ")}
python3 -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$controller" 2>/dev/null ||
  die "Enter a single IPv4 address for the Protect controller (got '$controller')."
vision_url=${KEYSTONE_VISION_BASE_URL-${KEYSTONE_OLLAMA_URL-$(ask "Ollama or OpenAI-compatible URL for event descriptions, e.g. http://192.0.2.20:11434 (Enter to disable descriptions for now): ")}}
case "$vision_url" in "" | http://* | https://*) ;; *) die "The vision server URL must start with http:// or https://." ;; esac

say "Downloading the Debian 13 template"
pveam update >/dev/null
template=$(pveam available --section system | awk '{print $2}' |
  grep -E "^debian-13-standard_.*_$(dpkg --print-architecture)\.tar\.zst$" | sort -V | tail -n1)
[ -n "$template" ] || die "Proxmox's template list has no Debian 13 image."
pveam list "$template_storage" | grep -q "$template" || pveam download "$template_storage" "$template" >/dev/null

say "Creating container $ctid on $storage"
net="name=eth0,bridge=${KEYSTONE_BRIDGE:-vmbr0},ip=${KEYSTONE_IP:-dhcp}"
net+="${KEYSTONE_GATEWAY:+,gw=$KEYSTONE_GATEWAY}${KEYSTONE_VLAN:+,tag=$KEYSTONE_VLAN}"
pct create "$ctid" "$template_storage:vztmpl/$template" \
  --hostname keystone --unprivileged 1 --features nesting=1 --onboot 1 \
  --cores 2 --memory 4096 --swap 512 --rootfs "$storage:16" --net0 "$net" \
  --tags keystone --description "Keystone, a virtual AI Key and AI Port for UniFi Protect: https://github.com/seeARMS/keystone" >/dev/null
pct start "$ctid"
for _ in $(seq 30); do
  pct exec "$ctid" -- getent hosts deb.debian.org >/dev/null 2>&1 && break
  sleep 2
done
pct exec "$ctid" -- getent hosts deb.debian.org >/dev/null 2>&1 ||
  die "Container $ctid has no network. Check its bridge, VLAN and DHCP, then run install.sh inside it."

say "Installing Keystone in container $ctid"
installer=$(mktemp)
curl -fsSL "$INSTALL_URL" -o "$installer"
pct push "$ctid" "$installer" /root/keystone-install.sh --perms 0755
rm -f "$installer"
pct exec "$ctid" -- env KEYSTONE_CONTROLLER_IP="$controller" KEYSTONE_VISION_BASE_URL="$vision_url" \
  ${KEYSTONE_REF:+KEYSTONE_REF="$KEYSTONE_REF"} bash /root/keystone-install.sh
echo "To update Keystone later, open the container (pct enter $ctid) and run the install.sh one-liner from the README."

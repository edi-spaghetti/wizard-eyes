#!/bin/bash
# Makes this Mac a farm workstation (planner/workstations.py). The planner
# serves it with the placeholders filled in; run as the person, no admin:
#   curl -fsSL https://<planner>/ws/<join>/join.sh | bash
# It: moves this Mac onto the farm's Tailscale network when it isn't on it
# (a single-use key tagged tag:workstation: it can reach only the planner),
# lets the farm PC in over SSH (its key, only from its Tailscale address),
# waits for Remote Login, installs Lima (VMs) in your home folder, then tells
# the planner. The farm's owner approves it on their side.
set -euo pipefail

PLANNER='@@PLANNER@@'
JOIN='@@JOIN@@'
PUBKEY='@@PUBKEY@@'
FROM='@@FROM@@'
LIMA_VERSION='@@LIMA_VERSION@@'
LIMA_SHA_ARM64='@@LIMA_SHA_ARM64@@'
LIMA_SHA_X86_64='@@LIMA_SHA_X86_64@@'
AUTHKEY='@@AUTHKEY@@'       # ('' : the planner has no Tailscale OAuth client)
TAILNET='@@TAILNET@@'       # the farm tailnet's DNS suffix ('' with no key)
HOST_DIR="$HOME/wizard-eyes-host"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\n!! %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || die "this script is for a Mac (Linux and Windows workstations come later)"
ARCH=$(uname -m)
case "$ARCH" in arm64|x86_64) ;; *) die "unknown machine type $ARCH" ;; esac

# 1. Tailscale: this Mac's address on it (the farm PC reaches it there)
TS=""
for c in tailscale /Applications/Tailscale.app/Contents/MacOS/Tailscale; do
  if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then TS="$c"; break; fi
done
[ -n "$TS" ] || die "Tailscale isn't installed: get it from the App Store, sign in, then run this again"
IP=$("$TS" ip -4 2>/dev/null | head -1 || true)
[ -n "$IP" ] || die "Tailscale isn't on: open it, sign in, then run this again"

# 1b. onto the farm's tailnet: the farm PC can't reach a Mac that only has it
# shared (shares go one way)
suffix() { "$TS" status --json 2>/dev/null | grep -o '"MagicDNSSuffix": *"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/'; }
if [ -n "$TAILNET" ] && [ "$(suffix)" != "$TAILNET" ]; then
  [ -n "$AUTHKEY" ] || die "this Mac is on another Tailscale network and the planner made no key to join the farm's"
  say "Moving this Mac onto the farm's Tailscale network (as a workstation: it reaches only the planner)"
  echo "   Your own Tailscale account stays in Tailscale's menu; switching back to it cuts the farm off from this Mac."
  KF=$(mktemp); chmod 600 "$KF"; printf '%s' "$AUTHKEY" > "$KF"
  HN=$(scutil --get LocalHostName 2>/dev/null || hostname -s)
  if ! "$TS" login --auth-key="file:$KF" --hostname="$HN" >/dev/null; then
    rm -f "$KF"; die "Tailscale didn't take the farm's key (it runs out an hour after this script was fetched: press the button again)"
  fi
  rm -f "$KF"
  for _ in $(seq 1 30); do
    [ "$(suffix)" = "$TAILNET" ] && IP=$("$TS" ip -4 2>/dev/null | head -1 || true) && [ -n "$IP" ] && break
    sleep 2
  done
  [ "$(suffix)" = "$TAILNET" ] && [ -n "$IP" ] || die "this Mac didn't come up on the farm's Tailscale network"
fi
say "Tailscale address: $IP"

# 2. the farm PC's SSH key (only from its Tailscale address)
mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh"
touch "$HOME/.ssh/authorized_keys"; chmod 600 "$HOME/.ssh/authorized_keys"
LINE="from=\"$FROM\" $PUBKEY"
KEYBODY=$(printf '%s' "$PUBKEY" | awk '{print $2}')
if grep -qF "$KEYBODY" "$HOME/.ssh/authorized_keys"; then
  say "the farm PC's key is there already"
else
  printf '%s\n' "$LINE" >> "$HOME/.ssh/authorized_keys"
  say "the farm PC's key added (it works only from $FROM)"
fi

# 3. Remote Login (SSH) on: the one switch that needs you
if ! nc -z -G 2 127.0.0.1 22 >/dev/null 2>&1; then
  say "Turn on Remote Login: System Settings > General > Sharing > Remote Login (opening it now)"
  echo "   (allow access for: your user, or all users)"
  open "x-apple.systempreferences:com.apple.Sharing-Settings.extension" 2>/dev/null || true
  for _ in $(seq 1 100); do
    nc -z -G 2 127.0.0.1 22 >/dev/null 2>&1 && break
    sleep 3
  done
  nc -z -G 2 127.0.0.1 22 >/dev/null 2>&1 || die "Remote Login is still off: switch it on, then run this again"
fi
say "Remote Login is on"

# 4. Lima (the VMs), in your home folder: no admin
LIMACTL="$HOST_DIR/lima/bin/limactl"
if [ -x "$LIMACTL" ] && "$LIMACTL" --version 2>/dev/null | grep -q " $LIMA_VERSION\$"; then
  say "Lima $LIMA_VERSION is there already"
else
  say "installing Lima $LIMA_VERSION"
  if [ "$ARCH" = arm64 ]; then SHA=$LIMA_SHA_ARM64; else SHA=$LIMA_SHA_X86_64; fi
  TGZ="lima-$LIMA_VERSION-Darwin-$ARCH.tar.gz"
  TMP=$(mktemp -d)
  curl -fsSL -o "$TMP/$TGZ" "https://github.com/lima-vm/lima/releases/download/v$LIMA_VERSION/$TGZ"
  echo "$SHA  $TMP/$TGZ" | shasum -a 256 -c - >/dev/null || die "the Lima download didn't match its checksum"
  rm -rf "$HOST_DIR/lima"; mkdir -p "$HOST_DIR/lima"
  tar -xzf "$TMP/$TGZ" -C "$HOST_DIR/lima"
  rm -rf "$TMP"
  "$LIMACTL" --version >/dev/null || die "Lima didn't install"
fi

# 5. tell the planner
FREE=$(df -g "$HOME" | awk 'NR==2 {print $4}')
MEM=$(( $(sysctl -n hw.memsize) / 1073741824 ))
NAME=$(scutil --get ComputerName 2>/dev/null || hostname -s)
BODY=$(printf '{"user":"%s","ip":"%s","arch":"%s","computer":"%s","os":"%s","lima":"%s","ssh":true,"free_gb":"%s","memory_gb":"%s"}' \
  "$(id -un)" "$IP" "$ARCH" "$(printf '%s' "$NAME" | tr -d '"\\')" "$(sw_vers -productVersion)" "$LIMA_VERSION" "$FREE" "$MEM")
curl -fsS -X POST -H 'Content-Type: application/json' --data "$BODY" "$PLANNER/ws/$JOIN/checkin" >/dev/null \
  || die "the planner didn't take the check-in (the join may have run out: press the button again)"
say "Done: the farm's owner approves this Mac next; your planner page shows when."

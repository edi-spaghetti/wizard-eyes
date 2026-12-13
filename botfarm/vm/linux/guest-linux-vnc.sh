#!/bin/bash
# Runs as the VM's USER in a VirtualBox Linux VM (lib Enable-GuestVnc): a VNC server of the VM's own desktop (:0,
# LightDM's autologin session), so the planner can show the screen in its page ("Play on this phone", user
# 2026-12-13: as the remote Mac VMs already are, see guest-lima-desktop.sh).
#   wizardeyes-vnc  systemd user unit: x11vnc of :0 on port 5901, with a password, and only for the host
#                   (VirtualBox's NAT: the host's port forward arrives from 10.0.2.2; nothing else may connect,
#                   so not from the VPN tunnel either)
# The password comes in a file (made by the host, deleted here). Re-runnable; quick when nothing has changed.
# Prints 'VNC-OK' or 'VNC-FAILED: <why>'.
# usage: guest-linux-vnc.sh PASSWORD_FILE [HOST_IP]
set -u
fail() { echo "VNC-FAILED: $*"; exit 0; }
pwfile=${1:?password file}; host_ip=${2:-10.0.2.2}
[[ $host_ip =~ ^[0-9.]+$ ]] || fail "bad host address $host_ip"
pw=$(tr -d '\r\n' < "$pwfile"); rm -f "$pwfile"
[ -n "$pw" ] || fail 'empty password file'

if ! dpkg -s x11vnc >/dev/null 2>&1; then
    # (through the VM's VPN, as all its traffic)
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -q x11vnc >/dev/null 2>&1 || {
        sudo -n apt-get update -q >/dev/null 2>&1
        sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -q x11vnc >/dev/null 2>&1 ||
            fail 'apt-get install x11vnc failed'
    }
fi

mkdir -p ~/.vnc ~/.config/systemd/user
changed=0
# (the stored password only rewritten when it differs: x11vnc reads the file at each new connection)
if ! [ -f ~/.vnc/passwd ] || [ "$(x11vnc -showrfbauth ~/.vnc/passwd 2>/dev/null | grep -oP 'pass: \K.*')" != "$pw" ]; then
    x11vnc -storepasswd "$pw" ~/.vnc/passwd >/dev/null 2>&1 || fail 'x11vnc -storepasswd failed'
    chmod 600 ~/.vnc/passwd
    changed=1
fi
unset pw

u=~/.config/systemd/user/wizardeyes-vnc.service
# -repeat: x11vnc otherwise turns key auto-repeat off while a viewer is connected (a held key = one press)
# -allow: only the host (its NAT address); -noxdamage: VirtualBox's screen misses repaints with X DAMAGE
want=$(cat <<EOF
[Unit]
Description=Wizard Eyes: VNC of the desktop (:0) on port 5901, for the host only
[Service]
Environment=DISPLAY=:0
ExecStart=/usr/bin/x11vnc -display :0 -auth %h/.Xauthority -rfbport 5901 -rfbauth %h/.vnc/passwd -allow $host_ip -forever -shared -repeat -noxdamage -quiet
Restart=always
RestartSec=5
[Install]
WantedBy=default.target
EOF
)
if [ "$(cat "$u" 2>/dev/null)" != "$want" ]; then
    printf '%s\n' "$want" > "$u"
    changed=1
fi
uid=$(id -u)
export XDG_RUNTIME_DIR=/run/user/$uid DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$uid/bus
[ -S "/run/user/$uid/bus" ] || fail 'nobody is logged in to the desktop (no user session)'
systemctl --user daemon-reload
systemctl --user enable -q wizardeyes-vnc 2>/dev/null
if [ $changed = 1 ] || ! systemctl --user is-active -q wizardeyes-vnc; then
    systemctl --user restart wizardeyes-vnc
fi
for i in $(seq 20); do
    ss -ltn 2>/dev/null | grep -q ':5901 ' && { echo VNC-OK; exit 0; }
    sleep 0.5
done
fail "x11vnc is not listening: $(journalctl --user -u wizardeyes-vnc -n 3 --no-pager -q 2>&1 | tr '\n' ' ')"

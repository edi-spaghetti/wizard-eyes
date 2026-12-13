#!/bin/bash
# Runs as the VM's USER in a remote (Lima) Linux VM: its desktop, which a Lima VM doesn't have (it runs headless).
# systemd user units, started at boot without a login (linger):
#   wizardeyes-screen  Xvfb :0 at WIDTHxHEIGHT (the bots, Bolt and RuneLite use DISPLAY=:0 as in VirtualBox VMs)
#   wizardeyes-wm      xfwm4 on it (window frames, so RuneLite can be moved / maximised)
#   wizardeyes-vnc     x11vnc of :0 on the VM's own localhost:5901 only, with a password (Lima forwards it to
#                      its host's 127.0.0.1:5901; motherbear sees it through botfarm\remote-screen.ps1)
# The password comes in a file (made by the host, deleted here). Re-runnable.
# Prints 'DESKTOP-OK' or 'DESKTOP-FAILED: <why>'.
# usage: guest-lima-desktop.sh PASSWORD_FILE [WIDTHxHEIGHT]
set -u
fail() { echo "DESKTOP-FAILED: $*"; exit 0; }
pwfile=${1:?password file}; size=${2:-1920x1200}
[[ $size =~ ^[0-9]{3,5}x[0-9]{3,5}$ ]] || fail "bad screen size $size"
pw=$(tr -d '\r\n' < "$pwfile"); rm -f "$pwfile"
[ -n "$pw" ] || fail 'empty password file'

need=()
for p in xvfb xfwm4 x11vnc dbus-x11 xdotool x11-utils; do dpkg -s "$p" >/dev/null 2>&1 || need+=("$p"); done
if [ ${#need[@]} -gt 0 ]; then
    sudo -n apt-get update -q >/dev/null 2>&1
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -q "${need[@]}" >/dev/null 2>&1 ||
        fail "apt-get install ${need[*]} failed"
fi

mkdir -p ~/.vnc ~/.config/systemd/user
x11vnc -storepasswd "$pw" ~/.vnc/passwd >/dev/null 2>&1 || fail 'x11vnc -storepasswd failed'
chmod 600 ~/.vnc/passwd
unset pw
# (the engine's X library wants the file, even empty: Xvfb runs without X authorisation)
touch ~/.Xauthority

u=~/.config/systemd/user
# (units from the first trial, 2026-12-11: screen :1)
systemctl --user disable --now we-xvfb we-wm we-vnc >/dev/null 2>&1
rm -f $u/we-xvfb.service $u/we-wm.service $u/we-vnc.service
cat > $u/wizardeyes-screen.service <<EOF
[Unit]
Description=Wizard Eyes: the VM's screen (Xvfb :0)
[Service]
ExecStart=/usr/bin/Xvfb :0 -screen 0 ${size}x24 -nolisten tcp
Restart=always
[Install]
WantedBy=default.target
EOF
cat > $u/wizardeyes-wm.service <<'EOF'
[Unit]
Description=Wizard Eyes: window manager on :0
After=wizardeyes-screen.service
Requires=wizardeyes-screen.service
[Service]
Environment=DISPLAY=:0
ExecStartPre=/bin/sleep 1
ExecStart=/usr/bin/xfwm4 --compositor=off
Restart=always
[Install]
WantedBy=default.target
EOF
# (-repeat: x11vnc otherwise turns the X server's key auto-repeat off while a viewer is connected, and then a held
# key (space through RuneLite's dialogue, user 2026-12-13) is one press: the viewer's repeated presses are dropped)
cat > $u/wizardeyes-vnc.service <<'EOF'
[Unit]
Description=Wizard Eyes: VNC of :0 on localhost:5901
After=wizardeyes-screen.service
Requires=wizardeyes-screen.service
[Service]
ExecStartPre=/bin/sleep 1
ExecStart=/usr/bin/x11vnc -display :0 -localhost -rfbport 5901 -rfbauth %h/.vnc/passwd -forever -shared -repeat -quiet
Restart=always
[Install]
WantedBy=default.target
EOF
sudo -n loginctl enable-linger "$USER" || fail 'loginctl enable-linger failed'
export XDG_RUNTIME_DIR=/run/user/$(id -u)
systemctl --user daemon-reload
systemctl --user enable wizardeyes-screen wizardeyes-wm wizardeyes-vnc >/dev/null 2>&1
systemctl --user restart wizardeyes-screen wizardeyes-wm wizardeyes-vnc
sleep 3
for s in wizardeyes-screen wizardeyes-wm wizardeyes-vnc; do
    systemctl --user is-active -q $s || fail "$s did not start: $(journalctl --user -u $s -n 3 --no-pager -q 2>&1 | tr '\n' ' ')"
done
ss -ltn | grep -q '127.0.0.1:5901' || fail 'x11vnc is not listening on 127.0.0.1:5901'
echo "screen :0 $size, VNC on localhost:5901"
echo DESKTOP-OK

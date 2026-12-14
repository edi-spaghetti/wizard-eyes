#!/bin/bash
# Runs as ROOT in a new Linux bot VM, once Debian is installed (vm\new-linux-vm.ps1). The Linux side of the
# Windows lockdown + template software. Re-runnable.
#   - USER may use sudo without a password (guest control runs admin work with sudo -n; no one types it)
#   - LightDM logs USER in by itself; no screen saver, no screen lock, no blanking, no sleep
#   - no automatic updates (unattended-upgrades gone, apt's timers off): the VM changes only when we say
#   - Flathub + the Bolt launcher (com.adamcake.Bolt: Jagex accounts + RuneLite on Linux), system-wide
#   - nftables on at boot (the VPN lock is written later, by guest-linux-wireguard.sh)
# Prints 'SETUP-OK' or 'SETUP-FAILED: <why>'.
# usage: guest-linux-setup.sh USER
set -u
umask 022   # (guest control's sessions run with 077: files here must be readable, e.g. resolv.conf)
user=${1:?user}
fail() { echo "SETUP-FAILED: $*"; exit 0; }
export DEBIAN_FRONTEND=noninteractive
id "$user" >/dev/null 2>&1 || fail "no user $user"

# sudo without a password, for this user only
printf '%s ALL=(ALL:ALL) NOPASSWD: ALL\n' "$user" > /etc/sudoers.d/90-wizardeyes
chmod 440 /etc/sudoers.d/90-wizardeyes
visudo -cf /etc/sudoers.d/90-wizardeyes >/dev/null || { rm -f /etc/sudoers.d/90-wizardeyes; fail 'sudoers file rejected'; }

# auto-login on the desktop
groupadd -f autologin
usermod -aG autologin "$user"
mkdir -p /etc/lightdm/lightdm.conf.d
cat > /etc/lightdm/lightdm.conf.d/50-wizardeyes.conf <<EOF
[Seat:*]
autologin-user=$user
autologin-user-timeout=0
user-session=xfce
EOF

# no locking, no blanking, no sleep
apt-get purge -y -q light-locker xfce4-screensaver xscreensaver >/dev/null 2>&1
mkdir -p /etc/xdg/autostart
cat > /etc/xdg/autostart/wizardeyes-noblank.desktop <<'EOF'
[Desktop Entry]
Type=Application
Name=Wizard Eyes: screen never blanks
Exec=sh -c "xset s off; xset s noblank; xset -dpms"
NoDisplay=true
EOF
mkdir -p /etc/xdg/xfce4/xfconf/xfce-perchannel-xml
cat > /etc/xdg/xfce4/xfconf/xfce-perchannel-xml/xfce4-power-manager.xml <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<channel name="xfce4-power-manager" version="1.0">
  <property name="xfce4-power-manager" type="empty">
    <property name="dpms-enabled" type="bool" value="false"/>
    <property name="blank-on-ac" type="int" value="0"/>
    <property name="inactivity-on-ac" type="uint" value="0"/>
    <property name="lock-screen-suspend-hibernate" type="bool" value="false"/>
  </property>
</channel>
EOF
systemctl mask -q sleep.target suspend.target hibernate.target hybrid-sleep.target

# no dock: Xfce's second panel (bottom, auto-hidden) is a white strip over the game when hidden (user, 2026-12-04).
# The default layout a user gets at the first login: panels [1, 2] -> [1] (the first int 2 in the file is in that
# list). Users who already have one: Remove-GuestLinuxDock (BotFarm.psm1) at each bot start / hand play.
panel=/etc/xdg/xfce4/panel/default.xml
if [ -f "$panel" ] && sed -n '/name="panels"/,+3p' "$panel" | grep -q '<value type="int" value="2"/>'; then
    sed -i '0,/<value type="int" value="2"\/>/{/<value type="int" value="2"\/>/d}' "$panel"
fi

# no automatic updates
apt-get purge -y -q unattended-upgrades packagekit gnome-software >/dev/null 2>&1
systemctl disable -q --now apt-daily.timer apt-daily-upgrade.timer 2>/dev/null
systemctl mask -q apt-daily.service apt-daily-upgrade.service 2>/dev/null

# the software (the installer's pkgsel list has most of it; again here for an install made without it)
apt-get update -q >/dev/null 2>&1 || fail 'apt-get update failed'
# (x11vnc: the desktop in the planner page, guest-linux-vnc.sh)
apt-get install -y -q flatpak wireguard-tools nftables curl git sudo e2fsprogs x11vnc >/dev/null 2>&1 ||
    fail 'apt-get install flatpak wireguard-tools nftables curl git failed'
# what the engine builds against (its setup-linux.sh: tesserocr) or loads (Qt >= 6.5: libxcb-cursor0)
apt-get install -y -q libtesseract-dev libleptonica-dev pkg-config g++ libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-xinerama0 libxcb-xkb1 libegl1 libopengl0 >/dev/null 2>&1 ||
    fail 'apt-get install libtesseract-dev libleptonica-dev pkg-config g++ (+ Qt libraries) failed'
flatpak remote-add --system --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo || fail 'flathub not added'
if ! flatpak info --system com.adamcake.Bolt >/dev/null 2>&1; then
    flatpak install --system -y --noninteractive flathub com.adamcake.Bolt >/dev/null 2>&1 || fail 'Bolt (flatpak) not installed'
fi
systemctl enable -q nftables

echo "Bolt $(flatpak info --system com.adamcake.Bolt 2>/dev/null | sed -n 's/^ *Version: *//p')"
echo SETUP-OK

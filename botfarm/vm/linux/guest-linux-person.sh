#!/bin/bash
# Runs as ROOT in a new clone of the Linux template (vm\new-linux-vm.ps1 -CloneFrom): the Linux side of the
# Windows clone's answer file. The clone gets its own machine name and its own person (a user of its own,
# auto-logged-in, sudo without a password); the template's user goes after the restart (--remove).
# Each VM already has its own machine-id: the template's was emptied, systemd made a new one at first boot.
# Prints 'PERSON-OK' or 'PERSON-FAILED: <why>'.
# usage: guest-linux-person.sh USER "FULL NAME" PASSWORD_FILE HOSTNAME
#        guest-linux-person.sh --remove OLD_USER
set -u
umask 022   # (guest control's sessions run with 077: files here must be readable, e.g. resolv.conf)
fail() { echo "PERSON-FAILED: $*"; exit 0; }
if [ "${1:-}" = --remove ]; then
    old=${2:?old user}
    [ "$old" = "$SUDO_USER" ] && fail "won't remove $old: it is the user running this"
    if id "$old" >/dev/null 2>&1; then
        pkill -KILL -u "$old" 2>/dev/null; sleep 1
        userdel -r "$old" 2>/dev/null || userdel "$old" || fail "userdel $old failed"
    fi
    rm -f /etc/sudoers.d/91-wizardeyes-old
    echo "users: $(getent group sudo | cut -d: -f4)"
    echo PERSON-OK
    exit 0
fi
user=${1:?user}; full=${2:?full name}; pwfile=${3:?password file}; name=${4:?hostname}
[[ $user =~ ^[a-z]{3,15}$ ]] || fail "bad user name $user"
[[ $name =~ ^[A-Za-z0-9-]{3,15}$ ]] || fail "bad machine name $name"
pw=$(tr -d '\r\n' < "$pwfile"); rm -f "$pwfile"
[ -n "$pw" ] || fail 'empty password file'

if ! id "$user" >/dev/null 2>&1; then
    useradd -m -s /bin/bash -c "$full" "$user" || fail "useradd $user failed"
fi
printf '%s:%s\n' "$user" "$pw" | chpasswd || fail 'chpasswd failed'
pw=
groupadd -f autologin
for g in sudo autologin vboxsf audio video plugdev netdev; do getent group "$g" >/dev/null && usermod -aG "$g" "$user"; done
printf '%s ALL=(ALL:ALL) NOPASSWD: ALL\n' "$user" > /etc/sudoers.d/90-wizardeyes
chmod 440 /etc/sudoers.d/90-wizardeyes
# (the running template user keeps sudo until it is removed: guest control still runs as it until the restart)
printf '%s ALL=(ALL:ALL) NOPASSWD: ALL\n' "$SUDO_USER" > /etc/sudoers.d/91-wizardeyes-old
chmod 440 /etc/sudoers.d/91-wizardeyes-old
sed -i "s/^autologin-user=.*/autologin-user=$user/" /etc/lightdm/lightdm.conf.d/50-wizardeyes.conf

hostnamectl set-hostname "$name" || fail 'hostnamectl failed'
if grep -q '^127\.0\.1\.1' /etc/hosts; then sed -i "s/^127\.0\.1\.1.*/127.0.1.1\t$name/" /etc/hosts
else printf '127.0.1.1\t%s\n' "$name" >> /etc/hosts; fi
echo "machine $name, user $user ($full), machine-id $(cut -c1-8 /etc/machine-id)..."
echo PERSON-OK

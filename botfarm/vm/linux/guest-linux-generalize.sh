#!/bin/bash
# Runs as ROOT in the Linux template, last (vm\new-linux-vm.ps1 -Template): the Linux side of sysprep.
# Empties what must differ per VM (machine-id: systemd makes a new one at each clone's first boot; SSH host
# keys, if any), clears caches and logs, then powers off in the background. Prints 'GENERALIZE-OK' first.
set -u
umask 022   # (guest control's sessions run with 077: files here must be readable, e.g. resolv.conf)
apt-get clean -q
rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
journalctl --rotate -q 2>/dev/null; journalctl --vacuum-time=1s -q 2>/dev/null
rm -f /etc/ssh/ssh_host_* /var/lib/dhcp/*.leases /var/lib/NetworkManager/*.lease
truncate -s 0 /etc/machine-id
rm -f /var/lib/dbus/machine-id
for h in /root /home/*; do rm -f "$h/.bash_history"; done
echo GENERALIZE-OK
( sleep 3; systemctl poweroff ) >/dev/null 2>&1 &

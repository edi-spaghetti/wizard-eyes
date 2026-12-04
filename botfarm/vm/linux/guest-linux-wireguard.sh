#!/bin/bash
# Runs as ROOT in a Linux bot VM (lib Start-GuestVpn, provider "proton"): the Linux side of
# guest-wireguard.ps1. Puts the VM's Proton VPN WireGuard config in place and locks the VM's network to it.
#   - the config (copied in by the host, deleted here) goes to /etc/wireguard/TUNNEL.conf (root only).
#     AllowedIPs becomes 0.0.0.0/0 (IPv4 only): wg-quick then routes everything through the tunnel with
#     its fwmark rules, which leave the NAT's own subnet (the host at 10.0.2.2) reachable
#   - DNS: the config's DNS server (else Proton's 10.2.0.1) in /etc/resolv.conf, which NetworkManager
#     and DHCP may no longer change: names only ever go through the tunnel
#   - the lock (nftables, /etc/nftables.conf, loaded at boot): outbound is dropped by default; allowed
#     are loopback, the tunnel itself, WireGuard to the server's endpoint, the host and DHCP. A tunnel
#     that is down leaves the VM with no internet, never the real address
#   - wg-quick@TUNNEL enabled (it comes up at boot) and started; waits up to 40 s for a handshake
# Prints 'WG-OK <endpoint>' or 'WG-FAILED: <why>'. Re-runnable (a new config replaces the old).
# usage: guest-linux-wireguard.sh CONF_FILE [TUNNEL] [HOST_IP]
set -u
umask 022   # (guest control's sessions run with 077: files here must be readable, e.g. resolv.conf)
conf_in=${1:?config file}; tunnel=${2:-wizardeyes}; host_ip=${3:-10.0.2.2}
fail() { echo "WG-FAILED: $*"; exit 0; }
command -v wg-quick >/dev/null || fail 'wireguard-tools is not installed'
command -v nft >/dev/null || fail 'nftables is not installed'
[ -f "$conf_in" ] || fail "no config at $conf_in"
text=$(tr -d '\r' < "$conf_in")
rm -f "$conf_in"

address=$(grep -oP '^\s*Address\s*=\s*\K[0-9.]+(/[0-9]+)?' <<<"$text" | head -1)
[ -n "$address" ] || fail 'no IPv4 Address in the config'
endpoint=$(grep -oP '^\s*Endpoint\s*=\s*\K[0-9.]+:[0-9]+\s*$' <<<"$text" | head -1 | tr -d ' ')
[ -n "$endpoint" ] || fail 'the config needs an Endpoint = <IPv4>:<port>'
ep_ip=${endpoint%:*}; ep_port=${endpoint#*:}
grep -qP '^\s*PrivateKey\s*=' <<<"$text" || fail 'no PrivateKey in the config'
dns=$(grep -oP '^\s*DNS\s*=\s*\K[0-9.]+' <<<"$text" | head -1)
[ -n "$dns" ] || dns=10.2.0.1
text=$(sed -E -e 's|^(\s*AllowedIPs\s*=).*|\1 0.0.0.0/0|' -e "s|^(\s*Address\s*=).*|\1 $address|" -e '/^\s*DNS\s*=/d' <<<"$text")
# MTU 1280 unless the config says (vm10, 2026-12-04: wg-quick's 1420 through VirtualBox's NAT let DNS and plain
# HTTP through but no TLS, so the exit-address check and the game's login timed out; Windows' WireGuard picks
# a working one itself)
grep -qiE '^[[:space:]]*MTU[[:space:]]*=' <<<"$text" || text=$(sed -E '0,/^\s*\[Interface\]/s//[Interface]\nMTU = 1280/' <<<"$text")

# the tunnel down while things change (it is brought up again below)
systemctl stop "wg-quick@$tunnel" 2>/dev/null

install -d -m 700 /etc/wireguard
( umask 077; printf '%s\n' "$text" > "/etc/wireguard/$tunnel.conf" )

# the lock
cat > /etc/nftables.conf <<EOF
#!/usr/sbin/nft -f
# Wizard Eyes VPN lock (guest-linux-wireguard.sh): nothing leaves this VM but through the tunnel
flush ruleset
table inet wizardeyes_lock {
  chain output {
    type filter hook output priority filter; policy drop;
    oif "lo" accept
    oifname "$tunnel" accept
    ip daddr $ep_ip udp dport $ep_port accept
    ip daddr $host_ip accept
    udp sport 68 udp dport 67 accept
  }
}
EOF
nft -f /etc/nftables.conf || fail 'the nftables lock did not load'
systemctl enable -q nftables

# DNS through the tunnel only
mkdir -p /etc/NetworkManager/conf.d
printf '[main]\ndns=none\n' > /etc/NetworkManager/conf.d/90-wizardeyes-dns.conf
systemctl reload NetworkManager 2>/dev/null
chattr -i /etc/resolv.conf 2>/dev/null
rm -f /etc/resolv.conf
printf '# Wizard Eyes: the VPN DNS only (guest-linux-wireguard.sh)\nnameserver %s\n' "$dns" > /etc/resolv.conf
chattr +i /etc/resolv.conf 2>/dev/null
echo "lock: outbound dropped but for the tunnel, $ep_ip:$ep_port, $host_ip, DHCP; DNS $dns"

systemctl enable -q "wg-quick@$tunnel"
systemctl start "wg-quick@$tunnel" || fail "wg-quick@$tunnel did not start: $(journalctl -u "wg-quick@$tunnel" -n 5 --no-pager -q 2>&1 | tr '\n' ' ')"
for i in $(seq 40); do
    sleep 1
    hs=$(wg show "$tunnel" latest-handshakes 2>/dev/null | awk '{print $2}' | head -1)
    if [ -n "$hs" ] && [ "$hs" -gt 0 ]; then echo "WG-OK $endpoint"; exit 0; fi
done
fail "no handshake with $endpoint in 40 s"

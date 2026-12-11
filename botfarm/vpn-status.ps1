<#
The VPN of every running bot VM on this PC, as one line of JSON (the host agent asks every minute; the planner shows it
on each VM window's strip). It only looks: nothing is started or stopped.

    vpn-status.ps1 [-Vms wizard-eyes-vm*,...]
    {"wizard-eyes-vm10":{"state":"Connected","server":"UK#2","exit_ip":"...","lock":true,"leak":false}}

state   Connected (the tunnel is up and reaches the internet) / Connecting (up, no internet yet) / Disconnected /
        none (no config stored for this VM, no tunnel in it) / unknown (the VM didn't say)
server  Proton's name for the server, from the comment it writes in the config ("# UK#2"): where the VM appears to be
leak    the exit address is this PC's own
#>
param([string]$Vms = 'wizard-eyes-*')
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force -DisableNameChecking

$patterns = @($Vms -split ',' | Where-Object { $_ })
$running = @((Invoke-VBox @('list', 'runningvms')) -split "`r?`n" | ForEach-Object { if ($_ -match '^"(.+)" \{') { $Matches[1] } } |
    Where-Object { $n = $_; @($patterns | Where-Object { $n -like $_ }).Count })
$out = [ordered]@{}
if ($running) {
    $mine = try { (Invoke-RestMethod https://api.ipify.org -TimeoutSec 8).ToString().Trim() } catch { '' }
    Use-VmPassword {
        foreach ($vm in $running) {
            # (starting up: nothing in it answers yet)
            if (-not (Test-VmLoggedIn $vm)) { $out[$vm] = @{ state = 'unknown' }; continue }
            $conf = Get-StoredSecret (Get-VpnConfigTarget $vm)
            $server = Get-WireGuardServer $conf
            $s = try { Get-GuestVpnStatus $vm } catch { $null }
            $out[$vm] = if ($s) {
                @{ state = $s.state; server = $server; exit_ip = $s.exit_ip; lock = [bool]$s.lock
                   leak = [bool]($mine -and $s.exit_ip -eq $mine) }
            } elseif ($conf) { @{ state = 'unknown'; server = $server } } else { @{ state = 'none' } }
            $conf = $null
        }
    }
}
[Console]::Out.WriteLine(($out | ConvertTo-Json -Compress -Depth 4))

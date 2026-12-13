<#
Decommission a bot VM for good (the planner page's "Decommission" button; the host agent runs it for the planner's
vm_delete job; fine by hand too):

    vm-delete.ps1 -Vm wizard-eyes-vm5                                   # the VM, its disks and its VPN config
    vm-delete.ps1 -Vm wizard-eyes-vm5 -Account hongryheff -ForgetAccount # + the account's logins (a banned account)
    vm-delete.ps1 -Vm wizard-eyes-vm14 -KeepVpn                         # its VPN config kept for another VM

A remote VM (a Lima VM on a host of botfarm\hosts.ps1, e.g. the Mac) is shut down the same way, deleted on its host
with its disk (limactl delete), taken off the hosts register, and its VNC password deleted here (user, 2026-12-12).
-KeepVpn (user, 2026-12-12: "sometimes we want to reuse, sometimes not"): its WireGuard config stays in Credential
Manager and is listed in vpn-kept.json, for new-lima-vm.ps1 -VpnFrom.

The VM is shut down the usual way first (vm-control.ps1 stop: bots, game client and launcher closed, then Windows);
if that fails it is powered off (it is being thrown away). Then it is unregistered from VirtualBox with its disks
(a linked clone's own disk only: the template's base disk stays) and its WireGuard config (Credential Manager
wizard-eyes/vpn/<vm>) is deleted. -ForgetAccount also deletes the account's logins from Credential Manager
(wizard-eyes/jagex|mail|totp/<account>). Kept: its machine name and Windows user name (never given out again).
A template is never deleted here. A line per step; the last starts with OK or FAILED.
#>
param([Parameter(Mandatory)][string]$Vm,
      [string]$Account,
      [switch]$ForgetAccount,
      [switch]$KeepVpn)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force

function Say($text) { [Console]::Out.WriteLine(('{0} {1}' -f (Get-Date -Format 'HH:mm:ss'), $text)) }

# a generic credential deleted, if there is one (its secret never read or printed)
function Remove-Secret([string]$Target) {
    if ($null -eq (Get-StoredSecret $Target)) { return $false }
    $null = & cmdkey.exe "/delete:$Target" 2>&1
    if ($null -ne (Get-StoredSecret $Target)) { throw "couldn't delete $Target from Credential Manager" }
    $true
}

try {
    if ($Vm -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$') { throw "bad VM name: $Vm" }
    if ($Account -and $Account -notmatch '^[\w -]{1,12}$') { throw "bad account name: $Account" }
    $remote = Get-VmHost $Vm
    $info = if ($remote) { @{} } else { Get-VmInfo $Vm }
    if ($remote) {
        $status = Get-RemoteVmStatus $Vm
        if ($status -eq 'Running') {
            Use-VmPassword {
                $bot = (Invoke-Guest $Vm "systemctl --user list-units --state=active --no-legend 'wizardeyes-bot-*' 2>/dev/null | head -1" 60 -AllowFail) -join ' '
                if ("$bot".Trim()) { throw "a bot is running in $Vm ($("$bot".Trim())): stop it first" }
            }
            [void](Close-RemoteScreen $Vm)
            Say "shutting $Vm down on $($remote.Name)"
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'vm-control.ps1') -Vm $Vm -Action stop |
                ForEach-Object { Say "  $_" }
        }
        if ($status) {
            Say "deleting $Vm and its disk on $($remote.Name)"
            Invoke-Lima $remote @('delete', '--force', $Vm) -TimeoutSec 300 | Out-Null
            if (Get-RemoteVmStatus $Vm) { throw "Lima did not delete $Vm on $($remote.Name)" }
            Say "$Vm deleted"
        } else { Say "$Vm is not on $($remote.Name) (deleted already)" }
        & (Join-Path $PSScriptRoot 'hosts.ps1') -HostName $remote.Name -RemoveVm $Vm 6>$null | Out-Null
        if (Remove-Secret (Get-VncPasswordTarget $Vm)) { Say "its VNC password deleted" }
        Say "taken off $($remote.Name)'s VMs"
    } elseif (-not $info.ContainsKey('VMState')) {
        Say "$Vm is not in VirtualBox (deleted already)"
    } else {
        if (Test-VmTemplate $Vm) { throw "$Vm is a template: never decommissioned from here" }
        if ((Test-VmRunning $Vm) -and (Test-VmLoggedIn $Vm)) {
            # never over a running bot, whichever planner (or person) started it
            Use-VmPassword {
                $bot = if (Test-LinuxVm $Vm) {
                    (Invoke-Guest $Vm "systemctl --user list-units --state=active --no-legend 'wizardeyes-bot-*' 2>/dev/null | head -1" 60 -AllowFail) -join ' '
                } else {
                    (Invoke-Guest $Vm "(Get-ScheduledTask -TaskName 'WizardEyes*' -EA 0 | ? State -eq 'Running' | % TaskName) -join ' '" 60 -AllowFail) -join ' '
                }
                if ("$bot".Trim()) { throw "a bot is running in $Vm ($("$bot".Trim())): stop it first" }
            }
        }
        if (Test-VmRunning $Vm) {
            Say "shutting $Vm down"
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'vm-control.ps1') -Vm $Vm -Action stop |
                ForEach-Object { Say "  $_" }
            if (Test-VmRunning $Vm) {
                Say 'it did not shut down: powering it off'
                Invoke-VBox @('controlvm', $Vm, 'poweroff') -AllowFail | Out-Null
                $end = (Get-Date).AddSeconds(60)
                while (Test-VmRunning $Vm) {
                    if ((Get-Date) -gt $end) { throw "$Vm is still running" }
                    Start-Sleep 2
                }
            }
            Start-Sleep 3   # (the session lock goes a moment after the VM stops)
        }
        Say "deleting $Vm and its disks from VirtualBox"
        $out = Invoke-VBox @('unregistervm', $Vm, '--delete') -TimeoutSec 600 -AllowFail
        if ((Get-VmInfo $Vm).ContainsKey('VMState')) { throw "VirtualBox did not delete ${Vm}: $out" }
        Say "$Vm deleted"
    }
    if ($KeepVpn) {
        $conf = Get-StoredSecret (Get-VpnConfigTarget $Vm)
        if ($conf) {
            Add-KeptVpn $Vm (Get-WireGuardServer $conf)
            Say "its WireGuard config kept for another VM ($(Get-VpnConfigTarget $Vm), server $(Get-WireGuardServer $conf))"
        }
        $conf = $null
    } elseif (Remove-Secret (Get-VpnConfigTarget $Vm)) {
        Remove-KeptVpn $Vm
        Say "its WireGuard config deleted ($(Get-VpnConfigTarget $Vm)): delete the matching config on account.protonvpn.com too"
    }
    if ($Account -and $ForgetAccount) {
        foreach ($kind in 'jagex', 'mail', 'totp') {
            if (Remove-Secret "wizard-eyes/$kind/$Account") { Say "deleted wizard-eyes/$kind/$Account from Credential Manager" }
        }
    }
    Say "OK $Vm is decommissioned$(if ($KeepVpn) { ', VPN config kept' })$(if ($Account) { " (account $Account$(if ($ForgetAccount) { ', logins deleted' } else { ', logins kept' }))" })"
} catch {
    Say "FAILED $($_.Exception.Message)"
    exit 1
}

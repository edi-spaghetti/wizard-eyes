<#
Start or shut down one bot VM (the host agent runs it for the planner's
vm_start / vm_stop jobs; fine by hand too):

    vm-control.ps1 -Vm wizard-eyes-vm5 -Action start   # pinned to the fast cores, waits for the desktop
    vm-control.ps1 -Vm wizard-eyes-vm5 -Action stop    # bots, game client, launcher closed, then Windows (or Linux) shut down

A template is never started (it would run Windows setup in itself). Stop closes
the bot, RuneLite and the Jagex Launcher before Windows shuts down, so the game
never sees the VPN go. A line per step; the last starts with OK or FAILED.
#>
param([Parameter(Mandatory)][string]$Vm,
      [Parameter(Mandatory)][ValidateSet('start', 'stop')][string]$Action,
      [int]$Minutes = 4)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force

function Say($text) { [Console]::Out.WriteLine(('{0} {1}' -f (Get-Date -Format 'HH:mm:ss'), $text)) }

try {
    $info = Get-VmInfo $Vm
    if (-not $info.ContainsKey('VMState') -and (Repair-StuckVm $Vm)) {
        Say "$Vm was stuck at 'stopping' in VirtualBox (its process long gone): registered again, now off"
        $info = Get-VmInfo $Vm
    }
    if (-not $info.ContainsKey('VMState')) {
        if (Test-RemoteVm $Vm) { throw "no VM $Vm on $((Get-VmHost $Vm).Name) (or its host can't be reached)" }
        throw "no VM $Vm in VirtualBox (or VirtualBox can't lock it: see its state there)"
    }
    if (Test-VmTemplate $Vm) { throw "$Vm is a template: never start or stop it by hand" }
    $running = Test-VmRunning $Vm

    if ($Action -eq 'start') {
        if ($running) { Say "OK $Vm is already running"; exit }
        Say "starting $Vm"
        Start-FarmVm $Vm
        Say "waiting for $(if (Test-LinuxVm $Vm) { 'the desktop' } else { 'Windows' }) to be logged in"
        Wait-VmLoggedIn $Vm 6
        Say "OK $Vm is up"
        exit
    }

    if (-not $running) { Say "OK $Vm is off"; exit }
    if ((Test-LinuxVm $Vm) -and (Test-VmLoggedIn $Vm)) {
        # (Linux: the page's Stop VM, user 2026-12-04) the bots' units, RuneLite and Bolt closed first: the game never
        # sees the VPN go; then a clean poweroff
        Say 'closing the bots, the game client and the Bolt launcher'
        Use-VmPassword {
            $left = (Invoke-Guest $Vm ('uid=$(id -u); export XDG_RUNTIME_DIR=/run/user/$uid DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$uid/bus; ' +
                "systemctl --user stop 'wizardeyes-bot-*' 2>/dev/null; pkill -f 'wizard_eyes|wizard-eyes-experiments' ; " +
                "pkill -f -i 'java.*runelite'; flatpak kill com.adamcake.Bolt 2>/dev/null; " +
                "for i in 1 2 3 4 5 6 7 8 9 10; do [ `$(pgrep -f -i 'java.*runelite|com.adamcake.Bolt' | wc -l) = 0 ] && break; sleep 1; done; " +
                "pkill -9 -f -i 'java.*runelite|com.adamcake.Bolt'; sleep 1; " +
                "echo LEFT`$(pgrep -f -i 'java.*runelite|com.adamcake.Bolt' | wc -l)") 90 -AllowFail) -join ' '
            if ($left -notmatch 'LEFT0\s*$') { throw "the game client or launcher is still running in $Vm ($left): not shutting down" }
            if (Test-RemoteVm $Vm) { Say "stopping it on $((Get-VmHost $Vm).Name)" }
            else {
                Say 'shutting Linux down'
                Invoke-Guest $Vm 'systemctl poweroff' 60 -AllowFail -Root | Out-Null
            }
        }
        # (remote: Lima shuts it down cleanly and waits)
        if (Test-RemoteVm $Vm) { Invoke-Lima (Get-VmHost $Vm) @('stop', $Vm) -TimeoutSec 300 | Out-Null }
    } elseif (Test-VmLoggedIn $Vm) {
        Say 'closing the bots, the game client and the Jagex Launcher'
        Use-VmPassword {
            $left = (Invoke-Guest $Vm ("Get-ScheduledTask -TaskName 'WizardEyes*' -EA 0 | ? State -eq 'Running' | Stop-ScheduledTask -EA 0; " +
                "Get-CimInstance Win32_Process | ? { `$_.Name -match '^python' -or `$_.Name -match '^(RuneLite|JagexLauncher|Jagex Launcher)' -or (`$_.Name -match '^javaw?\.exe`$' -and `$_.CommandLine -match 'RuneLite|runelite') } | % { Stop-Process -Id `$_.ProcessId -Force -EA 0 }; " +
                "Start-Sleep 2; 'LEFT' + @(Get-CimInstance Win32_Process | ? { `$_.Name -match '^(RuneLite|JagexLauncher|Jagex Launcher)' -or (`$_.Name -match '^javaw?\.exe`$' -and `$_.CommandLine -match 'RuneLite|runelite') }).Count") 90 -AllowFail) -join ' '
            if ($left -notmatch 'LEFT0\s*$') { throw "the game client or launcher is still running in $Vm ($left): not shutting down" }
            Say 'shutting Windows down'
            Invoke-Guest $Vm 'shutdown.exe /s /t 0 /f' 60 -AllowFail | Out-Null
        }
    } elseif (Test-RemoteVm $Vm) {
        Say "no desktop up: stopping it on $((Get-VmHost $Vm).Name)"
        Invoke-Lima (Get-VmHost $Vm) @('stop', $Vm) -TimeoutSec 300 | Out-Null
    } else {
        Say 'not logged in: pressing the power button'
        Invoke-VBox @('controlvm', $Vm, 'acpipowerbutton') -AllowFail | Out-Null
    }
    $end = (Get-Date).AddMinutes($Minutes)
    while (Test-VmRunning $Vm) {
        if ((Get-Date) -gt $end) { throw "$Vm is still running after $Minutes min" }
        Start-Sleep 3
    }
    Say "OK $Vm is off"
} catch {
    Say "FAILED $($_.Exception.Message)"
    exit 1
}

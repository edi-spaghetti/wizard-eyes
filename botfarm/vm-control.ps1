<#
Start or shut down one bot VM (the host agent runs it for the planner's
vm_start / vm_stop jobs; fine by hand too):

    vm-control.ps1 -Vm wizard-eyes-vm5 -Action start   # pinned to the fast cores, waits for the desktop
    vm-control.ps1 -Vm wizard-eyes-vm5 -Action stop    # bots, game client, launcher closed, then Windows shut down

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
    if (-not $info.ContainsKey('VMState')) { throw "no VM $Vm in VirtualBox (or VirtualBox can't lock it: see its state there)" }
    if (Test-VmTemplate $Vm) { throw "$Vm is a template: never start or stop it by hand" }
    $running = Test-VmRunning $Vm

    if ($Action -eq 'start') {
        if ($running) { Say "OK $Vm is already running"; exit }
        Say "starting $Vm"
        Start-FarmVm $Vm
        Say 'waiting for Windows to be logged in'
        Wait-VmLoggedIn $Vm 6
        Say "OK $Vm is up"
        exit
    }

    if (-not $running) { Say "OK $Vm is off"; exit }
    if (Test-VmLoggedIn $Vm) {
        Say 'closing the bots, the game client and the Jagex Launcher'
        Use-VmPassword {
            $left = (Invoke-Guest $Vm ("Get-ScheduledTask -TaskName 'WizardEyes*' -EA 0 | ? State -eq 'Running' | Stop-ScheduledTask -EA 0; " +
                "Get-CimInstance Win32_Process | ? { `$_.Name -match '^python' -or `$_.Name -match '^(RuneLite|JagexLauncher|Jagex Launcher)' -or (`$_.Name -match '^javaw?\.exe`$' -and `$_.CommandLine -match 'RuneLite|runelite') } | % { Stop-Process -Id `$_.ProcessId -Force -EA 0 }; " +
                "Start-Sleep 2; 'LEFT' + @(Get-CimInstance Win32_Process | ? { `$_.Name -match '^(RuneLite|JagexLauncher|Jagex Launcher)' -or (`$_.Name -match '^javaw?\.exe`$' -and `$_.CommandLine -match 'RuneLite|runelite') }).Count") 90 -AllowFail) -join ' '
            if ($left -notmatch 'LEFT0\s*$') { throw "the game client or launcher is still running in $Vm ($left): not shutting down" }
            Say 'shutting Windows down'
            Invoke-Guest $Vm 'shutdown.exe /s /t 0 /f' 60 -AllowFail | Out-Null
        }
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

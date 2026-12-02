<#
Play by hand in a bot's VM (the planner page's "Play by hand" / "Done" buttons; the host agent runs it for the
planner's hand_start / hand_stop jobs; fine by hand too):

    hand-play.ps1 -Vm wizard-eyes-vm9 -Action start [-Farm <folder>]   # VM on, its VPN up, its window, the launcher
    hand-play.ps1 -Vm wizard-eyes-vm9 -Action stop  [-Farm <folder>]   # the window put away; the VM runs on

start: the VM started if it's off (fast cores), its VPN brought up (and checked: never played outside it), its window
shown on this PC at the VM's own screen size, with NO input lock (an input-lock cover left from a bot's start is
closed), and the launcher (Jagex Launcher / Bolt) opened if no game client or launcher is open. The planner refuses
it while a bot script runs there, and locks the account to the VM for the person until Done.
stop: the window closed (the VM keeps running, headless); the game is left as the person left it.
A line per step; the last starts with OK or FAILED.
#>
param([Parameter(Mandatory)][string]$Vm,
      [Parameter(Mandatory)][ValidateSet('start', 'stop')][string]$Action,
      [string]$Farm)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force

function Say($text) { [Console]::Out.WriteLine(('{0} {1}' -f (Get-Date -Format 'HH:mm:ss'), $text)) }

function Get-VmWindowProcess { Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Vm *" } }

try {
    $fm = Get-Farm $Farm
    $role = @($fm.Roles.Values | Where-Object { $_.Vm -eq $Vm }) | Select-Object -First 1
    if (-not $role) { throw "no bot of $($fm.Name) lives in $Vm" }
    $info = Get-VmInfo $Vm
    if (-not $info.ContainsKey('VMState')) { throw "no VM $Vm in VirtualBox" }
    if (Test-VmTemplate $Vm) { throw "$Vm is a template: never start it" }

    if ($Action -eq 'stop') {
        $p = Get-VmWindowProcess
        if (-not $p) { Say "OK $Vm's window is already closed"; exit }
        # (closing only detaches: Show-VmWindow restricts the close actions; a window opened before that asks first)
        Invoke-VBox @('setextradata', $Vm, 'GUI/RestrictedCloseActions', 'SaveState,Shutdown,PowerOff,PowerOffRestoringSnapshot') -AllowFail | Out-Null
        Say "closing $Vm's window (the VM runs on)"
        [void]$p.CloseMainWindow()
        if (-not $p.WaitForExit(15000)) {
            throw "$Vm's window didn't close (a question open in it?): close it by hand with 'Continue running in the background'"
        }
        Say "OK $Vm's window is closed; the VM runs on"
        exit
    }

    if (-not (Test-VmRunning $Vm)) {
        Say "starting $Vm"
        Start-FarmVm $Vm
        Start-Sleep 8
    }
    Say "waiting for $(if (Test-LinuxVm $Vm) { 'the desktop' } else { 'Windows' }) to be logged in"
    Wait-VmLoggedIn $Vm 6

    Use-VmPassword {
        if ($role.Vpn) {
            Say 'connecting the VPN'
            $vpn = Start-GuestVpn $fm $role { param($t) Say "  $t" }
            Say "VPN connected, exit address $($vpn.exit_ip)"
        }
    }

    # no input lock while a person plays: a cover left from a bot's start goes (its process, one per VM)
    $locks = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
        $_.CommandLine -match 'vm-lock\.ps1' -and $_.CommandLine -match ('-Name\s+"?' + [regex]::Escape($Vm) + '"?(\s|$)') })
    foreach ($l in $locks) { Stop-Process -Id $l.ProcessId -Force -ErrorAction SilentlyContinue }
    if ($locks) { Say 'input lock taken off' }

    Show-VmWindow $Vm
    Say "$Vm's window is open ($((Get-VmVideoMode $Vm) -join 'x'))"

    Use-VmPassword {
        if (Test-LinuxVm $Vm) {
            $open = (Invoke-Guest $Vm "pgrep -f -i 'java.*runelite|com.adamcake.Bolt' >/dev/null && echo OPEN=yes" 60 -AllowFail) -join ' '
        } else {
            $open = (Invoke-Guest $Vm "if (Get-Process RuneLite, JagexLauncher -EA 0) { 'OPEN=yes' }" 60 -AllowFail) -join ' '
        }
        if ($open -match 'OPEN=yes') { Say 'a game client or launcher is already open' }
        else {
            Say "opening the $(if (Test-LinuxVm $Vm) { 'Bolt launcher' } else { 'Jagex Launcher' })"
            Restart-GuestLauncher $Vm
        }
    }
    Say "OK $Vm is yours to play: press Done on the planner page when you've finished"
} catch {
    Say "FAILED $($_.Exception.Message)"
    exit 1
}

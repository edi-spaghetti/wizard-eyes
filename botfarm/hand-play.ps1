<#
Play by hand in a bot's VM (the planner page's "Play by hand" / "Done" buttons; the host agent runs it for the
planner's hand_start / hand_stop jobs; fine by hand too):

    hand-play.ps1 -Vm wizard-eyes-vm9 -Action start [-Farm <folder>]   # VM on, its VPN up, its window, the launcher
    hand-play.ps1 -Vm wizard-eyes-vm9 -Action stop  [-Farm <folder>]   # the window put away; the VM runs on
    hand-play.ps1 -Vm wizard-eyes-vm5 -Action start                    # any VM, no bot needed (see below)

start: the VM started if it's off (fast cores), its VPN brought up (and checked: never played outside it), its window
shown on this PC at the VM's own screen size, with NO input lock (an input-lock cover left from a bot's start is
closed; the overlay, vm\vm-lock.ps1, comes up unlocked), and the launcher (Jagex Launcher / Bolt) opened if no game client or launcher is open. A bot script
running there is paused by the planner first (a pause command: it stays logged in, mid-task) and resumed after Done
(user, 2026-12-04); the planner locks the account to the VM for the person until Done.
stop: the window closed (the VM keeps running, headless); the game is left as the person left it.
A line per step; the last starts with OK or FAILED.

A VM that is no bot's home (no -Farm, or no bot of the farm lives there) is played the same way (user, 2026-12-03):
its own WireGuard config (Credential Manager wizard-eyes/vpn/<vm>) is put up if one is stored, or a tunnel already
connected in it is used; with no VPN at all the window still opens, but the launcher is NOT opened (never play
outside the VPN by accident: open it yourself if you mean to).
#>
param([Parameter(Mandatory)][string]$Vm,
      [Parameter(Mandatory)][ValidateSet('start', 'stop')][string]$Action,
      [string]$Farm,
      # the planner paused a bot here for this: a quick look or fix (user, 2026-12-04), so the bot's RuneLite
      # profile stays; without one the hand-play profile "good" is made RuneLite's next
      [switch]$BotPaused,
      # whose screen: the host the person plays at (their home workstation, user 2026-12-12); a remote VM's own
      # host shows it on its own display (Screen Sharing), this PC (default) in a window here
      [string]$ScreenOn)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force

function Say($text) { [Console]::Out.WriteLine(('{0} {1}' -f (Get-Date -Format 'HH:mm:ss'), $text)) }

function Get-VmWindowProcess { Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Vm *" } }
$remote = Get-VmHost $Vm     # (a VM on another computer: its screen comes through VNC, remote-screen.ps1)
$onHost = $false             # (its screen on its own host's display, for the person there)
$inPage = $ScreenOn -eq 'browser'   # (played in the planner page on the person's phone: no window anywhere)
# (in the page: remote Lima VMs, and this PC's Linux VirtualBox VMs since 2026-12-13 (x11vnc in the VM, Enable-GuestVnc))
if ($inPage -and -not $remote -and -not (Test-LinuxVm $Vm)) { Say "FAILED $Vm is a Windows VM: it can only be played in its window"; exit 1 }
if ($ScreenOn -and -not $inPage -and $ScreenOn -ne $env:COMPUTERNAME) {
    if (-not $remote -or $remote.Name -ne $ScreenOn) {
        Say "FAILED ${Vm}'s screen can only be shown on this PC$(if ($remote) { " or on $($remote.Name)" }), not on $ScreenOn"
        exit 1
    }
    $onHost = $true
}

try {
    $fm = $null; $role = $null
    if ($Farm) {
        $fm = Get-Farm $Farm
        $role = @($fm.Roles.Values | Where-Object { $_.Vm -eq $Vm }) | Select-Object -First 1
        if (-not $role) { Say "no bot of $($fm.Name) lives in ${Vm}: playing it as a plain VM" }
    }
    $info = Get-VmInfo $Vm
    if (-not $info.ContainsKey('VMState') -and (Repair-StuckVm $Vm)) {
        Say "$Vm was stuck at 'stopping' in VirtualBox (its process long gone): registered again, now off"
        $info = Get-VmInfo $Vm
    }
    if (-not $info.ContainsKey('VMState')) {
        if ($remote) { throw "no VM $Vm on $($remote.Name) (or its host can't be reached)" }
        throw "no VM $Vm in VirtualBox (or VirtualBox can't lock it: see its state there)"
    }
    if (Test-VmTemplate $Vm) { throw "$Vm is a template: never start it" }

    if ($Action -eq 'stop' -and $inPage) { Say "OK $Vm is no longer played in the page; the VM runs on"; exit }
    if ($Action -eq 'stop' -and $onHost) {
        if (Close-ScreenOnHost $Vm) { Say "OK $Vm's screen is closed on $($remote.Name); the VM runs on" } else { Say "OK $Vm's screen is already closed on $($remote.Name)" }
        exit
    }
    if ($Action -eq 'stop' -and $remote) {
        if (Close-RemoteScreen $Vm) { Say "OK $Vm's screen is closed; the VM runs on" } else { Say "OK $Vm's screen is already closed" }
        exit
    }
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

    if (-not $role) {
        # no bot of this farm here, but maybe another planner's (or one started by hand): never play over a bot
        Use-VmPassword {
            $bot = if (Test-LinuxVm $Vm) {
                (Invoke-Guest $Vm "systemctl --user list-units --state=active --no-legend 'wizardeyes-bot-*' 2>/dev/null | head -1" 60 -AllowFail) -join ' '
            } else {
                (Invoke-Guest $Vm "(Get-ScheduledTask -TaskName 'WizardEyes*' -EA 0 | ? State -eq 'Running' | % TaskName) -join ' '" 60 -AllowFail) -join ' '
            }
            if ("$bot".Trim()) { throw "a bot is running in $Vm ($("$bot".Trim())): stop it first" }
        }
    }

    $script:noVpn = $false
    Use-VmPassword {
        if ($role -and $role.Vpn) {
            Say 'connecting the VPN'
            $vpn = Start-GuestVpn $fm $role { param($t) Say "  $t" }
            Say "VPN connected, exit address $($vpn.exit_ip)"
        } elseif (-not $role) {
            # no bot here: the VM's own config, if it has one, else a tunnel already up in it
            if (Get-StoredSecret (Get-VpnConfigTarget $Vm)) {
                Say 'connecting the VPN (the VM''s own config)'
                $vpn = Start-GuestWireGuard ([pscustomobject]@{ Vm = $Vm }) { param($t) Say "  $t" }
                Say "VPN connected, exit address $($vpn.exit_ip)"
            } else {
                $st = Get-GuestVpnStatus $Vm
                if ($st -and $st.state -eq 'Connected') { Say "VPN already connected, exit address $($st.exit_ip)" }
                else {
                    $script:noVpn = $true
                    Say "no VPN for $Vm (no config stored as $(Get-VpnConfigTarget $Vm), no tunnel up): the launcher won't be opened for you"
                }
            }
        }
    }

    # Linux: no auto-hidden dock strip over the game
    Use-VmPassword {
        if ((Remove-GuestLinuxDock $Vm) -eq 'removed') { Say "Xfce's dock (a strip over the game) taken off the desktop" }
    }

    # no input lock while a person plays: a cover left from a bot's start goes (its process, one per VM; an
    # unlocked overlay comes back below)
    $locks = @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
        $_.CommandLine -match 'vm-lock\.ps1' -and $_.CommandLine -match ('-Name\s+"?' + [regex]::Escape($Vm) + '"?(\s|$)') })
    foreach ($l in $locks) { Stop-Process -Id $l.ProcessId -Force -ErrorAction SilentlyContinue }
    if ($locks) { Say 'input lock taken off'; Start-Sleep 1 }    # (its mutex let go before the new one starts)

    if ($inPage) {
        if (-not $remote) {
            # (this PC's VM: its desktop's VNC for the planner, set up the first time, checked each time after)
            $port = Use-VmPassword { Enable-GuestVnc $Vm }
            Say "VNC of $Vm's desktop ready (this PC's port $port, for the planner)"
        }
        Say "$Vm's screen is played in the planner page ($((Get-VmVideoMode $Vm) -join 'x'))"
    } elseif ($onHost) {
        Show-ScreenOnHost $Vm
        Say "$Vm's screen is open on $($remote.Name)'s own display (Screen Sharing, $((Get-VmVideoMode $Vm) -join 'x'))"
    } else {
    Show-VmWindow $Vm
    if ($remote) { Say "$Vm's screen is open on this PC (VNC through $($remote.Name), $((Get-VmVideoMode $Vm) -join 'x'))" }
    else { Say "$Vm's window is open ($((Get-VmVideoMode $Vm) -join 'x'))" }
    # the overlay, unlocked (user, 2026-12-04: one strip for the lock button and what the bot is doing); its
    # button locks the mouse out again if you want to watch without touching. On a remote VM's VNC window too
    # (user, 2026-12-12): vm-lock.ps1 finds the viewer once it is up.
    Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile', '-STA', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
        '-File', (Join-Path $PSScriptRoot 'vm\vm-lock.ps1'), '-Name', $Vm, '-Unlocked'
    Say 'overlay on its window (unlocked)'
    }

    if ($script:noVpn) {
        Say "OK $Vm's desktop is yours (no VPN, no launcher opened): press Done on the planner page when you've finished"
        exit
    }
    Use-VmPassword {
        if (Test-LinuxVm $Vm) {
            $open = (Invoke-Guest $Vm "pgrep -f -i 'java.*runelite|com.adamcake.Bolt' >/dev/null && echo OPEN=yes" 60 -AllowFail) -join ' '
        } else {
            $open = (Invoke-Guest $Vm "if (Get-Process RuneLite, JagexLauncher -EA 0) { 'OPEN=yes' }" 60 -AllowFail) -join ' '
        }
        if ($open -match 'OPEN=yes') { Say 'a game client or launcher is already open' }
        else {
            # the hand-play RuneLite profile (a bot start switches back to the bot's)
            if ($BotPaused) { Say "RuneLite: the bot's profile left as it is (its bot is paused, not stopped)" }
            else { foreach ($p in @(Set-GuestRuneLiteProfile $Vm 'good')) { Say "RuneLite: $p" } }
            Say "opening the $(if (Test-LinuxVm $Vm) { 'Bolt launcher' } else { 'Jagex Launcher' })"
            Restart-GuestLauncher $Vm
        }
    }
    Say "OK $Vm is yours to play: press Done on the planner page when you've finished"
} catch {
    Say "FAILED $($_.Exception.Message)"
    exit 1
}

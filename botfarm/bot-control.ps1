<#
Start / restart / stop / look at one bot of a farm, from any state (VM off,
Windows not logged in yet, client closed). The farm's page runs it for its
buttons and its watchdog:

    bot-control.ps1 -Role cleaner -Action start [-Farm <folder>] [-Vm <vm>]

The bot itself opens the launcher, logs in and gets going. Progress goes to
-Log (a line per step; the last one starts with OK or FAILED). -Action status
changes nothing: one line of JSON (VM on, bot running, its log's age and last
lines; -Shot also saves a screenshot of the VM).
#>
param([Parameter(Mandatory)][string]$Role,
      [Parameter(Mandatory)][ValidateSet('start', 'restart', 'stop', 'status')][string]$Action,
      [string]$Log, [string]$Shot, [string]$Farm,
      # (the planner names it; one bot per VM: it must be the role's own VM)
      [string]$Vm,
      # no VM window on this PC (and so no input lock): the VM runs headless, out of the way (tests; user,
      # 2026-12-02). Its window can still be opened by hand.
      [switch]$Background,
      # the planner's group loop asks (its rest-time stop isn't a person's stop: what a person last asked for,
      # wanted-<role>.local, is left as it is)
      [switch]$Auto,
      # debug mode (user, 2026-12-04): the sections the bot draws over its client in a transparent overlay it never
      # sees itself (--show; Windows and Linux VMs), e.g. '*bbox *state mouse'. For this start only.
      [string]$Show)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force
$fm = Get-Farm $Farm
$Bot = $fm.Roles[$Role]
if (-not $Bot) { throw "No role '$Role' in $($fm.Name) (roles: $($fm.Roles.Keys -join ', '))" }
if ($Show) {
    $sections = @($Show -split '\s+' | Where-Object { $_ })
    $bad = @($sections | Where-Object { $_ -notmatch '^[A-Za-z0-9_*^.-]{1,64}$' })
    if ($bad) { throw "not a section name: $($bad -join ', ')" }
    $Bot.Args = @($Bot.Args | Where-Object { $_ }) + '--show' + $sections
}
if ($Action -in 'start', 'restart') {
    if ($Vm -and $Vm -ne $Bot.Vm) { throw "$Role's bot lives in $($Bot.Vm): one bot per VM, it plays nowhere else (asked: $Vm)" }
    if ($Bot.Diagnostic) {
        # (only watches and reports: fine beside a person playing by hand, in any live phase)
        if ($Bot.Phase -in 'retired', 'banned') { throw "$($Bot.Vm)'s bot is $($Bot.Phase)" }
    } elseif ($Bot.Phase -ne 'bot') {
        throw "$($Bot.Vm)'s bot is $($Bot.Phase) (farm.local.json bots, the planner's page): no scripts until its phase is 'bot'"
    }
}
# (a stop goes wherever it was asked: a bot found away from home is stopped there)
if ($Vm) { $Bot.Vm = $Vm }
$n = $Bot.Vm
$Coordination = $fm.Def.coordination

function Say($text) {
    $line = "{0} {1}" -f (Get-Date -Format 'HH:mm:ss'), $text
    # (straight to the console, not the pipeline: a Say inside a function whose result is kept
    # would vanish into that result)
    if ($Log) { Add-Content -Path $Log -Value $line -Encoding utf8 } else { [Console]::Out.WriteLine($line) }
}
function Reported { # seconds since the bot last reported, huge if never
    try {
        $r = Invoke-RestMethod "$Coordination/state" -TimeoutSec 4
        $b = $r.bots.$Role      # its own report or the engine's heartbeat
        $last = [Math]::Max([double]$(if ($b.updated) { $b.updated } else { 0 }), [double]$(if ($b.alive) { $b.alive } else { 0 }))
        [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - $last
    } catch { 1e9 }
}
function Get-LogTail([int]$Lines = 1) {
    # the log's last lines, without the progress backspaces
    Get-GuestBotLog $Bot $Lines
}

try {
    if ($Log) { Set-Content -Path $Log -Value '' -Encoding utf8 }
    $running = Test-VmRunning $n

    if ($Action -eq 'status') {
        $look = @{ vm = [bool]$running; running = $false; log_age = 0; lines = @() }
        if ($running) {
            if ($Shot -and -not (Test-RemoteVm $n)) { Invoke-VBox @('controlvm', $n, 'screenshotpng', $Shot) -AllowFail | Out-Null }
            Use-VmPassword {
                if (Test-LinuxVm $n) {
                    $p = "$(Get-GuestDrop $n)/$($Bot.Log)"
                    $look.running = (Get-GuestBotState $Bot) -eq 'Running'
                    $age = (Invoke-Guest $n "[ -f '$p' ] && echo AGE=`$(( `$(date +%s) - `$(stat -c %Y '$p') ))" 60 -AllowFail) -join ' '
                    if ($age -match 'AGE=(\d+)') { $look.log_age = [int]$Matches[1] }
                    $look.lines = @((Get-GuestBotLog $Bot 40) -split "`n" | Where-Object { $_.Trim() } | ForEach-Object { ($_ -replace '[^\x20-\x7e]', '?').Trim() })
                    if ($Bot.Vpn) { $look.vpn = Get-GuestVpnStatus $n }
                    return
                }
                $out = Invoke-Guest $n ("`$o = @{ running = (Get-ScheduledTask '$($Bot.Task)' -EA 0).State -eq 'Running'; log_age = 0; lines = @() }; `$p = '$GuestDrop\$($Bot.Log)'; " +
                    'if (Test-Path $p) { $o.log_age = [int]((Get-Date) - (Get-Item $p).LastWriteTime).TotalSeconds; ' +
                    '$f = [IO.File]::Open($p, "Open", "Read", "ReadWrite"); [void]$f.Seek(-[Math]::Min(12000, $f.Length), "End"); $t = (New-Object IO.StreamReader($f)).ReadToEnd(); $f.Close(); ' +
                    '$o.lines = @($t -replace "\x08", "" -replace "Time (\d+h)", "`n`$1" -replace "Sleeping @", "`nSleeping @" -split "[\r\n]+" | ? { $_.Trim() } | select -Last 40 | % { ($_ -replace "[^\x20-\x7e]", "?").Trim() }) }; ' +
                    '"LOOK" + ($o | ConvertTo-Json -Compress)') 60 -AllowFail
                $line = @($out | Where-Object { $_ -like 'LOOK{*' })[0]
                if (-not $line) { throw "no answer from $n" }
                $g = $line.Substring(4) | ConvertFrom-Json
                $look.running = $g.running; $look.log_age = $g.log_age; $look.lines = @($g.lines)
                if ($Bot.Vpn) { $look.vpn = Get-GuestVpnStatus $n }
            }
        }
        $look | ConvertTo-Json -Compress
        exit
    }

    # what the farm's watchdog should keep it doing
    if (-not $Auto) {
        New-Item -ItemType Directory -Force $fm.StateDir | Out-Null
        Set-Content -Path (Join-Path $fm.StateDir "wanted-$Role.local") -Value $(if ($Action -eq 'stop') { 'stop' } else { 'run' }) -Encoding ascii
    }

    if ($Action -eq 'stop' -and -not $running) { Say "OK $n is off"; exit }

    if ($Action -ne 'stop') {
        # (fails early when it isn't set; a role that plays no account needs none)
        if ("$($Bot.Args)" -match '\{account:') { [void](Get-Account $fm $Role) }
        # the same account must not play in two places: not on this PC as well
        $leaf = [regex]::Escape((Split-Path $Bot.Script -Leaf))
        $here = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match $leaf }
        if ($here) { throw "the $Role is running on this PC as well: stop it first" }
        if (-not $running) {
            Say "starting $n"
            Start-FarmVm $n         # pinned to the fast cores (only possible at launch)
            Start-Sleep 8
        }
        Say "waiting for $(if (Test-LinuxVm $n) { 'the desktop' } else { 'Windows' }) to be logged in"
        Wait-VmLoggedIn $n 6
        if (-not $running) { Start-Sleep 25 }       # the desktop settles
        $open = if (Test-RemoteVm $n) { Get-RemoteScreenProcess $n }     # (its VNC window: remote-screen.ps1)
                else { Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$n*" } }
        if ($Bot.Diagnostic) {
            # never an input lock: a person may be playing in its window (user, 2026-12-03)
            if (-not $open) { [void](Set-VmScreen $n) }
            Say "diagnostic: no input lock$(if ($open) { ', the VM window left as it is' })"
        }
        elseif ($Background -and -not $open) { [void](Set-VmScreen $n) }
        elseif (-not $open) { Show-VmWindow $n; Start-Sleep 12 }
        if ($Bot.Diagnostic) { }
        elseif ($Background -and -not $open) { Say 'in the background: no VM window, no input lock' }
        else {
            # moving the mouse over the VM's window mustn't move the bot's: vm-lock.ps1 puts a cover over the window
            # (one per VM, runs until the window closes). Its strip is THE overlay (user, 2026-12-04): the
            # "Unlock (manual step)" button + what the bot is doing (scheduled breaks too) + its latest lines,
            # so the engine's own log strip inside the VM (--log-overlay) is left out: one overlay, not two
            if ($Bot.Args -contains '--log-overlay') {
                $Bot.Args = @($Bot.Args | Where-Object { $_ -ne '--log-overlay' })
                Say 'log strip: in the VM window overlay (not the bot''s own)'
            }
            # an overlay left unlocked by hand play goes: this one starts locked
            Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
                $_.CommandLine -match 'vm-lock\.ps1' -and $_.CommandLine -match ('-Name\s+"?' + [regex]::Escape($n) + '"?(\s|$)') -and $_.CommandLine -match '-Unlocked' } |
                ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; Start-Sleep 1 }
            Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile', '-STA', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
                '-File', (Join-Path $PSScriptRoot 'vm\vm-lock.ps1'), '-Name', $n
            Say 'input lock: cover over the VM window'
        }
    }

    Use-VmPassword {
        # until the VM really answers (the first tries after it starts don't)
        $end = (Get-Date).AddMinutes(4)
        while ($true) {
            $state = try { Get-GuestBotState $Bot } catch { $null }
            if ($null -ne $state) { break }
            if ((Get-Date) -gt $end) { throw "no answer from $n" }
            Start-Sleep 6
        }
        if ($running -and $Action -eq 'start' -and $state -eq 'Running' -and (Reported) -lt 180) {
            Say 'OK already running'; return
        }
        if ($state -eq 'Running') {
            Say 'stopping the bot'
            Stop-GuestBot $Bot
        }
        if ($Action -eq 'stop') { Say 'OK stopped'; return }

        # the VPN first, if the role has one: a bot must never start (or stay) outside it
        if ($Bot.Vpn) {
            Say "connecting the VPN ($(if ($Bot.Vpn.region) { $Bot.Vpn.region } else { $Bot.Vpn.provider }))"
            $vpn = Start-GuestVpn $fm $Bot { param($t) Say $t }
            Say "OK VPN connected, exit address $($vpn.exit_ip) ($($vpn.region))"
        }

        if ($Bot.Diagnostic) {
            # a person may be playing: their RuneLite profile and their desktop are left as they are (the dock's
            # removal makes the top panel and a maximised window jump; the bot's profile isn't theirs)
            Say 'diagnostic: RuneLite profile and desktop left as they are'
        } else {
            # Linux: no auto-hidden dock strip over the game (before the bot: its window settles meanwhile)
            if ((Remove-GuestLinuxDock $n) -eq 'removed') { Say "Xfce's dock (a strip over the game) taken off the desktop" }
            # the bot's RuneLite profile, not the hand-play one a person may have left active
            foreach ($p in @(Set-GuestRuneLiteProfile $n 'naughty' -CloseStale)) { Say "RuneLite: $p" }
        }

        # settings sent at every start; the task made if it's missing (Windows; Linux: a systemd user unit per start)
        if (-not $state -and -not (Test-LinuxVm $n)) { Say "creating the scheduled task $($Bot.Task)" }
        $since = Get-Date
        Say 'starting the bot (launcher, login)'
        Start-GuestBot $fm $Bot
        $end = (Get-Date).AddMinutes(14)
        $seen = ''
        while ($true) {
            Start-Sleep 8
            if ((Reported) -lt ((Get-Date) - $since).TotalSeconds - 2) { Say 'OK working'; break }
            $t = Get-LogTail 1
            $t = ($t -replace '^Time (\S+ \S+ \S+) \S+ *-? *', '$1 ').Trim()
            if ($t -match '^exit ') {
                $why = (Get-LogTail 2) -split "`n" | Select-Object -First 1
                throw "the bot stopped: $($why.Trim())"
            }
            if ($t -and $t -ne $seen) { $seen = $t; Say "  $($t.Substring(0, [Math]::Min(120, $t.Length)))" }
            if ((Get-Date) -gt $end) { throw 'the bot has not reported' }
        }
    }
} catch {
    Say "FAILED $($_.Exception.Message)"
    exit 1
}

<#
The overlay on a VM's window on this PC (user, 2026-12-04: ONE overlay, not a lock strip here and a log strip there):
a strip that says what the VM's bot is doing (from the farm planner: working / resting / a SCHEDULED BREAK and when
it's back / paused / played by hand / failed), its latest lines, and the button for the input lock.

Input lock: while a script runs in the VM, the host's mouse must not reach it. VirtualBox's own "mouse integration"
toggle can't be driven (its menu bar is hidden in the scaled window), so a nearly invisible cover over the VM window
swallows the mouse. Cover and strip belong to the VM window (owned windows, not topmost: user, 2026-12-02, a topmost
cover blocked other windows over the VM's place, even with the VM window minimised): they sit just above it, go
behind other windows with it and hide while it is minimised:

    vm-lock.ps1 -Name wizard-eyes-vm7 [-Unlocked] [-Planner http://127.0.0.1:18766]
    # bot-control starts it (locked) with a bot; hand-play.ps1 (unlocked) for a person playing

Button "Unlock" = a manual step (e.g. a login): the cover goes away, the strip turns amber and the button says
"Done, lock again". Closes by itself when the VM's window closes. One instance per VM (a second run exits).
The planner is asked every 2 s without ever holding the strip up; planner down = the strip says so.
#>
param([Parameter(Mandatory)][string]$Name, [switch]$Unlocked, [string]$Planner, [string]$Note)
$ErrorActionPreference = 'Stop'
$mutex = New-Object Threading.Mutex($false, "Global\wizard-eyes-vm-lock-$Name")
if (-not $mutex.WaitOne(0)) { exit 0 }
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type -Namespace Lk -Name Win -MemberDefinition @'
[DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
[DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
[DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
[DllImport("user32.dll", EntryPoint="SetWindowLongPtrW")] public static extern IntPtr SetOwner(IntPtr h, int index, IntPtr owner);
public struct RECT { public int L, T, R, B; }
'@
[void][Lk.Win]::SetProcessDPIAware()

if (-not $Planner) {
    # the farm's planner (the machine file's port)
    $port = 18766
    try {
        $m = Get-Content (Join-Path $env:LOCALAPPDATA 'wizard-eyes\botfarm.json') -Raw | ConvertFrom-Json
        if ($m.port) { $port = [int]$m.port }
    } catch { }
    $Planner = "http://127.0.0.1:$port"
}
$Planner = $Planner.TrimEnd('/')
$Short = $Name -replace '^wizard-eyes-', ''

function Get-VmHandle {
    $p = Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Name*" } | Select-Object -First 1
    if ($p) { $p.MainWindowHandle } else { [IntPtr]::Zero }
}

$Moods = @{   # strip colour while locked; unlocked is always amber
    working = [Drawing.Color]::FromArgb(30, 80, 140); resting = [Drawing.Color]::FromArgb(95, 55, 140)
    paused = [Drawing.Color]::FromArgb(120, 95, 20); problem = [Drawing.Color]::FromArgb(150, 35, 35)
    stopped = [Drawing.Color]::FromArgb(70, 70, 70); idle = [Drawing.Color]::FromArgb(70, 70, 70)
    hand = [Drawing.Color]::FromArgb(160, 100, 0); unknown = [Drawing.Color]::FromArgb(70, 70, 70)
}
$Amber = [Drawing.Color]::FromArgb(160, 100, 0)
$LineCount = 3

$cover = New-Object Windows.Forms.Form -Property @{ FormBorderStyle = 'None'; TopMost = $false; ShowInTaskbar = $false
    StartPosition = 'Manual'; BackColor = [Drawing.Color]::Black; Opacity = 0.02; Cursor = [Windows.Forms.Cursors]::No }
$strip = New-Object Windows.Forms.Form -Property @{ FormBorderStyle = 'None'; TopMost = $false; ShowInTaskbar = $false
    StartPosition = 'Manual'; Height = 26; Width = 760; BackColor = $Moods.unknown; AutoScaleMode = 'None' }
# Two sizes (user, 2026-12-04: on vm11 the strip covered the route recorder's strip on RuneLite's title bar):
# with no bot lines (a person playing) only the one 26 px row, which stays within a Linux guest's top panel at the
# usual window scale; with a bot's lines the log rows open below it.
$RowHeight = 26
$FullHeight = $RowHeight + 2 + $LineCount * 16 + 6
$label = New-Object Windows.Forms.Label -Property @{ ForeColor = [Drawing.Color]::White; AutoSize = $false; Left = 8; Top = 0
    Width = 552; Height = $RowHeight; TextAlign = 'MiddleLeft'; AutoEllipsis = $true
    Font = New-Object Drawing.Font('Segoe UI', 9, [Drawing.FontStyle]::Bold); Text = "$Name - asking the planner..." }
$btn = New-Object Windows.Forms.Button -Property @{ Left = 568; Top = 2; Width = 184; Height = $RowHeight - 4; Text = 'Unlock (manual step)'
    FlatStyle = 'Flat'; ForeColor = [Drawing.Color]::White; Font = New-Object Drawing.Font('Segoe UI', 8) }
$logs = New-Object Windows.Forms.Label -Property @{ ForeColor = [Drawing.Color]::FromArgb(160, 232, 160); AutoSize = $false
    Left = 4; Top = $RowHeight + 2; Width = 752; Height = $LineCount * 16 + 2; BackColor = [Drawing.Color]::FromArgb(16, 16, 16); Visible = $false
    Font = New-Object Drawing.Font('Consolas', 9); Padding = New-Object Windows.Forms.Padding(4, 1, 4, 1); Text = '' }
$strip.Controls.AddRange(@($label, $btn, $logs))

$state = @{ locked = -not $Unlocked; owner = [IntPtr]::Zero; mood = 'unknown'; headline = "$Name - asking the planner..."
    lines = New-Object Collections.Generic.List[string]; task = $null; client = $null; asked = [datetime]::MinValue; down = 0 }

# a bot's status line, tidied as the engine's log overlay does ("Time 0h 9m 59s 0.310 - world hop in: 1.3 hours - x")
function Format-Line([string]$t) {
    $t = ($t -replace '\s+', ' ').Trim()
    if (-not $t) { return $null }
    if ($t -match '^Time (\d+h \d+m \d+s) [\d.]+ ?-? ?(.*)$') {
        $clock = $Matches[1]; $rest = $Matches[2]
        $rest = $rest -replace '^world hop in: \S+ hours( - )?', '' -replace '(- )?AFK: [\d.]+', '' -replace ':? [\d.]+$', ''
        $rest = $rest.Trim(' -')
        if (-not $rest) { return $null }
        return "$clock  $rest"
    }
    $t
}
function Add-Line([string]$t) {
    $t = Format-Line $t
    if (-not $t) { return }
    $l = $state.lines
    $same = { param($a) ($a -split '  ', 2)[-1] }
    if ($l.Count -and (& $same $l[$l.Count - 1]) -eq (& $same $t)) { $l[$l.Count - 1] = $t; return }
    $l.Add($t)
    while ($l.Count -gt $LineCount) { $l.RemoveAt(0) }
}

function Show-State {
    if ($state.locked) {
        $strip.BackColor = $Moods[$state.mood]
        if (-not $strip.BackColor) { $strip.BackColor = $Moods.unknown }
        $btn.Text = 'Unlock (manual step)'
        $label.Text = $state.headline
    } else {
        $strip.BackColor = $Amber
        $btn.Text = 'Done, lock again'
        $label.Text = "UNLOCKED (mouse reaches the VM)  |  $($state.headline)"
    }
    $logs.Text = $state.lines -join "`n"
    $full = $state.lines.Count -gt 0
    if ($logs.Visible -ne $full) { $logs.Visible = $full; $strip.Height = if ($full) { $FullHeight } else { $RowHeight } }
}

$btn.Add_Click({
    $state.locked = -not $state.locked
    if ($state.locked) { $cover.Show(); $strip.BringToFront() } else { $cover.Hide() }
    Show-State
})

# the planner, asked without blocking the strip: a request started, its answer picked up by a later tick
function Update-FromPlanner {
    $t = $state.task
    if ($t -and $t.IsCompleted) {
        $state.task = $null
        if ($t.Status -eq 'RanToCompletion') {
            $state.down = 0
            try {
                $o = $t.Result | ConvertFrom-Json
                $state.mood = if ($Moods.ContainsKey([string]$o.mood)) { [string]$o.mood } else { 'unknown' }
                $state.headline = "$Short  |  $($o.headline)"
                # (no line: no bot reporting here, only a diagnostic one with its own strip: back to one row)
                if ($o.line) { Add-Line ([string]$o.line) } else { $state.lines.Clear() }
            } catch { $state.headline = "$Name - (the planner's answer didn't read)" }
        } else {
            $state.down++
            if ($state.down -ge 3) { $state.mood = 'unknown'; $state.headline = "$Name - the planner doesn't answer ($Planner)" }
        }
        Show-State
    }
    if (-not $state.task -and ((Get-Date) - $state.asked).TotalSeconds -ge 2) {
        $state.asked = Get-Date
        $c = New-Object Net.WebClient
        $c.Encoding = [Text.Encoding]::UTF8
        $state.client = $c
        $state.task = $c.DownloadStringTaskAsync("$Planner/api/vms/$([uri]::EscapeDataString($Name))/overlay")
    }
}

$timer = New-Object Windows.Forms.Timer -Property @{ Interval = 500 }
$timer.Add_Tick({
    try { Update-FromPlanner } catch { }
    $h = Get-VmHandle
    if ($h -eq [IntPtr]::Zero) { $script:gone = ($script:gone + 1); if ($script:gone -gt 20) { $strip.Close() }; return }
    $script:gone = 0
    if ($h -ne $state.owner) {
        # (GWLP_HWNDPARENT: owned by the VM window, so always just above it and never above anything else)
        [void][Lk.Win]::SetOwner($cover.Handle, -8, $h); [void][Lk.Win]::SetOwner($strip.Handle, -8, $h)
        $state.owner = $h
    }
    if ([Lk.Win]::IsIconic($h)) { if ($cover.Visible) { $cover.Hide() }; if ($strip.Visible) { $strip.Hide() }; return }
    $r = New-Object Lk.Win+RECT
    if (-not [Lk.Win]::GetWindowRect($h, [ref]$r)) { return }
    $top = $r.T + 31                      # below the VirtualBox title bar
    $cover.SetBounds($r.L, $top, $r.R - $r.L, $r.B - $top)
    $strip.Width = [Math]::Min(760, $r.R - $r.L - 20)
    $btn.Left = $strip.Width - $btn.Width - 8; $label.Width = $btn.Left - 16; $logs.Width = $strip.Width - 8
    $strip.Left = $r.L + [int](($r.R - $r.L - $strip.Width) / 2); $strip.Top = $top
    if (-not $cover.Visible -and $state.locked) { $cover.Show() }
    if ($cover.Visible -and -not $state.locked) { $cover.Hide() }
    if (-not $strip.Visible) { $strip.Show() }
    # (a form is made at least Windows' minimum window size, 39 px here: the height only sticks once it's shown)
    $want = if ($logs.Visible) { $FullHeight } else { $RowHeight }
    if ($strip.Height -ne $want) { $strip.Height = $want }
})
$script:gone = 0
Show-State
$strip.Add_FormClosed({ $timer.Stop(); $cover.Close(); [Windows.Forms.Application]::ExitThread() })
$timer.Start()
# (shown by the first tick, once they belong to the VM window)
[Windows.Forms.Application]::Run()
$mutex.ReleaseMutex()

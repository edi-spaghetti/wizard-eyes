<#
The overlay on a VM's window on this PC (user, 2026-12-04: ONE overlay, not a lock strip here and a log strip there):
a strip that says what the VM's bot is doing (from the farm planner: working / resting / a SCHEDULED BREAK and when
it's back / paused / played by hand / failed), its VPN ("VPN: Active - UK#2": user, 2026-12-10), its latest line, its own buttons (Pause / Resume and its plugin's, e.g.
the route recorder's Sync levels: user, 2026-12-07), Paste while unlocked (user, 2026-12-13: this PC's clipboard typed
into the VM's focused window through the planner, /api/vms/<vm>/type, so it lands in the game or the launcher whatever
the viewer passes on) and the button for the input lock. One row, always.

Input lock: while a script runs in the VM, the host's mouse must not reach it. VirtualBox's own "mouse integration"
toggle can't be driven (its menu bar is hidden in the scaled window), so a nearly invisible cover over the VM window
swallows the mouse. Cover and strip belong to the VM window (owned windows, not topmost: user, 2026-12-02, a topmost
cover blocked other windows over the VM's place, even with the VM window minimised): they sit just above it, go
behind other windows with it and hide while it is minimised:

    vm-lock.ps1 -Name wizard-eyes-vm7 [-Unlocked] [-Planner http://127.0.0.1:18766]
    # bot-control starts it (locked) with a bot; hand-play.ps1 (unlocked) for a person playing

Button "Unlock" = a manual step (e.g. a login): the cover goes away, the strip turns amber and the button says
"Done, lock again". Closes by itself when the VM's window closes. A VM on another computer (Lima on the Mac) has its
screen window (remote-screen.ps1: a browser app window, or the TigerVNC viewer) instead of VirtualBox's: the same strip and cover go on that. One instance per VM (a second run exits).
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
public delegate bool EnumProc(IntPtr h, IntPtr l);
[DllImport("user32.dll")] public static extern bool EnumChildWindows(IntPtr h, EnumProc f, IntPtr l);
[DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetClassName(IntPtr h, System.Text.StringBuilder s, int n);
[DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
// the top of a browser window's page (its Chrome_RenderWidgetHostHWND child), -1 if none: Chrome draws its own
// title bar inside the window, so the window's rectangles don't say where the page starts
public static int PageTop(IntPtr top) {
    int found = -1;
    EnumChildWindows(top, (h, l) => {
        var s = new System.Text.StringBuilder(64);
        GetClassName(h, s, 64);
        RECT r;
        if (s.ToString() == "Chrome_RenderWidgetHostHWND" && IsWindowVisible(h) && GetWindowRect(h, out r)) { found = r.T; return false; }
        return true;
    }, IntPtr.Zero);
    return found;
}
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

# The VM's window: VirtualBox's, or for a VM on another computer (user, 2026-12-12) the screen window that
# remote-screen.ps1 runs for it (its child process: a browser app window, user 2026-12-13, or the TigerVNC viewer;
# looked up at most every 3 s, then followed by its id)
$script:viewer = @{ id = 0; looked = [datetime]::MinValue; browser = $false }
function Get-VmHandle {
    $p = Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Name*" } | Select-Object -First 1
    if ($p) { return $p.MainWindowHandle }
    if ($script:viewer.id) {
        $v = Get-Process -Id $script:viewer.id -ErrorAction SilentlyContinue
        if ($v) { return $v.MainWindowHandle }
        $script:viewer.id = 0
    }
    if (((Get-Date) - $script:viewer.looked).TotalSeconds -ge 3) {
        $script:viewer.looked = Get-Date
        $screen = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
            $_.CommandLine -match 'remote-screen\.ps1' -and $_.CommandLine -match ('-Vm\s+"?' + [regex]::Escape($Name) + '"?(\s|$)') } |
            Select-Object -First 1
        if ($screen) {
            $v = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($screen.ProcessId)" |
                Where-Object { $_.Name -like 'vncviewer*' -or $_.Name -in @('chrome.exe', 'msedge.exe') } | Select-Object -First 1
            if ($v) {
                $script:viewer.id = [int]$v.ProcessId; $script:viewer.browser = $v.Name -ne 'vncviewer64.exe' -and $v.Name -notlike 'vncviewer*'
                return (Get-VmHandle)
            }
        }
    }
    [IntPtr]::Zero
}

$Moods = @{   # strip colour while locked; unlocked is always amber
    working = [Drawing.Color]::FromArgb(30, 80, 140); resting = [Drawing.Color]::FromArgb(95, 55, 140)
    paused = [Drawing.Color]::FromArgb(120, 95, 20); problem = [Drawing.Color]::FromArgb(150, 35, 35)
    stopped = [Drawing.Color]::FromArgb(70, 70, 70); idle = [Drawing.Color]::FromArgb(70, 70, 70)
    hand = [Drawing.Color]::FromArgb(160, 100, 0); unknown = [Drawing.Color]::FromArgb(70, 70, 70)
}
$Amber = [Drawing.Color]::FromArgb(160, 100, 0)

$cover = New-Object Windows.Forms.Form -Property @{ FormBorderStyle = 'None'; TopMost = $false; ShowInTaskbar = $false
    StartPosition = 'Manual'; BackColor = [Drawing.Color]::Black; Opacity = 0.02; Cursor = [Windows.Forms.Cursors]::No }
# ONE row, always (user, 2026-12-07): state | the running bot's latest line | its own buttons | the mouse lock. It sits
# just under VirtualBox's title bar, over the guest's top panel / RuneLite's title bar, never over the game. Bots
# draw no strips of their own when the planner runs them (the route recorder's is gone), and one bot runs in a VM at
# a time, so one log line is enough.
$RowHeight = 28
$strip = New-Object Windows.Forms.Form -Property @{ FormBorderStyle = 'None'; TopMost = $false; ShowInTaskbar = $false
    StartPosition = 'Manual'; Height = $RowHeight; Width = 760; BackColor = $Moods.unknown; AutoScaleMode = 'None' }
$label = New-Object Windows.Forms.Label -Property @{ ForeColor = [Drawing.Color]::White; AutoSize = $false; Left = 8; Top = 0
    Width = 300; Height = $RowHeight; TextAlign = 'MiddleLeft'; AutoEllipsis = $true
    Font = New-Object Drawing.Font('Segoe UI', 9, [Drawing.FontStyle]::Bold); Text = "$Name - asking the planner..." }
$logs = New-Object Windows.Forms.Label -Property @{ ForeColor = [Drawing.Color]::FromArgb(185, 240, 185); AutoSize = $false
    Left = 316; Top = 4; Width = 200; Height = $RowHeight - 8; BackColor = [Drawing.Color]::FromArgb(20, 20, 20); TextAlign = 'MiddleLeft'
    AutoEllipsis = $true; Font = New-Object Drawing.Font('Consolas', 9); Padding = New-Object Windows.Forms.Padding(4, 0, 4, 0); Text = '' }
$btn = New-Object Windows.Forms.Button -Property @{ Top = 3; Width = 150; Height = $RowHeight - 6; Text = 'Unlock mouse'
    FlatStyle = 'Flat'; ForeColor = [Drawing.Color]::White; Font = New-Object Drawing.Font('Segoe UI', 8, [Drawing.FontStyle]::Bold) }
# the VM's VPN, always there in full, locked or not
$VpnColours = @{ ok = [Drawing.Color]::FromArgb(25, 105, 50); warn = [Drawing.Color]::FromArgb(150, 85, 0)
    bad = [Drawing.Color]::FromArgb(190, 25, 25); unknown = [Drawing.Color]::FromArgb(60, 60, 60) }
$vpn = New-Object Windows.Forms.Label -Property @{ ForeColor = [Drawing.Color]::White; AutoSize = $false; Top = 4
    Height = $RowHeight - 8; TextAlign = 'MiddleCenter'; BackColor = $VpnColours.unknown
    Font = New-Object Drawing.Font('Segoe UI', 8, [Drawing.FontStyle]::Bold); Text = 'VPN: Not known' }
# Paste (unlocked only: with the mouse locked a bot has the VM): this PC's clipboard typed into the VM
$paste = New-Object Windows.Forms.Button -Property @{ Top = 3; Width = 64; Height = $RowHeight - 6; Text = 'Paste'
    FlatStyle = 'Flat'; ForeColor = [Drawing.Color]::White; Font = New-Object Drawing.Font('Segoe UI', 8, [Drawing.FontStyle]::Bold); Visible = $false }
$tips = New-Object Windows.Forms.ToolTip
$tips.SetToolTip($paste, "Types this PC's clipboard (one line) into the VM's focused window")
$strip.Controls.AddRange(@($label, $vpn, $logs, $paste, $btn))

$state = @{ locked = -not $Unlocked; owner = [IntPtr]::Zero; mood = 'unknown'; headline = "$Name - asking the planner..."
    line = ''; task = $null; client = $null; asked = [datetime]::MinValue; down = 0
    controls = ''; buttons = New-Object Collections.Generic.List[object]; post = $null
    paste = $null; pasteNote = ''; pasteUntil = [datetime]::MinValue }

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
function Show-State {
    if ($state.locked) {
        $strip.BackColor = $Moods[$state.mood]
        if (-not $strip.BackColor) { $strip.BackColor = $Moods.unknown }
        $btn.Text = 'Unlock mouse'
        $label.Text = $state.headline
    } else {
        $strip.BackColor = $Amber
        $btn.Text = 'Done, lock mouse'
        $label.Text = "UNLOCKED  |  $($state.headline)"
    }
    $paste.Visible = -not $state.locked
    $note = if ($state.pasteNote -and (Get-Date) -lt $state.pasteUntil) { $state.pasteNote } else { '' }
    $logs.Text = if ($note) { $note } else { $state.line }
    $logs.Visible = [bool]$logs.Text
    Set-Layout
}

# Paste: the clipboard's text to the planner, which types it into the VM (xdotool in a remote VM, scancodes in a
# VirtualBox one); the answer is picked up by a later tick (Update-Paste) and shown in the log line for a while
function Send-Paste {
    if ($state.paste -and -not $state.paste.IsCompleted) { return }
    $text = ''
    try { $text = [Windows.Forms.Clipboard]::GetText() } catch { }
    $text = "$text".TrimEnd("`r", "`n")
    if (-not $text) { Set-PasteNote 'Paste: the clipboard has no text'; return }
    if ($text -match "[`r`n]") { Set-PasteNote 'Paste: one line only (the clipboard has several)'; return }
    $c = New-Object Net.WebClient
    $c.Encoding = [Text.Encoding]::UTF8
    $c.Headers['Content-Type'] = 'application/json'
    $state.paste = $c.UploadStringTaskAsync("$Planner/api/vms/$([uri]::EscapeDataString($Name))/type",
        (@{ text = $text; by = 'vm strip' } | ConvertTo-Json -Compress))
    $text = $null
    $paste.Text = '...'; $paste.Enabled = $false
}
function Set-PasteNote([string]$t) { $state.pasteNote = $t; $state.pasteUntil = (Get-Date).AddSeconds(6); Show-State }
function Update-Paste {
    $t = $state.paste
    if (-not $t -or -not $t.IsCompleted) { return }
    $state.paste = $null
    $paste.Text = 'Paste'; $paste.Enabled = $true
    if ($t.Status -eq 'RanToCompletion') {
        $n = $null
        try { $n = ($t.Result | ConvertFrom-Json).typed } catch { }
        Set-PasteNote "Pasted $n characters"
        return
    }
    $why = 'the planner did not answer'
    $e = $t.Exception.InnerException
    while ($e -and -not ($e -is [Net.WebException])) { $e = $e.InnerException }
    if ($e -and $e.Response) {
        try {
            $r = New-Object IO.StreamReader($e.Response.GetResponseStream())
            $j = $r.ReadToEnd() | ConvertFrom-Json
            if ($j.error) { $why = [string]$j.error }
        } catch { }
    }
    Set-PasteNote "Paste failed: $why"
}
$paste.Add_Click({ Send-Paste })

# the running bot's own buttons (the planner's "controls": Pause / Resume, and its plugin's, e.g. Sync levels): a
# click sends the bot that command through the planner; "..." until the bot has picked it up and answered
function Send-Control([string]$command) {
    if ($state.post -and -not $state.post.IsCompleted) { return }
    $c = New-Object Net.WebClient
    $c.Encoding = [Text.Encoding]::UTF8
    $c.Headers['Content-Type'] = 'application/json'
    $state.post = $c.UploadStringTaskAsync("$Planner/api/vms/$([uri]::EscapeDataString($Name))/control",
        (@{ command = $command; by = 'vm strip' } | ConvertTo-Json -Compress))
    $state.asked = [datetime]::MinValue        # (ask again now: the button shows "...")
}
function Set-Controls($list) {
    $key = ($list | ForEach-Object { "$($_.command):$($_.label):$($_.busy)" }) -join '|'
    if ($key -eq $state.controls) { return }
    $state.controls = $key
    foreach ($b in $state.buttons) { $strip.Controls.Remove($b); $b.Dispose() }
    $state.buttons.Clear()
    foreach ($c in $list) {
        $b = New-Object Windows.Forms.Button -Property @{ Top = 3; Height = $RowHeight - 6; FlatStyle = 'Flat'
            ForeColor = [Drawing.Color]::White; Font = New-Object Drawing.Font('Segoe UI', 8); AutoSize = $true
            Text = if ($c.busy) { "$($c.label)..." } else { [string]$c.label }; Enabled = -not $c.busy; Tag = [string]$c.command }
        $b.Add_Click({ param($s, $e) Send-Control ([string]$s.Tag) })
        $strip.Controls.Add($b)
        $state.buttons.Add($b)
    }
    Set-Layout
}
function Set-Vpn([string]$text, [string]$level) {
    if (-not $text) { $text = 'VPN: Not known'; $level = 'unknown' }
    $vpn.BackColor = if ($VpnColours.ContainsKey($level)) { $VpnColours[$level] } else { $VpnColours.unknown }
    if ($vpn.Text -ne $text) { $vpn.Text = $text; Set-Layout }
}
# left to right: state, VPN, log line (the rest of the width), the bot's buttons, the lock
function Set-Layout {
    $w = $strip.Width
    $x = $w - $btn.Width - 6
    $btn.Left = $x
    if (-not $state.locked) { $x -= $paste.Width + 4; $paste.Left = $x }    # (.Visible reads false until the strip shows)
    for ($i = $state.buttons.Count - 1; $i -ge 0; $i--) {
        $b = $state.buttons[$i]
        $x -= $b.PreferredSize.Width + 4
        $b.Left = $x
        $b.Width = $b.PreferredSize.Width
    }
    $vpn.Width = $vpn.PreferredWidth + 12
    $label.Width = [Math]::Max(60, [Math]::Min(560, [int](($x - 22 - $vpn.Width) * 0.5)))
    $vpn.Left = $label.Left + $label.Width + 6
    $logs.Left = $vpn.Left + $vpn.Width + 6
    $logs.Width = [Math]::Max(40, $x - 8 - $logs.Left)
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
                $state.line = if ($o.line) { Format-Line ([string]$o.line) } else { '' }
                Set-Vpn ([string]$o.vpn.text) ([string]$o.vpn.level)
                Set-Controls @($o.controls | Where-Object { $_ })
            } catch { $state.headline = "$Name - (the planner's answer didn't read)" }
        } else {
            $state.down++
            if ($state.down -ge 3) { Set-Vpn '' ''; $state.mood = 'unknown'; $state.headline = "$Name - the planner doesn't answer ($Planner)" }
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
    try { Update-Paste } catch { }
    if ($state.pasteNote -and (Get-Date) -ge $state.pasteUntil) { $state.pasteNote = ''; Show-State }
    $h = Get-VmHandle
    # (closes 10 s after its window went; a window not seen yet gets 90 s: a VNC viewer comes up after its tunnel)
    if ($h -eq [IntPtr]::Zero) {
        $script:gone = ($script:gone + 1)
        if ($script:gone -gt $(if ($script:seen) { 20 } else { 180 })) { $strip.Close() }
        return
    }
    $script:gone = 0; $script:seen = $true
    if ($h -ne $state.owner) {
        # (GWLP_HWNDPARENT: owned by the VM window, so always just above it and never above anything else)
        [void][Lk.Win]::SetOwner($cover.Handle, -8, $h); [void][Lk.Win]::SetOwner($strip.Handle, -8, $h)
        $state.owner = $h
    }
    if ([Lk.Win]::IsIconic($h)) { if ($cover.Visible) { $cover.Hide() }; if ($strip.Visible) { $strip.Hide() }; return }
    $r = New-Object Lk.Win+RECT
    if (-not [Lk.Win]::GetWindowRect($h, [ref]$r)) { return }
    $top = $r.T + 31                      # below the VirtualBox title bar
    if ($script:viewer.browser) {
        # (a browser app window: at the top of its page, on the band the page leaves for the strip)
        $pageTop = [Lk.Win]::PageTop($h)
        if ($pageTop -ge 0) { $top = $pageTop }
    }
    # (below the strip, never over it: a click on the cover brings it to the front, and over the strip it swallowed
    # the clicks on "Unlock mouse" too: user, 2026-12-10)
    $cover.SetBounds($r.L, $top + $RowHeight, $r.R - $r.L, [Math]::Max(1, $r.B - $top - $RowHeight))
    $w = [Math]::Max(300, $r.R - $r.L - 16)
    if ($strip.Width -ne $w) { $strip.Width = $w; Set-Layout }
    $strip.Left = $r.L + 8; $strip.Top = $top
    if (-not $cover.Visible -and $state.locked) { $cover.Show() }
    if ($cover.Visible -and -not $state.locked) { $cover.Hide() }
    if (-not $strip.Visible) { $strip.Show(); Set-Layout }
    # (a form is made at least Windows' minimum window size, 39 px here: the height only sticks once it's shown)
    if ($strip.Height -ne $RowHeight) { $strip.Height = $RowHeight }
})
$script:gone = 0; $script:seen = $false
Show-State
$strip.Add_FormClosed({ $timer.Stop(); $cover.Close(); [Windows.Forms.Application]::ExitThread() })
$timer.Start()
# (shown by the first tick, once they belong to the VM window)
[Windows.Forms.Application]::Run()
$mutex.ReleaseMutex()

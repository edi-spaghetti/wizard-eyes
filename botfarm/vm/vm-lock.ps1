<#
Input lock for a bot VM's window on this PC: while a script runs in the VM, the host's mouse (and keyboard)
must not reach it. VirtualBox's own "mouse integration" toggle can't be driven (its menu bar is hidden in the
scaled window), so this puts a nearly invisible topmost cover over the VM window that swallows the mouse, and
a small strip on top of it that says what is going on and has a button. Both belong to the VM window (owned
windows, not topmost: user, 2026-12-02, a topmost cover blocked other windows over the VM's place, even with the
VM window minimised): they sit just above it, go behind other windows with it and hide while it is minimised:

    vm-lock.ps1 -Name wizard-eyes-vm7 [-Note "text for the strip"]   # runs until the VM stops (bot-control starts it hidden)

Button "Unlock" = a manual step (e.g. a login): the cover goes away, the strip turns amber and the button says
"Done, lock again". Closes by itself when the VM's window closes. One instance per VM (a second run exits).
This is the seed of the overlay with a button per manual step (BACKLOG).
#>
param([Parameter(Mandatory)][string]$Name, [string]$Note = 'Bot running: the mouse is blocked here')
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

function Get-VmHandle {
    $p = Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Name*" } | Select-Object -First 1
    if ($p) { $p.MainWindowHandle } else { [IntPtr]::Zero }
}

$cover = New-Object Windows.Forms.Form -Property @{ FormBorderStyle = 'None'; TopMost = $false; ShowInTaskbar = $false
    StartPosition = 'Manual'; BackColor = [Drawing.Color]::Black; Opacity = 0.02; Cursor = [Windows.Forms.Cursors]::No }
$strip = New-Object Windows.Forms.Form -Property @{ FormBorderStyle = 'None'; TopMost = $false; ShowInTaskbar = $false
    StartPosition = 'Manual'; Height = 30; Width = 640; BackColor = [Drawing.Color]::FromArgb(30, 80, 140) }
$label = New-Object Windows.Forms.Label -Property @{ ForeColor = [Drawing.Color]::White; AutoSize = $false; Left = 8; Top = 0
    Width = 440; Height = 30; TextAlign = 'MiddleLeft'; Font = New-Object Drawing.Font('Segoe UI', 10); Text = "$Name - $Note" }
$btn = New-Object Windows.Forms.Button -Property @{ Left = 452; Top = 2; Width = 180; Height = 26; Text = 'Unlock (manual step)'
    FlatStyle = 'Flat'; ForeColor = [Drawing.Color]::White }
$strip.Controls.AddRange(@($label, $btn))
$state = @{ locked = $true; owner = [IntPtr]::Zero }
$btn.Add_Click({
    $state.locked = -not $state.locked
    if ($state.locked) {
        $cover.Show(); $strip.BringToFront(); $strip.BackColor = [Drawing.Color]::FromArgb(30, 80, 140)
        $btn.Text = 'Unlock (manual step)'; $label.Text = "$Name - $Note"
    } else {
        $cover.Hide(); $strip.BackColor = [Drawing.Color]::FromArgb(160, 100, 0)
        $btn.Text = 'Done, lock again'; $label.Text = "$Name - UNLOCKED: do your step, then press the button"
    }
})
$timer = New-Object Windows.Forms.Timer -Property @{ Interval = 500 }
$timer.Add_Tick({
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
    $strip.Left = $r.L + [int](($r.R - $r.L - $strip.Width) / 2); $strip.Top = $top
    if (-not $cover.Visible -and $state.locked) { $cover.Show() }
    if (-not $strip.Visible) { $strip.Show() }
})
$script:gone = 0
$strip.Add_FormClosed({ $timer.Stop(); $cover.Close(); [Windows.Forms.Application]::ExitThread() })
$timer.Start()
# (shown by the first tick, once they belong to the VM window)
[Windows.Forms.Application]::Run()
$mutex.ReleaseMutex()

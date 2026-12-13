<#
A remote VM's screen in a window on this PC, to play by hand or watch (hand-play.ps1 and bot-control.ps1 open it
through Show-VmWindow; fine by hand too). Runs until the window is closed.

    remote-screen.ps1 -Vm wizard-eyes-vm15 [-Viewer browser|vnc]

browser (the default, user 2026-12-13: the whole VM screen scaled to the window, maximised or not): the planner's
player page (/play/<vm>?desk=1, noVNC) in an app window of Chrome (else Edge) with its own profile per VM, so it is
its own process. The planner relays the VNC (planner/vnc.py: its SSH link to the host, the VNC password stays in
the planner); the page comes from 127.0.0.1, which the planner takes as the owner on this PC.

vnc (the old way, kept for a planner that's down): the TigerVNC viewer in %LOCALAPPDATA%\wizard-eyes\tools\
vncviewer64.exe through an SSH tunnel to the host on 127.0.0.1:59<NN>. It can't scale: a 1920x1200 VM doesn't fit
a 1920x1200 monitor. The VM's desktop (Xvfb :0, vm\linux\guest-lima-desktop.sh) has x11vnc on the VM's own
localhost:5901; Lima forwards that to its host's 127.0.0.1:5901 only. The viewer gets the password (Credential
Manager wizard-eyes/vnc/<vm>) as a file that is deleted as soon as it has read it.

vm\vm-lock.ps1 finds the window (this script's child process) for its strip and cover.
#>
param([Parameter(Mandatory)][string]$Vm, [ValidateSet('browser', 'vnc')][string]$Viewer = 'browser',
    [string]$Planner)     # (default: this PC's planner; another one's address to try a planner by hand)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force

$h = Get-VmHost $Vm
if (-not $h) { throw "$Vm is not a remote VM (not in $(Get-HostsFile))" }

if ($Viewer -eq 'browser') {
    $browser = Get-ScreenBrowserPath
    $planner = if ($Planner) { $Planner.TrimEnd('/') } else { Get-PlannerUrl }
    $up = $false
    try { $up = (Invoke-WebRequest -UseBasicParsing "$planner/novnc/core/rfb.js" -TimeoutSec 5).StatusCode -eq 200 } catch { }
    if (-not $browser) { Write-Warning 'no Chrome or Edge: the VNC viewer instead'; $Viewer = 'vnc' }
    elseif (-not $up) { Write-Warning "the planner doesn't answer at ${planner}: the VNC viewer instead"; $Viewer = 'vnc' }
}

if ($Viewer -eq 'browser') {
    # (a profile of its own per VM: the window is then its own browser process, which this script waits on and
    # vm-lock.ps1 / Close-RemoteScreen find; the profile keeps the window's size and place for next time)
    $profileDir = Join-Path $env:LOCALAPPDATA "wizard-eyes\screen-windows\$Vm"
    New-Item -ItemType Directory -Force $profileDir | Out-Null
    $url = "$planner/play/$([uri]::EscapeDataString($Vm))?desk=1"
    $b = Start-Process $browser -PassThru -ArgumentList @("--app=$url", "--user-data-dir=`"$profileDir`"",
        '--no-first-run', '--no-default-browser-check', '--disable-sync', '--disable-features=Translate',
        '--window-size=1500,960')
    $b.WaitForExit()
    exit 0
}

if (-not (Test-Path (Get-VncViewerPath))) { throw "no VNC viewer at $(Get-VncViewerPath) (TigerVNC's vncviewer64.exe)" }
$port = Get-RemoteScreenPort $Vm
$pwFile = Join-Path $env:LOCALAPPDATA "wizard-eyes\vnc-$Vm-$PID.tmp"
[IO.File]::WriteAllBytes($pwFile, (ConvertTo-VncPasswordBytes (Get-VncPassword $Vm)))

$tunnel = Start-Process ssh.exe -WindowStyle Hidden -PassThru -ArgumentList @(
    '-N', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=15',
    '-i', "`"$(Get-HostKeyFile $h)`"", '-L', "127.0.0.1:${port}:127.0.0.1:5901", $h.ssh)
try {
    $deadline = (Get-Date).AddSeconds(20)
    while ($true) {
        $c = New-Object Net.Sockets.TcpClient
        try { $c.Connect('127.0.0.1', $port); $c.Close(); break } catch { $c.Close() }
        if ($tunnel.HasExited) { throw "the SSH tunnel to $($h.Name) closed (exit $($tunnel.ExitCode))" }
        if ((Get-Date) -gt $deadline) { throw "the SSH tunnel to $($h.Name) did not come up" }
        Start-Sleep -Milliseconds 300
    }
    $v = Start-Process (Get-VncViewerPath) -PassThru -ArgumentList @('-passwd', "`"$pwFile`"", '-Shared=1', "127.0.0.1::$port")
    Start-Sleep 4
    Remove-Item $pwFile -ErrorAction SilentlyContinue
    $v.WaitForExit()
}
finally {
    Remove-Item $pwFile -ErrorAction SilentlyContinue
    if (-not $tunnel.HasExited) { Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue }
}

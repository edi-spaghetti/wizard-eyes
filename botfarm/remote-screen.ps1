<#
A remote VM's screen in a window on this PC, to play by hand or watch (hand-play.ps1 opens it through Show-VmWindow;
fine by hand too). Runs until the window is closed, then closes its tunnel.

    remote-screen.ps1 -Vm wizard-eyes-vm14

The VM's desktop (Xvfb :0, vm\linux\guest-lima-desktop.sh) has x11vnc on the VM's own localhost:5901; Lima forwards
that to its host's 127.0.0.1:5901 only. This PC reaches it through an SSH tunnel to the host (over Tailscale), on
127.0.0.1:59<NN>. Nothing listens on the host's network. The VNC password is in Credential Manager
(wizard-eyes/vnc/<vm>); the viewer gets it as a password file that is deleted as soon as it has read it.
Needs the TigerVNC viewer in %LOCALAPPDATA%\wizard-eyes\tools\vncviewer64.exe.
#>
param([Parameter(Mandatory)][string]$Vm)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force

$h = Get-VmHost $Vm
if (-not $h) { throw "$Vm is not a remote VM (not in $(Get-HostsFile))" }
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

<#
.SYNOPSIS
    Build a Linux bot VM on a remote host (a Mac with Lima; botfarm\hosts.ps1), driven from this PC over SSH. The
    planner's lima_create job runs it (Add a bot with a remote host, Build); fine by hand too.

.DESCRIPTION
    The 2026-12-11 recipe for vm14 made into one run (user, 2026-12-12). Safe to re-run: each stage checks whether
    it's done.

      1. Checks     the host answers, Lima is there, room for one more VM: memory (at most (GB - 8) / 4 VMs, so
                    2 on a 16 GB Mac) and disk (at least 10 GB left after the VM's ~9 GB)
      2. Name       the VM's machine name and person (machine-names.json / vm-users.json, as for local VMs);
                    the VM is put in the hosts register (hosts.ps1 -AddVm) so every helper can reach it
      3. Create     limactl create from template:debian-13 (Apple's virtualisation on a Mac), -Cpus / -MemoryGB /
                    -DiskGB, the person as its user, nothing of the host's mounted; then started
      4. Setup      machine name, vm\linux\guest-linux-setup.sh (sudo, no updates, Bolt), then
                    vm\linux\guest-lima-desktop.sh (Xvfb :0, xfwm4, VNC on the VM only; its password kept here)
      5. Engine     the engine and the farm's repo at the chosen commits + the engine's Linux setup
      6. VPN        the VM's Proton WireGuard config (Credential Manager wizard-eyes/vpn/<vm>; -VpnFrom moves a kept
                    one over from a deleted VM) and the lock; checked: the exit address is neither this PC's nor
                    the host's
    Nothing in the VM contacts Jagex before stage 6 (Debian packages and Bolt come from the host's own address).

    While it runs, a progress page shows on the host's screen (user, 2026-12-12): a local HTML file the host's
    browser opens, refreshed every few seconds. No AppleScript (that would ask the host's owner for permission).

    A line per step; the job's result (RESULT {...}) names the code put in.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File botfarm\vm\new-lima-vm.ps1 -Name wizard-eyes-vm15 -HostName mac-mini -VpnFrom wizard-eyes-vm14
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$HostName,
    [string]$Farm,
    [string]$EngineRef,
    [string]$FarmRef,
    # a deleted VM whose kept VPN config this VM takes over (vm-delete.ps1 -KeepVpn)
    [string]$VpnFrom,
    [int]$Cpus = 4,
    [int]$MemoryGB = 4,
    [int]$DiskGB = 20,
    [string]$Screen = '1920x1200',
    # free disk the host keeps after the new VM (GB), and what one VM takes on it
    [int]$KeepFreeGB = 10,
    [int]$VmDiskGB = 9,
    # don't show the progress page on the host's screen
    [switch]$NoProgress
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot '..\lib\BotFarm.psm1') -Force -DisableNameChecking
$fm = Get-Farm $Farm

function Write-Step([string]$t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Write-Ok([string]$t) { Write-Host "   OK   $t" -ForegroundColor Green }
function Write-Info([string]$t) { Write-Host "        $t" }

if ($Name -notmatch '^wizard-eyes-vm\d{1,3}$') { throw "bad VM name $Name (wizard-eyes-vm<N>)" }
if ($VpnFrom -and $VpnFrom -notmatch '^[\w-]{3,40}$') { throw "bad -VpnFrom $VpnFrom" }
if ($Screen -notmatch '^\d{3,5}x\d{3,5}$') { throw "bad -Screen $Screen" }
$h = Get-FarmHost $HostName
if (-not $h) { throw "no host $HostName in $(Get-HostsFile) (botfarm\hosts.ps1 -Add)" }
$other = Get-VmHost $Name
if ($other -and $other.Name -ne $HostName) { throw "$Name is on $($other.Name) already" }
if (-not $other -and (Get-VBoxManage) -and ((Invoke-VBox @('list', 'vms') -AllowFail) -match [regex]::Escape("`"$Name`""))) {
    throw "$Name is a VirtualBox VM of this PC"
}

# --- the progress page on the host's screen ------------------------------------------------------------
$Stages = 'Checks', 'Name', 'Create the VM', 'Setup and desktop', 'Engine', 'VPN'
$ProgressFile = "wizard-eyes-host/build-$Name.html"
$script:Opened = $false
function Show-Progress([int]$At, [string]$Note, [switch]$Done, [switch]$Failed) {
    if ($NoProgress) { return }
    $enc = { param($t) [Net.WebUtility]::HtmlEncode($t) }
    $rows = for ($i = 0; $i -lt $Stages.Count; $i++) {
        $mark = if ($Done -or $i -lt $At) { '&#10003;' } elseif ($i -eq $At) { if ($Failed) { '!' } else { '&#8230;' } } else { '' }
        $cls = if ($Done -or $i -lt $At) { 'ok' } elseif ($i -eq $At) { if ($Failed) { 'bad' } else { 'now' } } else { 'todo' }
        "<li class='$cls'><span>$mark</span>$(& $enc $Stages[$i])</li>"
    }
    $head = if ($Done) { "$Name is ready" } elseif ($Failed) { "Building $Name stopped" } else { "Building $Name" }
    $refresh = if ($Done -or $Failed) { '' } else { "<meta http-equiv='refresh' content='5'>" }
    $html = "<!doctype html><meta charset='utf-8'>$refresh<title>$(& $enc $head)</title>" +
        "<style>body{font:16px/1.5 -apple-system,system-ui,sans-serif;max-width:34em;margin:3em auto;padding:0 1em}" +
        "ol{list-style:none;padding:0}li{margin:.4em 0}li span{display:inline-block;width:1.6em;font-weight:700}" +
        ".ok{color:#2e7d32}.now{color:#b26a00;font-weight:600}.bad{color:#c62828;font-weight:600}.todo{color:#888}" +
        "p{color:#555}</style><h1 style='font-size:1.3em'>$(& $enc $head)</h1>" +
        "<p>The farm is building a virtual machine on this Mac. It runs in the background: you can keep using the Mac, " +
        "and close this page whenever you like.</p><ol>$($rows -join '')</ol>" +
        $(if ($Note) { "<p>$(& $enc $Note)</p>" } else { '' }) +
        "<p style='font-size:.85em'>Updated $(Get-Date -Format 'HH:mm:ss')</p>"
    try {
        Invoke-HostCommand $h "mkdir -p wizard-eyes-host && cat > $ProgressFile" -InputText $html -TimeoutSec 30 | Out-Null
        if (-not $script:Opened) {
            Invoke-HostCommand $h "open $ProgressFile" -TimeoutSec 30 -AllowFail | Out-Null
            $script:Opened = $true
        }
    } catch { Write-Info "(progress page: $($_.Exception.Message))" }
}

# Lima's view of the VM on this host ('' when it isn't there): before it is in the register too
function Get-Status {
    $out = Invoke-Lima $h @('list', '--json', $Name) -TimeoutSec 60 -AllowFail
    $line = @($out -split "`r?`n" | Where-Object { $_ -like '{*' })[0]
    if ($line) { "$(($line | ConvertFrom-Json).status)" } else { '' }
}

$at = 0
try {
    # -----------------------------------------------------------------------------------------------
    Write-Step '1. Checks'
    Show-Progress 0
    $lima = "$(Invoke-Lima $h @('--version') -TimeoutSec 60)".Trim()
    Write-Ok "$HostName answers ($lima)"
    $status = Get-Status
    if (-not $status) {
        $memGB = [math]::Floor([double]"$(Invoke-HostCommand $h 'sysctl -n hw.memsize' -TimeoutSec 30)".Trim() / 1GB)
        $freeGB = [int]"$(Invoke-HostCommand $h 'bash -s' -InputText "df -g ~ | awk 'NR==2 {print `$4}'" -TimeoutSec 30)".Trim()
        $vms = @((Invoke-Lima $h @('list', '--json') -TimeoutSec 60 -AllowFail) -split "`r?`n" | Where-Object { $_ -like '{*' })
        $most = [math]::Max(0, [math]::Floor(($memGB - 8) / $MemoryGB))
        Write-Info "$memGB GB memory, $freeGB GB free disk, $($vms.Count) VM(s) there (room for $most)"
        if ($vms.Count -ge $most) { throw "$HostName has $($vms.Count) VM(s) already: $most at most with $memGB GB of memory" }
        if ($freeGB - $VmDiskGB -lt $KeepFreeGB) {
            throw "$HostName has $freeGB GB free: a VM takes about $VmDiskGB GB and $KeepFreeGB GB must stay free"
        }
        Write-Ok 'room for it'
    } else { Write-Ok "$Name is on $HostName already ($status): carrying on with it" }
    # its VPN config, before anything is built (no VM goes online for the game without one)
    $vpnTarget = Get-VpnConfigTarget $Name
    if ($VpnFrom -and -not (Get-StoredSecret $vpnTarget)) {
        $kept = Get-StoredSecret (Get-VpnConfigTarget $VpnFrom)
        if (-not $kept) { throw "no kept VPN config of $VpnFrom ($(Get-VpnConfigTarget $VpnFrom))" }
        if (Get-VmHost $VpnFrom) { throw "$VpnFrom still exists: one VM per VPN config" }
        Set-StoredSecret $vpnTarget $kept 'wireguard'
        $kept = $null
        & cmdkey.exe "/delete:$(Get-VpnConfigTarget $VpnFrom)" 2>&1 | Out-Null
        Remove-KeptVpn $VpnFrom
        Write-Ok "$VpnFrom's VPN config moved over to $Name"
    }
    if (-not (Get-StoredSecret $vpnTarget)) {
        throw "no VPN config for $Name ($vpnTarget): enter it on the setup page first, or pick a kept one"
    }
    Write-Ok "VPN config $(Get-WireGuardServer (Get-StoredSecret $vpnTarget))"

    # -----------------------------------------------------------------------------------------------
    $at = 1; Write-Step '2. Name'; Show-Progress 1
    $person = Get-VmPerson $Name
    $machine = Get-MachineName $Name
    if ($person.user -notmatch '^[a-z][a-z0-9]{1,31}$' -or $person.full -notmatch '^[A-Za-z][A-Za-z .-]{0,60}$') {
        throw "the person for $Name can't be a Lima user as it is: $($person.user) ($($person.full))"
    }
    if (-not $other) {
        & (Join-Path $PSScriptRoot '..\hosts.ps1') -HostName $HostName -AddVm $Name -Screen $Screen 6>$null | Out-Null
    }
    Write-Ok "machine $machine, user $($person.user) ($($person.full)); in the register on $HostName"

    # -----------------------------------------------------------------------------------------------
    $at = 2; Write-Step '3. Create the VM'; Show-Progress 2
    if (-not $status) {
        $limactl = if ($h.limactl) { "$($h.limactl)" } else { '~/wizard-eyes-host/lima/bin/limactl' }
        $set = ".mounts = [] | .user.name = `"$($person.user)`" | .user.comment = `"$($person.full)`" | .user.home = `"/home/$($person.user)`""
        # (on stdin: the quotes would not survive the host's shell on a command line)
        $sh = "set -eo pipefail`n$limactl create --tty=false --name=$Name --vm-type=vz --cpus=$Cpus --memory=$MemoryGB --disk=$DiskGB " +
            "--set '$set' template:debian-13 2>&1 | tail -3`n"
        Invoke-HostCommand $h 'bash -s' -InputText $sh -TimeoutSec 900 | ForEach-Object { if ("$_".Trim()) { Write-Info "$_".Trim() } }
        Write-Ok "created ($Cpus CPUs, $MemoryGB GB, $DiskGB GB disk, nothing mounted)"
        $status = Get-Status
    }
    if ($status -ne 'Running') {
        Invoke-Lima $h @('start', '--tty=false', $Name) -TimeoutSec 1200 | Out-Null
        if ((Get-Status) -ne 'Running') { throw "$Name did not start on $HostName" }
    }
    Write-Ok 'running'

    Use-VmPassword {
        # -------------------------------------------------------------------------------------------
        $script:at = 3; Write-Step '4. Setup and desktop'; Show-Progress 3
        Invoke-Guest $Name "hostnamectl set-hostname $machine && grep -q ' $machine`$' /etc/hosts || echo '127.0.1.1 $machine' >> /etc/hosts" 60 -Root | Out-Null
        $state = (Invoke-Guest $Name 'flatpak info --system com.adamcake.Bolt >/dev/null 2>&1 && echo BOLT=yes' 60 -AllowFail) -join ' '
        if ($state -match 'BOLT=yes') { Write-Ok 'set up already' }
        else {
            $script = Copy-LinuxScript $Name 'guest-linux-setup.sh'
            $out = (Invoke-Guest $Name "bash '$script' '$($person.user)'" 1800 -Root) -join "`n"
            $out -split "`n" | Where-Object { $_ -and $_ -notmatch 'SETUP-OK' } | ForEach-Object { Write-Info $_ }
            if ($out -notmatch 'SETUP-OK') { throw "setup failed in ${Name}: $(($out -replace '(?s).*SETUP-FAILED: ', '').Trim())" }
            Write-Ok "machine $machine, Bolt"
        }
        $script = Copy-LinuxScript $Name 'guest-lima-desktop.sh'
        $pwIn = "$(Get-GuestDrop $Name)/vnc-pw"
        Set-GuestText $Name $pwIn (Get-VncPassword $Name)
        $out = (Invoke-Guest $Name "bash '$script' '$pwIn' $Screen; touch ~/.Xauthority" 900) -join "`n"
        if ($out -notmatch 'DESKTOP-OK') { throw "the desktop did not come up in ${Name}: $(($out -replace '(?s).*DESKTOP-FAILED: ', '').Trim())" }
        Write-Ok "desktop $Screen, VNC on the VM only"

        # -------------------------------------------------------------------------------------------
        $script:at = 4; Write-Step '5. Engine'; Show-Progress 4
        $script:code = Invoke-LinuxProvision $Name $fm $EngineRef $FarmRef { param($t) Write-Info $t }
        Write-Ok "engine $($script:code.engine.version), $($fm.RepoName) $($script:code.farm.version)"

        # -------------------------------------------------------------------------------------------
        $script:at = 5; Write-Step '6. VPN'; Show-Progress 5
        $st = Start-GuestWireGuard ([pscustomobject]@{ Vm = $Name }) { param($t) Write-Info $t }
        Write-Ok "connected, exit $($st.exit_ip), lock on"
    }
    Show-Progress $Stages.Count -Done -Note 'Nothing more to do here: the farm takes it from here.'
    Write-Host "`nOK $Name is built on $HostName"
    Write-JobResult @{ code = $script:code; vms = @($Name); host = $HostName }
} catch {
    Show-Progress $script:at -Failed -Note 'The farm owner has been told; nothing needs doing on this Mac.'
    throw
}

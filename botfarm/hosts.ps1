<#
The register of remote hosts (other computers whose VMs this PC drives over SSH; lib\BotFarm.psm1 "remote hosts"),
%LOCALAPPDATA%\wizard-eyes\hosts.json.

    hosts.ps1                                    # list the hosts, their VMs, and check each (SSH, limactl, room)
    hosts.ps1 -Json                              # the same as one line of JSON (the planner reads it)
    hosts.ps1 -Add mac-mini -Ssh rsvm@100.96.189.9 -Key motherbear_mac_ed25519
    hosts.ps1 -HostName mac-mini -AddVm wizard-eyes-vm14 [-Screen 1920x1200]
    hosts.ps1 -HostName mac-mini -RemoveVm wizard-eyes-vm14     # forgets it here (the VM itself is left alone)

-Key: a file in ~\.ssh or a full path; its public half is in the host user's authorized_keys (from= this PC's
Tailscale address). The host needs Lima (limactl at ~/wizard-eyes-host/lima/bin, or -Limactl).
#>
param(
    [string]$Add, [string]$Ssh, [string]$Key, [string]$Limactl, [string]$Gateway,
    [string]$HostName, [string]$AddVm, [string]$RemoveVm, [string]$Screen,
    [switch]$Json
)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force -DisableNameChecking

$all = Get-FarmHosts
if ($Add) {
    if ($Add -notmatch '^[a-z0-9][a-z0-9-]{1,30}$') { throw "host names are lower-case letters, digits and -: $Add" }
    if (-not $Ssh -or $Ssh -notmatch '^[\w.-]+@[\w.:-]+$') { throw '-Ssh user@address' }
    if (-not $Key) { throw '-Key <file in ~\.ssh>' }
    $old = $all.PSObject.Properties[$Add]
    $entry = [ordered]@{ ssh = $Ssh; key = $Key; hypervisor = 'lima'
        vms = if ($old -and $old.Value.vms) { $old.Value.vms } else { [pscustomobject]@{} } }
    if ($Limactl) { $entry.limactl = $Limactl }
    if ($Gateway) { $entry.guest_gateway = $Gateway }
    $all | Add-Member -NotePropertyName $Add -NotePropertyValue ([pscustomobject]$entry) -Force
    Save-FarmHosts $all
    [void](Get-HostKeyFile (Get-FarmHost $Add))
    Write-Host "host $Add saved"
    exit
}
if ($AddVm -or $RemoveVm) {
    if (-not $HostName -or -not $all.PSObject.Properties[$HostName]) { throw "-HostName <one of: $(@($all.PSObject.Properties.Name) -join ', ')>" }
    $h = $all.$HostName
    if (-not $h.vms) { $h | Add-Member -NotePropertyName vms -NotePropertyValue ([pscustomobject]@{}) -Force }
    if ($AddVm) {
        if ($AddVm -notmatch '^[\w-]{3,40}$') { throw "bad VM name $AddVm" }
        $other = Get-VmHost $AddVm
        if ($other -and $other.Name -ne $HostName) { throw "$AddVm is on $($other.Name) already" }
        if (Get-VBoxManage) {
            if ((Invoke-VBox @('list', 'vms') -AllowFail) -match [regex]::Escape("`"$AddVm`"")) { throw "$AddVm is a VirtualBox VM of this PC" }
        }
        $vm = [ordered]@{ type = 'linux' }
        if ($Screen) { if ($Screen -notmatch '^\d{3,5}x\d{3,5}$') { throw '-Screen WIDTHxHEIGHT' }; $vm.screen = $Screen }
        $h.vms | Add-Member -NotePropertyName $AddVm -NotePropertyValue ([pscustomobject]$vm) -Force
        Save-FarmHosts $all
        Write-Host "$AddVm is on $HostName"
    } else {
        $h.vms.PSObject.Properties.Remove($RemoveVm)
        Save-FarmHosts $all
        Write-Host "$RemoveVm forgotten (on $HostName it is left as it is)"
    }
    exit
}

# list + check
$report = [ordered]@{}
foreach ($name in @($all.PSObject.Properties.Name)) {
    $h = Get-FarmHost $name
    $r = [ordered]@{ ssh = $h.ssh; hypervisor = 'lima'; reachable = $false; vms = [ordered]@{} }
    try {
        $info = Invoke-HostCommand $h 'uname -m; sysctl -n hw.memsize hw.ncpu 2>/dev/null || nproc; df -k /System/Volumes/Data 2>/dev/null || df -k /; sw_vers -productVersion 2>/dev/null' -TimeoutSec 30
        $lines = @($info -split "`r?`n" | Where-Object { $_ })
        $r.reachable = $true
        $r.arch = $lines[0]
        if ($lines[1] -match '^\d{9,}$') { $r.memory_gb = [math]::Round([double]$lines[1] / 1GB, 1); $r.cpus = [int]$lines[2] }
        $df = @($lines | Where-Object { $_ -match '^/dev/' })[0]
        if ($df) { $f = $df -split '\s+'; $r.disk_free_gb = [math]::Round([double]$f[3] / 1MB, 1) }
        $r.os = @($lines | Where-Object { $_ -match '^\d+\.\d+' })[-1]
        $v = Invoke-Lima $h @('--version') -TimeoutSec 30 -AllowFail
        $r.lima = if ($v -match 'version\s+(\S+)') { $Matches[1] } else { $null }
    } catch { $r.error = $_.Exception.Message }
    if ($r.reachable) {
        $lima = Get-RemoteVms
        foreach ($vm in @($h.vms.PSObject.Properties.Name)) { $r.vms[$vm] = $lima[$vm] }
    } else {
        foreach ($vm in @($h.vms.PSObject.Properties.Name)) { $r.vms[$vm] = 'Unknown' }
    }
    $report[$name] = $r
}
if ($Json) { [Console]::Out.WriteLine(($report | ConvertTo-Json -Compress -Depth 5)); exit }
if (-not $report.Count) { Write-Host "no remote hosts ($(Get-HostsFile))"; exit }
foreach ($name in $report.Keys) {
    $r = $report[$name]
    if (-not $r.reachable) { Write-Host "$name ($($r.ssh)): NOT REACHABLE $($r.error)"; continue }
    Write-Host ("{0} ({1}): {2}, {3} CPUs, {4} GB memory, {5} GB disk free, macOS {6}, Lima {7}" -f
        $name, $r.ssh, $r.arch, $r.cpus, $r.memory_gb, $r.disk_free_gb, $r.os, $r.lima)
    foreach ($vm in $r.vms.Keys) { Write-Host "    $vm  $($r.vms[$vm])" }
}

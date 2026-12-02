<#
.SYNOPSIS
    Build a Linux bot VM (VirtualBox, Debian 13 + Xfce), or the Linux template
    clones are made from, or finish / refresh one that already exists. The
    Linux side of new-bot-vm.ps1 (user, 2026-12-02: the VM type is chosen per
    bot when it's provisioned).

.DESCRIPTION
    Runs on the host. Safe to re-run: each stage checks whether it's done.

      1. Checks       VirtualBox >= 7.1, the Debian netinst ISO (downloaded
                      and checked against its SHA256SUMS when missing), disk
      2. Login        the VMs' shared password (Credential Manager
                      wizard-eyes/vm-user, never printed); the user is a human
                      name of the VM's own (lib Get-VmPerson)
      3. Create       BIOS, VMSVGA, NAT (the host at 10.0.2.2), USB tablet;
                      marked as a Linux VM (extradata wizard-eyes/vm-type)
      4. Install      unattended Debian (vm\linux\debian-preseed.cfg: Xfce on
                      X11, Flatpak, WireGuard, nftables) + Guest Additions
      5. Wait         until guest control answers; install media ejected and
                      VirtualBox's answer files (the password hash) deleted
      6. Setup        vm\linux\guest-linux-setup.sh as root (sudo -S once, with
                      the password from a file that is then deleted): sudo with
                      no password for the user, auto-login, no screen lock,
                      no automatic updates, the Bolt launcher; restart into
                      the desktop
      7. Screen       -Width x -Height
      8. Provision    the engine repo and the farm's repo (git bundles from
                      this PC) + the read-only R2 config (guest-linux-provision.sh).
                      The engine itself (venv, bot scripts) is not ported to
                      Linux yet: these VMs are for hand play in Bolt so far

    -Template, instead of 7-8: guest-linux-generalize.sh (machine-id emptied,
    caches and logs cleared), powered off, marked wizard-eyes/template = linux.
    Never needs a hypervisor change (unlike Windows installs).

    -CloneFrom a Linux template: a linked clone (stage 3), then 6P instead of
    6: its own machine name and person (guest-linux-person.sh), restarted into
    them, the template's user removed.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File botfarm\vm\new-linux-vm.ps1 -Name wizard-eyes-ltpl1 -Template

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File botfarm\vm\new-linux-vm.ps1 -Name wizard-eyes-vm9 -CloneFrom wizard-eyes-ltpl1
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Name,
    # the farm whose repo goes in too (default: this machine's default farm)
    [string]$Farm,
    # the Debian netinst ISO (default: the newest in %USERPROFILE%\VirtualBox VMs\iso, else downloaded)
    [string]$Iso,
    [int]$MemoryMB = 0,
    [int]$Cpus = 0,
    [int]$DiskGB = 0,
    [int]$Width = 0,
    [int]$Height = 0,
    [int]$InstallTimeoutMin = 90,
    [string]$EngineRef,
    [string]$FarmRef,
    # stop after the setup (no provisioning)
    [switch]$NoProvision,
    # a linked clone of this Linux template (it must be powered off and kept)
    [string]$CloneFrom,
    # build the Linux template: Debian, the setup, no logins, no repos; generalized, powered off
    [switch]$Template
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot '..\lib\BotFarm.psm1') -Force
$fm = Get-Farm $Farm
$Engine = $fm.Engine
$d = $fm.Def.vm_defaults
if (-not $MemoryMB) { $MemoryMB = if ($d.memory_mb) { $d.memory_mb } else { 4096 } }
if (-not $Cpus) { $Cpus = if ($d.cpus) { $d.cpus } else { 4 } }
if (-not $DiskGB) { $DiskGB = if ($d.disk_gb) { [Math]::Min([int]$d.disk_gb, 40) } else { 40 } }
if (-not $Width) { $Width = if ($d.width) { $d.width } else { 1920 } }
if (-not $Height) { $Height = if ($d.height) { $d.height } else { 1200 } }

function Write-Step([string]$t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Write-Ok([string]$t) { Write-Host "   OK   $t" -ForegroundColor Green }
function Write-Info([string]$t) { Write-Host "        $t" }

# guest control answers (Guest Additions up); with -Desktop also: the user's Xfce session is running
function Test-GuestUp([switch]$Desktop) {
    $code = if ($Desktop) { "pgrep -u `$(id -u) -x xfce4-session >/dev/null && echo GUEST=desktop || echo GUEST=up" } else { 'echo GUEST=up' }
    $r = try { (Invoke-Guest $Name $code 30 -AllowFail) -join ' ' } catch { '' }
    if ($Desktop) { $r -match 'GUEST=desktop' } else { $r -match 'GUEST=(up|desktop)' }
}
function Wait-Guest([int]$Minutes, [string]$What, [switch]$Desktop) {
    $started = Get-Date; $end = $started.AddMinutes($Minutes)
    while (-not (Test-GuestUp -Desktop:$Desktop)) {
        $state = (Get-VmInfo $Name)['VMState']
        if ($state -in 'poweroff', 'aborted' -and ((Get-Date) - $started).TotalSeconds -gt 45) { throw "$Name stopped ($state) before $What" }
        if ((Get-Date) -gt $end) { throw "${Name}: no $What after $Minutes min (screen: $(Save-VmScreenshot $Name wait))" }
        Write-Info ("{0:HH:mm} waiting for {1}..." -f (Get-Date), $What)
        Start-Sleep 30
    }
}
function Restart-Guest([string]$What) {
    Invoke-Guest $Name '( sleep 2; systemctl reboot ) >/dev/null 2>&1 &' 60 -Root -AllowFail | Out-Null
    Start-Sleep 40
    Wait-Guest 10 $What -Desktop
}

# ---------------------------------------------------------------------------
Write-Step '1. Checks'
if (-not (Get-VBoxManage)) { throw 'VirtualBox is not installed' }
$ver = (Invoke-VBox @('--version')).Trim()
if ([version]($ver -replace 'r\d+$', '') -lt [version]'7.1') { throw "VirtualBox $ver is too old (need 7.1+)" }
Write-Ok "VirtualBox $ver"
$vm = Get-VmInfo $Name
$exists = $vm.ContainsKey('VMState')
if ($exists -and -not (Test-LinuxVm $Name)) { throw "$Name exists and is not a Linux VM (new-bot-vm.ps1 builds Windows ones)" }
if ($exists -and (Test-LinuxTemplate $Name)) { throw "$Name is a finished Linux template: it is never started again (delete it to build it anew)" }
$installed = $false; $cloned = $false
if (-not $exists -and -not $CloneFrom) {
    if (-not $Iso) { $Iso = Get-LinuxIso { param($t) Write-Info $t } }
    if (-not (Test-Path $Iso)) { throw "Debian ISO not found: $Iso" }
    $free = (Get-PSDrive C).Free / 1GB
    if ($free -lt 20) { throw ("Only {0:N0} GB free on C: (a Linux VM needs ~10-15 GB)" -f $free) }
    Write-Ok ("ISO {0}, {1:N0} GB free" -f (Split-Path $Iso -Leaf), $free)
}

Write-Step '2. VM login'
if (-not (Get-VmPassword)) { [void](New-VmPassword); Write-Ok "new password stored in Credential Manager ($VmCredential)" }
else { Write-Ok "using stored password ($VmCredential)" }

Use-VmPassword {
    if (-not $exists -and $CloneFrom) {
        Write-Step "3. Linked clone of $CloneFrom"
        if (-not (Test-LinuxTemplate $CloneFrom)) { throw "$CloneFrom is not a finished Linux template (new-linux-vm.ps1 -Name $CloneFrom -Template)" }
        $srcState = (Get-VmInfo $CloneFrom)['VMState']
        if ($srcState -ne 'poweroff') { throw "$CloneFrom is '$srcState'; a template stays powered off" }
        # this VM's own person first (kept in vm-users.json), then the template's user until 6P swaps them
        $person = Get-VmPerson $Name
        $tplUser = Get-GuestUser $CloneFrom
        $snap = "clone-base-$Name"
        Invoke-VBox @('snapshot', $CloneFrom, 'take', $snap) | Out-Null
        Invoke-VBox @('clonevm', $CloneFrom, '--snapshot', $snap, '--options', 'link', '--name', $Name, '--register') -TimeoutSec 600 | Out-Null
        Invoke-VBox @('modifyvm', $Name, '--memory', "$MemoryMB", '--cpus', "$Cpus") | Out-Null
        Clear-VmTemplate $Name
        Set-VmType $Name 'linux'
        Set-VmPerson $Name ([pscustomobject]@{ user = $tplUser; full = $null })
        $cloned = $true; $exists = $true
        Write-Ok "$Name cloned; its person: $($person.user) ($($person.full))"
        Start-FarmVm $Name
        Write-Ok 'started (headless, fast cores)'
    }
    elseif (-not $exists) {
        Write-Step '3. Create VM'
        Invoke-VBox @('createvm', '--name', $Name, '--ostype', 'Debian13_64', '--register') | Out-Null
        Set-VmType $Name 'linux'
        Invoke-VBox @('modifyvm', $Name, '--memory', "$MemoryMB", '--cpus', "$Cpus", '--firmware', 'bios',
            '--graphicscontroller', 'vmsvga', '--accelerate3d', 'off', '--vram', '128',
            '--nic1', 'nat', '--nat-localhostreachable1', 'on',   # (the host's 127.0.0.1 at 10.0.2.2)
            '--audio-enabled', 'off', '--clipboard-mode', 'bidirectional', '--mouse', 'usbtablet', '--rtc-use-utc', 'on') | Out-Null
        $dir = Split-Path (Get-VmInfo $Name)['CfgFile']
        $disk = Join-Path $dir "$Name.vdi"
        Invoke-VBox @('createmedium', 'disk', '--filename', $disk, '--size', "$($DiskGB * 1024)", '--format', 'VDI') | Out-Null
        Invoke-VBox @('storagectl', $Name, '--name', 'SATA', '--add', 'sata', '--controller', 'IntelAhci', '--portcount', '3', '--hostiocache', 'on') | Out-Null
        Invoke-VBox @('storageattach', $Name, '--storagectl', 'SATA', '--port', '0', '--device', '0', '--type', 'hdd', '--medium', $disk) | Out-Null
        Write-Ok "$Name created ($MemoryMB MB, $Cpus CPUs, $DiskGB GB disk)"

        Write-Step '4. Unattended Debian install'
        # the template's user is a person too (clones replace it with their own)
        $person = Get-VmPerson $Name
        $host1 = if ($Template) { 'template' } else { Get-MachineName $Name }
        $preseed = Join-Path $env:TEMP "botfarm-$PID-preseed.cfg"
        [IO.File]::WriteAllText($preseed, ((Get-Content (Join-Path $PSScriptRoot 'linux\debian-preseed.cfg') -Raw) -replace "`r`n", "`n"), (New-Object Text.UTF8Encoding($false)))
        try {
            Invoke-VBox @('unattended', 'install', $Name, "--iso=$Iso", "--user=$($person.user)", "--user-password-file=$(Get-VmPasswordFile)",
                "--full-user-name=$($person.full)", "--hostname=$host1.local", '--locale=en_GB', '--country=GB', '--time-zone=Europe/London',
                '--install-additions', "--script-template=$preseed") -TimeoutSec 300 | Out-Null
        } catch {
            # (a VM left without an install would pass for built on the next run)
            Invoke-VBox @('unregistervm', $Name, '--delete') -AllowFail | Out-Null
            throw
        } finally { Remove-Item $preseed -ErrorAction SilentlyContinue }
        Invoke-VBox @('startvm', $Name, '--type', 'headless') -TimeoutSec 120 | Out-Null
        $installed = $true
        Write-Ok "install started (headless): user $($person.user) ($($person.full)), machine $host1"
    }
    else {
        Write-Ok "$Name exists ($($vm['VMState'])); skipping create / install"
        if (-not (Test-VmRunning $Name)) { Start-FarmVm $Name; Write-Ok 'started (headless, fast cores)' }
    }

    Write-Step '5. Wait for the guest'
    Wait-Guest $(if ($installed) { $InstallTimeoutMin } else { 10 }) 'guest control (Debian installed, Guest Additions up)'
    Write-Ok 'guest control answers'
    foreach ($port in 1, 2) {
        Invoke-VBox @('storageattach', $Name, '--storagectl', 'SATA', '--port', "$port", '--device', '0',
            '--type', 'dvddrive', '--medium', 'emptydrive', '--forceunmount') -AllowFail | Out-Null
    }
    foreach ($f in Get-ChildItem (Split-Path (Get-VmInfo $Name)['CfgFile']) -Filter 'Unattended-*' -EA 0) {
        if ($f.Extension -in '.iso', '.viso') { Invoke-VBox @('closemedium', 'dvd', $f.FullName) -AllowFail | Out-Null }
        Remove-Item $f.FullName -Force -Recurse
    }
    Write-Ok 'install media ejected, answer files deleted'

    if ($cloned) {
        Write-Step "6P. Its own machine name and person ($($person.user))"
        $mname = Get-MachineName $Name
        $script = Copy-LinuxScript $Name 'guest-linux-person.sh'
        $pwIn = "$(Get-GuestDrop $Name)/pw.txt"
        Copy-ToGuest $Name (Get-VmPasswordFile) $pwIn
        $out = (Invoke-Guest $Name "bash '$script' '$($person.user)' '$($person.full)' '$pwIn' '$mname'; rm -f '$pwIn'" 120 -Root) -join "`n"
        $out -split "`n" | Where-Object { $_ -and $_ -notmatch 'PERSON-OK' } | ForEach-Object { Write-Info $_ }
        if ($out -notmatch 'PERSON-OK') { throw "the clone's person was not set up: $(($out -replace '(?s).*PERSON-FAILED: ', '').Trim())" }
        Set-VmPerson $Name $person
        Restart-Guest "$($person.user)'s desktop"
        $script = Copy-LinuxScript $Name 'guest-linux-person.sh'
        $out = (Invoke-Guest $Name "bash '$script' --remove '$tplUser'" 120 -Root) -join ' '
        if ($out -notmatch 'PERSON-OK') { throw "the template's user $tplUser was not removed: $out" }
        Write-Ok "machine $mname, user $($person.user) ($($person.full)); the template's user $tplUser removed"
    }

    Write-Step '6. Setup (sudo, auto-login, no screen lock, no updates, Bolt)'
    $state = (Invoke-Guest $Name ("sudo -n true 2>/dev/null && echo SUDO=yes; flatpak info --system com.adamcake.Bolt >/dev/null 2>&1 && echo BOLT=yes; " +
        "sudo -n grep -qs '^autologin-user=' /etc/lightdm/lightdm.conf.d/50-wizardeyes.conf 2>/dev/null && echo AUTO=yes") 60 -AllowFail) -join ' '
    if ($state -match 'SUDO=yes' -and $state -match 'BOLT=yes' -and $state -match 'AUTO=yes') { Write-Ok 'already set up' }
    else {
        $script = Copy-LinuxScript $Name 'guest-linux-setup.sh'
        $user = Get-GuestUser $Name
        if ($state -match 'SUDO=yes') { $out = (Invoke-Guest $Name "bash '$script' '$user'" 1800 -Root) -join "`n" }
        else {
            # the first admin work: sudo with the password, once (the script makes it password-free)
            $pwIn = "$(Get-GuestDrop $Name)/pw.txt"
            Copy-ToGuest $Name (Get-VmPasswordFile) $pwIn
            $out = (Invoke-Guest $Name "sudo -S -p '' bash '$script' '$user' < '$pwIn'; rm -f '$pwIn'" 1800) -join "`n"
        }
        $out -split "`n" | Where-Object { $_ -and $_ -notmatch 'SETUP-OK' } | ForEach-Object { Write-Info $_ }
        if ($out -notmatch 'SETUP-OK') { throw "setup failed in ${Name}: $(($out -replace '(?s).*SETUP-FAILED: ', '').Trim())" }
        Write-Ok 'set up; restarting into the desktop'
        Restart-Guest 'the auto-logged-in desktop'
    }
    if (-not (Test-GuestUp -Desktop)) { Wait-Guest 5 'the desktop' -Desktop }
    Write-Ok "desktop up ($(Get-GuestUser $Name), auto-login)"

    if ($Template) {
        Write-Step '7T. Generalize and power off'
        $script = Copy-LinuxScript $Name 'guest-linux-generalize.sh'
        $out = (Invoke-Guest $Name "bash '$script'" 300 -Root) -join ' '
        if ($out -notmatch 'GENERALIZE-OK') { throw "generalize failed in ${Name}: $out" }
        $end = (Get-Date).AddMinutes(5)
        while ((Get-VmInfo $Name)['VMState'] -ne 'poweroff') {
            if ((Get-Date) -gt $end) { throw "$Name did not power off within 5 min of generalizing" }
            Start-Sleep 5
        }
        Set-LinuxTemplate $Name
        Write-Ok "$Name is a Linux template: keep it powered off; clone with -CloneFrom $Name"
        return
    }

    Write-Step '7. Screen'
    # (kept as the VM's own size: Show-VmWindow puts the guest back to it before anything is done by hand there)
    Set-VmScreenSize $Name $Width $Height
    if (Set-VmScreen $Name 60) { Write-Ok "${Width}x$Height" } else { Write-Info "the screen is not ${Width}x$Height yet (set again when its window opens)" }
    if ($NoProvision) { Write-Info 'stopping here (-NoProvision)'; return }

    Write-Step '8. Provision (repos, R2 read config)'
    $drop = Get-GuestDrop $Name
    $stage = Join-Path $env:TEMP "botfarm-vm-$PID"
    New-Item -ItemType Directory -Force $stage | Out-Null
    $remotes = [ordered]@{}
    $code = Get-FarmCode $fm $EngineRef $FarmRef
    foreach ($r in @(@{ Dir = $Engine; Code = $code.engine }, @{ Dir = $fm.Repo; Code = $code.farm })) {
        $leaf = Split-Path $r.Dir -Leaf
        $tmp = "botfarm-provision-$PID"
        git -C $r.Dir branch -f -q $tmp $r.Code.commit
        $refs = @($tmp, 'HEAD')
        git -C $r.Dir show-ref -q --verify refs/heads/main
        if ($LASTEXITCODE -eq 0) { $refs += 'main' }
        try {
            git -C $r.Dir bundle create -q (Join-Path $stage "$leaf.bundle") @refs
            if ($LASTEXITCODE -ne 0) { throw "git bundle of $leaf failed" }
        } finally { git -C $r.Dir branch -D -q $tmp }
        $remotes[$leaf] = [ordered]@{ url = (git -C $r.Dir remote get-url origin); code = $r.Code }
    }
    Write-Utf8 (Join-Path $stage 'remotes.json') ($remotes | ConvertTo-Json -Depth 5)
    # (read-only R2 access only; this engine may have none yet: the bots that need it don't run on Linux yet)
    $assets = Join-Path $Engine 'config\assets.local.json'
    if (Test-Path $assets) {
        $cfg = Get-Content $assets -Raw | ConvertFrom-Json
        $ro = [ordered]@{ backend = $cfg.backend; local_dir = ''; r2 = $cfg.r2 }
        Write-Utf8 (Join-Path $stage 'assets.local.json') ($ro | ConvertTo-Json -Depth 5)
    } else { Write-Info "no R2 config in this engine ($assets): none goes in" }
    $script = Copy-LinuxScript $Name 'guest-linux-provision.sh'
    foreach ($f in Get-ChildItem $stage) { Copy-ToGuest $Name $f.FullName "$drop/$($f.Name)" }
    Remove-Item $stage -Recurse -Force
    $out = (Invoke-Guest $Name "bash '$script' '$drop'" 2400) -join "`n"
    $out.Trim() -split "`n" | Where-Object { $_ -notmatch 'PROVISION-OK' } | ForEach-Object { Write-Info $_ }
    if ($out -notmatch 'PROVISION-OK') { throw "provisioning failed in $Name" }
    Write-Ok "engine $($code.engine.version), $($fm.RepoName) $($code.farm.version)"
    Write-JobResult @{ code = $code; vms = @($Name) }
}

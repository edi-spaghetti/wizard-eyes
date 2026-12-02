<#
.SYNOPSIS
    Build a bot VM (VirtualBox, Windows 11) from nothing, or finish /
    refresh one that already exists.

.DESCRIPTION
    Runs on the host. Safe to re-run: each stage checks whether it's done.

      1. Checks       VirtualBox >= 7.1 (7.0 can't boot current Windows 11
                      media under UEFI), the Windows ISO, free disk space
      2. Login        VM Windows password: random, kept in the host's
                      Credential Manager (wizard-eyes/vm-user); shared by
                      all bot VMs, never printed. The user is a human name
                      of the VM's own (lib Get-VmPerson)
      3. Create       EFI + secure boot + TPM 2.0, VBoxSVGA (no 3D), NAT, USB tablet
      4. Install      unattended Windows install with the network cable
                      unplugged, then one reboot (starts Guest Additions)
      5. Wait         until Windows has logged in (Guest Additions report it)
      6. Lockdown     guest-lockdown.ps1 copied in and run elevated (Windows
                      Update off for good, never sleep/lock, auto-logon, UAC
                      consent prompt off), then checked; the network stays
                      unplugged if anything is missing
      6b. Name        new VMs (and -Fixup): consent prompt off if it isn't
                      (one Alt+Y from the host), unique machine name (restart).
                      The Windows user is not renamed: a clone keeps its source's
      7. Network      cable plugged in, screen set to -Width x -Height
      8. Provision    the engine repo and the farm's repo (git bundles from
                      this PC: the farm's repo may be private) + read-only R2
                      config copied in, then guest-provision.ps1 run inside

    -Template, instead of 6b's name and 8:
      8T. Software    guest-template.ps1 elevated (VC++, WireGuard, quiet),
                      the Jagex Launcher installer driven by host key presses
      9T. Sysprep     guest-sysprep.ps1 elevated: generalized, shut down,
                      marked as a template (extradata wizard-eyes/template)

    -CloneFrom a template: stage 3 puts an answer-file CD in the clone
    (computer name, its own user), 5b removes the template's user and runs
    the lockdown for the new one.

    Then follow the checklist it prints (or botfarm\setup.ps1 walks you
    through it): Jagex Launcher login, RuneLite, profile.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File botfarm\vm\new-bot-vm.ps1 -Name wizard-eyes-vm3

.EXAMPLE
    # refresh repos / re-run provisioning on an existing, running VM
    powershell -ExecutionPolicy Bypass -File botfarm\vm\new-bot-vm.ps1 -Name wizard-eyes-vm1
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Name,
    # the farm whose repo goes in too (default: this machine's default farm)
    [string]$Farm,
    [string]$Iso = (Join-Path $env:USERPROFILE 'VirtualBox VMs\iso\Win11_26H2_EnglishUK_x64.iso'),
    # Windows edition index in the ISO (6 = Pro: honours the update policies)
    [int]$ImageIndex = 6,
    [int]$MemoryMB = 0,
    [int]$Cpus = 0,
    [string]$Paravirt = 'default',
    [int]$DiskGB = 0,
    [int]$Width = 0,
    [int]$Height = 0,
    [int]$InstallTimeoutMin = 120,
    # Which code goes in (a commit, tag or branch of each repo; default: farm.json "code", else HEAD)
    [string]$EngineRef,
    [string]$FarmRef,
    # Stop after the verify stage (no network, no provisioning).
    [switch]$NoProvision,
    # Make a linked clone of this VM instead of installing Windows (small
    # disk; the source must be powered off and must be kept). From a
    # template (-Template) the clone gets its own machine SID, computer name
    # and Windows user at its first start.
    [string]$CloneFrom,
    # Build a template to clone from: Windows, the lockdown, VC++, WireGuard
    # and the Jagex Launcher (no logins, no repos), then sysprep; it ends
    # powered off.
    [switch]$Template,
    # On a VM that already existed: also turn its consent prompt off and give
    # it its machine name (may restart it: not while a bot runs in it)
    [switch]$Fixup
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot '..\lib\BotFarm.psm1') -Force
$fm = Get-Farm $Farm
$Engine = $fm.Engine
# farm.json's vm_defaults unless given here
$d = $fm.Def.vm_defaults
if (-not $MemoryMB) { $MemoryMB = if ($d.memory_mb) { $d.memory_mb } else { 6144 } }
if (-not $Cpus) { $Cpus = if ($d.cpus) { $d.cpus } else { 6 } }
if (-not $DiskGB) { $DiskGB = if ($d.disk_gb) { $d.disk_gb } else { 64 } }
if (-not $Width) { $Width = if ($d.width) { $d.width } else { 1920 } }
if (-not $Height) { $Height = if ($d.height) { $d.height } else { 1200 } }

function Write-Step([string]$t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Write-Ok([string]$t) { Write-Host "   OK   $t" -ForegroundColor Green }
function Write-Info([string]$t) { Write-Host "        $t" }
function Guest([string]$Code, [int]$TimeoutSec = 600) { (Invoke-Guest $Name $Code $TimeoutSec) -join "`n" }

# ---------------------------------------------------------------------------
Write-Step '1. Checks'
if (-not (Get-VBoxManage)) { throw 'VirtualBox is not installed' }
$ver = (Invoke-VBox @('--version')).Trim()
if ([version]($ver -replace 'r\d+$', '') -lt [version]'7.1') { throw "VirtualBox $ver is too old (need 7.1+)" }
Write-Ok "VirtualBox $ver"
$vm = Get-VmInfo $Name
$exists = $vm.ContainsKey('VMState')
$built = -not $exists
$fromTemplate = $false
if (-not $exists -and -not $CloneFrom) {
    # Windows setup hangs under Hyper-V (VM1, 2026-11-23, four installs);
    # switching it off is the user's decision, never done here
    if ((Get-CimInstance Win32_ComputerSystem).HypervisorPresent) {
        throw 'The Windows hypervisor is on: installs hang. Run botfarm\vm\hypervisor.ps1 off and reboot first.'
    }
    Write-Ok 'Windows hypervisor is off'
    if (-not (Test-Path $Iso)) { throw "Windows ISO not found: $Iso" }
    $free = (Get-PSDrive C).Free / 1GB
    if ($free -lt 30) { throw ("Only {0:N0} GB free on C: (a VM needs ~25-30 GB)" -f $free) }
    Write-Ok ("ISO found, {0:N0} GB free" -f $free)
}

Write-Step '2. VM login'
if (-not (Get-VmPassword)) {
    [void](New-VmPassword)
    Write-Ok "new password stored in Credential Manager ($VmCredential)"
} else { Write-Ok "using stored password ($VmCredential)" }

Use-VmPassword {
    if (-not $exists -and $CloneFrom) {
        Write-Step "3. Linked clone of $CloneFrom"
        $fromTemplate = Test-VmTemplate $CloneFrom
        $srcState = (Get-VmInfo $CloneFrom)['VMState']
        if ($srcState -ne 'poweroff') { throw "$CloneFrom is '$srcState'; shut it down first" }
        $snap = "clone-base-$Name"
        Invoke-VBox @('snapshot', $CloneFrom, 'take', $snap) | Out-Null
        # clonevm gives the clone its own MAC address and disk ids
        Invoke-VBox @('clonevm', $CloneFrom, '--snapshot', $snap, '--options', 'link', '--name', $Name, '--register') -TimeoutSec 600 | Out-Null
        # the farm's size, not the template's (vm7, 2026-11-28, came out 4 GB / 4 CPUs from tpl1)
        Invoke-VBox @('modifyvm', $Name, '--memory', "$MemoryMB", '--cpus', "$Cpus") | Out-Null
        $vm = Get-VmInfo $Name
        $exists = $true
        if ($fromTemplate) {
            # (clonevm copies the extradata: the clone is not a template itself)
            Clear-VmTemplate $Name
            $person = Get-VmPerson $Name
            $mname = Get-MachineName $Name
            New-CloneAnswerIso $Name $mname $person | Out-Null
            # first start offline: with the network, Windows' first-run screens hung on "Just a moment"
            # (vm5, 2026-11-28: its update check can't get through the lockdown). Stage 7 plugs it in.
            Invoke-VBox @('modifyvm', $Name, '--cable-connected1', 'off') | Out-Null
            $built = $true
            Write-Ok "$Name cloned; at its first start: computer $mname, user $($person.user) ($($person.full))"
        } else {
            # (it has the source's Windows user)
            Set-VmPerson $Name ([pscustomobject]@{ user = (Get-GuestUser $CloneFrom); full = $null })
            Write-Ok "$Name cloned"
        }
    }
    if (-not $exists) {
        Write-Step '3. Create VM'
        Invoke-VBox @('createvm', '--name', $Name, '--ostype', 'Windows11_64', '--register') | Out-Null
        Invoke-VBox @('modifyvm', $Name, '--memory', "$MemoryMB", '--cpus', "$Cpus", '--paravirt-provider', $Paravirt, '--firmware', 'efi',
            '--tpm-type', '2.0', '--graphicscontroller', 'vboxsvga', '--accelerate3d', 'off', '--vram', '256',   # the Windows driver only knows vboxsvga
             '--nic1', 'nat',
            # guests reach the host's 127.0.0.1 (coordination service) at 10.0.2.2
            '--nat-localhostreachable1', 'on',
            '--cable-connected1', 'off', '--audio-enabled', 'off', '--clipboard-mode', 'bidirectional',
            '--mouse', 'usbtablet') | Out-Null
        foreach ($sub in 'inituefivarstore', 'enrollmssignatures', 'enrollorclpk') {
            Invoke-VBox @('modifynvram', $Name, $sub) | Out-Null
        }
        $vm = Get-VmInfo $Name
        $dir = Split-Path $vm['CfgFile']
        $disk = Join-Path $dir "$Name.vdi"
        Invoke-VBox @('createmedium', 'disk', '--filename', $disk, '--size', "$($DiskGB * 1024)", '--format', 'VDI') | Out-Null
        # Under Hyper-V (NEM) Windows setup reset the SATA disk 12 min in and
        # hung, twice, with and without the host cache; NVMe isn't seen by
        # setup at all (VM1, 2026-11-23)
        Invoke-VBox @('storagectl', $Name, '--name', 'SATA', '--add', 'sata', '--controller', 'IntelAhci', '--portcount', '3',
            '--hostiocache', 'on') | Out-Null
        Invoke-VBox @('storageattach', $Name, '--storagectl', 'SATA', '--port', '0', '--device', '0', '--type', 'hdd', '--medium', $disk) | Out-Null
        Write-Ok "$Name created ($MemoryMB MB, $Cpus CPUs, $DiskGB GB disk, network unplugged)"

        Write-Step '4. Unattended Windows install'
        # Additions only start after a reboot; the lockdown is copied in as a
        # plain file afterwards (stage 6: Defender blocked an encoded one).
        # The command runs elevated at the first logon (FirstLogonCommands):
        # the UAC consent prompt goes off there, so later admin steps are silent
        # (and no BitLocker device encryption: sysprep refuses an encrypted disk)
        $post = 'reg add HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System /v ConsentPromptBehaviorAdmin /t REG_DWORD /d 0 /f & ' +
            'reg add HKLM\SYSTEM\CurrentControlSet\Control\BitLocker /v PreventDeviceEncryption /t REG_DWORD /d 1 /f & shutdown /r /t 30'
        $short = ($Name -replace '[^A-Za-z0-9-]', '-'); if ($short.Length -gt 15) { $short = $short.Substring($short.Length - 15) }
        # the Windows user: a human name of its own, made with that name
        $person = Get-VmPerson $Name
        Write-Info "Windows user $($person.user) ($($person.full))"
        Invoke-VBox @('unattended', 'install', $Name, "--iso=$Iso", "--image-index=$ImageIndex",
            "--user=$($person.user)", "--user-password-file=$(Get-VmPasswordFile)", "--full-user-name=$($person.full)",
            "--hostname=$short.local", '--locale=en_GB', '--country=GB', '--time-zone=GMT Standard Time',
            '--install-additions', "--post-install-command=$post") -TimeoutSec 300 | Out-Null
        # (installs don't need the fast cores; bots do, so they start through Start-FarmVm)
        Invoke-VBox @('startvm', $Name, '--type', 'headless') -TimeoutSec 120 | Out-Null
        Write-Ok 'install started (headless)'
    } else {
        Write-Ok "$Name exists ($($vm['VMState'])); skipping create / install"
        if (-not (Test-VmRunning $Name)) {
            Start-FarmVm $Name
            Write-Ok 'started (headless, fast cores)'
        }
    }

    Write-Step '5. Wait for Windows to log in'
    $started = Get-Date
    $deadline = $started.AddMinutes($InstallTimeoutMin)
    # (a template's clone: Windows setup logs in as defaultuser0 for a while first)
    $loggedIn = if ($fromTemplate) {
        { (Test-VmLoggedIn $Name) -and ((Invoke-VBox @('guestproperty', 'get', $Name, '/VirtualBox/GuestInfo/OS/LoggedInUsersList') -AllowFail) -match "\b$($person.user)\b") }
    } else { { Test-VmLoggedIn $Name } }
    while (-not (& $loggedIn)) {
        $state = (Get-VmInfo $Name)['VMState']
        if ($state -in 'poweroff', 'aborted') {
            # (right after startvm the state can still read 'poweroff' for a moment)
            if (((Get-Date) - $started).TotalSeconds -gt 45) { throw "VM stopped ($state) before logging in" }
            Start-Sleep 5; continue
        }
        if ((Get-Date) -gt $deadline) { throw "not logged in after $InstallTimeoutMin min" }
        Write-Info ("{0:HH:mm} waiting..." -f (Get-Date))
        Start-Sleep 60
    }
    Write-Ok 'logged in'
    # install media no longer needed; the generated answer file holds the
    # password in plain text, so remove it
    foreach ($port in 1, 2) {
        Invoke-VBox @('storageattach', $Name, '--storagectl', 'SATA', '--port', "$port", '--device', '0',
            '--type', 'dvddrive', '--medium', 'emptydrive', '--forceunmount') -AllowFail | Out-Null
    }
    foreach ($f in Get-ChildItem (Split-Path (Get-VmInfo $Name)['CfgFile']) -Filter 'Unattended-*') {
        if ($f.Extension -eq '.iso') { Invoke-VBox @('closemedium', 'dvd', $f.FullName) -AllowFail | Out-Null }
        Remove-Item $f.FullName -Force
    }
    Write-Ok 'install media ejected, generated answer files deleted'

    if ($fromTemplate) {
        Write-Step "5b. First start of a clone of $CloneFrom"
        Start-Sleep 20      # (the desktop settles)
        $old = Get-GuestUser $CloneFrom
        # the template's user (and its profile) go; Windows' cached answer file too (passwords blanked, but still)
        $cleanup = "if ('$old' -ne `$env:USERNAME) { Get-CimInstance Win32_UserProfile | ? { `$_.LocalPath -like '*\$old' } | Remove-CimInstance; " +
            "Remove-LocalUser '$old' -EA 0 }; Remove-Item `"`$env:SystemRoot\Panther\unattend.xml`" -Force -EA 0; " +
            "'USERS=' + ((Get-LocalUser | ? Enabled | % Name) -join ',')"
        $r = (Invoke-GuestElevated $Name -Code $cleanup -TimeoutSec 180) -join ' '
        if ($r -match "USERS=.*\b$old\b") { throw "the template's user $old is still in $Name ($r)" }
        Write-Ok "template user $old removed ($(($r -replace '.*USERS=', 'users: ').Trim()))"
        # the lockdown again, for the new user (auto-logon for good, its own screen settings)
        Guest "New-Item -ItemType Directory -Force '$GuestDrop' | Out-Null" 60 | Out-Null
        Copy-ToGuest $Name (Join-Path $PSScriptRoot 'guest-lockdown.ps1') "$GuestDrop\guest-lockdown.ps1"
        Copy-ToGuest $Name (Get-VmPasswordFile) "$GuestDrop\pw.txt"
        Invoke-GuestElevated $Name -Script "$GuestDrop\guest-lockdown.ps1" -ArgText "-User $($person.user) -PasswordFile $GuestDrop\pw.txt" -TimeoutSec 300 | Out-Null
        Write-Ok 'lockdown run for the new user'
    }

    Write-Step '6. Verify the no-updates lockdown'
    $check = @'
$bad = @()
# services are best effort only: Windows re-enables wuauserv once online
$svc = foreach ($s in 'wuauserv','UsoSvc','WaaSMedicSvc','DoSvc') {
  if ((Get-Service $s -ErrorAction SilentlyContinue).Status -eq 'Running') { $s } }
$au = Get-ItemProperty 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU' -ErrorAction SilentlyContinue
if ($au.NoAutoUpdate -ne 1) { $bad += 'policy NoAutoUpdate' }
if ($au.UseWUServer -ne 1) { $bad += 'policy UseWUServer' }
$wu = Get-ItemProperty 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate' -ErrorAction SilentlyContinue
if ($wu.DoNotConnectToWindowsUpdateInternetLocations -ne 1) { $bad += 'policy DoNotConnect' }
if ((Get-ItemProperty 'HKLM:\SOFTWARE\Policies\Microsoft\WindowsStore' -ErrorAction SilentlyContinue).AutoDownload -ne 2) { $bad += 'store auto-download' }
if ($wu.UpdateNotificationLevel -ne 2) { $bad += 'policy update notifications' }
if ($au.NoAutoRebootWithLoggedOnUsers -ne 1) { $bad += 'policy auto reboot' }
$fw = @(Get-NetFirewallRule -Group 'WizardEyes no updates' -ErrorAction SilentlyContinue | Where-Object { $_.Enabled -eq 'True' -and $_.Action -eq 'Block' }).Count
if ($fw -lt 7) { $bad += "policy firewall rules $fw/7" }
if ($bad) { 'LOCKDOWN-MISSING: ' + ($bad -join '; ') } else { 'LOCKDOWN-OK' }
if ($svc) { 'running services: ' + ($svc -join ', ') }
'@
    $res = Guest $check 120
    if ($res -notmatch 'LOCKDOWN-OK') {
        # (only unplugged while it isn't locked down: a working VM keeps its network)
        Invoke-VBox @('controlvm', $Name, 'setlinkstate1', 'off') | Out-Null
        Write-Info 'not locked down yet; running guest-lockdown.ps1 (plain file)'
        Guest "New-Item -ItemType Directory -Force '$GuestDrop' | Out-Null" 60 | Out-Null
        Copy-ToGuest $Name (Join-Path $PSScriptRoot 'guest-lockdown.ps1') "$GuestDrop\guest-lockdown.ps1"
        Copy-ToGuest $Name (Get-VmPasswordFile) "$GuestDrop\pw.txt"
        # guestcontrol isn't elevated: RunAs from the VM's desktop, silent once
        # the consent prompt is off (else the host answers it with Alt+Y)
        Invoke-GuestElevated $Name -Script "$GuestDrop\guest-lockdown.ps1" -ArgText "-User $(Get-GuestUser $Name) -PasswordFile $GuestDrop\pw.txt" -TimeoutSec 300 | Out-Null
        $res = Guest $check 120
        if ($res -notmatch 'LOCKDOWN-OK') { throw "Update lockdown not applied, network left unplugged: $($res.Trim())" }
        # disabled services still got started until a reboot (VM1, 2026-11-23)
        Write-Info 'settings applied; rebooting'
        Guest 'shutdown /r /t 5' 60 | Out-Null
        Start-Sleep 150
        $res = Guest $check 120
    }
    if ($res -notmatch 'LOCKDOWN-OK') {
        throw "Update lockdown incomplete, network left unplugged: $($res.Trim())"
    }
    Write-Ok 'automatic updates, notifications and reboots off; network can go on'
    if ($res -match 'running services: ([^\r\n]+)') { Write-Info "note: running: $($Matches[1])" }

    if ($built -or $Fixup) {
        Write-Step '6b. Admin without a prompt + machine name'
        # (VMs built before 2026-11-27 have the prompt on: one Alt+Y from here turns it off)
        Write-Ok "consent prompt off: $(Enable-GuestSilentAdmin $Name)"
    }
    # (a template's name doesn't matter: each clone gets its own)
    if (($built -or $Fixup) -and -not $Template) {
        $mname = Get-MachineName $Name
        $r = Set-GuestMachineName $Name $mname
        if ($r -eq 'restarting') {
            # two restarts: the task renames at the first startup, the name holds after the second
            $end = (Get-Date).AddMinutes(10); $now = ''
            while ($now -ne $mname.ToUpper()) {
                if ((Get-Date) -gt $end) { throw "machine name is still '$now', not $mname, 10 min after the restart" }
                Start-Sleep 20
                if (-not (Test-VmLoggedIn $Name)) { continue }
                $now = try { ((Invoke-Guest $Name '$env:COMPUTERNAME' 60 -AllowFail) -join '').Trim() } catch { '' }
            }
            Start-Sleep 20      # (the desktop settles)
        }
        Write-Ok "machine name $mname ($r)"
    }
    if ($NoProvision) { Write-Info 'stopping here (-NoProvision)'; return }

    Write-Step '7. Network + screen'
    Invoke-VBox @('controlvm', $Name, 'setlinkstate1', 'on') | Out-Null
    # (kept as the VM's own size: Show-VmWindow puts the guest back to it before anything is done by hand there)
    Set-VmScreenSize $Name $Width $Height
    Invoke-VBox @('controlvm', $Name, 'setvideomodehint', "$Width", "$Height", '32') -AllowFail | Out-Null
    Write-Ok "network on, screen ${Width}x$Height"

    if ($Template) {
        # (marked again only once sysprep has worked)
        Clear-VmTemplate $Name
        Write-Step '8T. Machine-wide software (quiet)'
        Guest "New-Item -ItemType Directory -Force '$GuestDrop' | Out-Null" 60 | Out-Null
        Copy-ToGuest $Name (Join-Path $PSScriptRoot 'guest-template.ps1') "$GuestDrop\guest-template.ps1"
        $out = @(Invoke-GuestElevated $Name -Script "$GuestDrop\guest-template.ps1" -ArgText "-Drop $GuestDrop" -TimeoutSec 900)
        $out | Where-Object { $_ -match '^(OK|FAIL) ' } | ForEach-Object { Write-Info $_ }
        if ($out -match '^FAIL ') { throw "machine-wide software not installed: $(($out -match '^FAIL ') -join '; ')" }
        Write-Ok 'VC++ runtime, WireGuard (no tunnel)'
        Write-Ok "Jagex Launcher: $(Install-GuestJagexLauncher $Name)"

        Write-Step '9T. Sysprep (generalize) and shut down'
        Copy-ToGuest $Name (Join-Path $PSScriptRoot 'guest-sysprep.ps1') "$GuestDrop\guest-sysprep.ps1"
        # (up to ~40 min more when BitLocker has to decrypt the disk first)
        # The script turns BitLocker off and starts sysprep with its own /shutdown (it returns at once).
        # Success = the VM powers off. A generalize takes the Guest Additions' link down
        # (VERR_IO_NOT_READY): the VM can't be asked anything once it has started.
        $out = @(try { Invoke-GuestElevated $Name -Script "$GuestDrop\guest-sysprep.ps1" -TimeoutSec 3600 } catch { "(no answer from the VM: $(($_.Exception.Message -split "`n")[0]))" })
        $out | Where-Object { "$_".Trim() } | ForEach-Object { Write-Info $_ }
        if ($out -match 'SYSPREP-FAILED') { throw "sysprep was not started in $Name (see above)" }
        Write-Info 'waiting for sysprep to shut the VM down (up to 30 min)'
        $end = (Get-Date).AddMinutes(30)
        while ((Get-VmInfo $Name)['VMState'] -ne 'poweroff') {
            if ((Get-Date) -gt $end) {
                # still answering = sysprep refused (nothing generalized): say why. Not answering = it
                # generalized and hangs: off by hand is then safe, as long as it isn't started again
                Copy-ToGuest $Name (Join-Path $PSScriptRoot 'guest-sysprep-report.ps1') "$GuestDrop\guest-sysprep-report.ps1" 2>$null
                $why = try { (Invoke-GuestElevated $Name -Script "$GuestDrop\guest-sysprep-report.ps1" -TimeoutSec 180) -join "`n" } catch { $null }
                if ($why) { throw "sysprep refused in $Name; its log:`n$why`n(guest-sysprep-report.ps1 -Fix removes such apps; run -Template again)" }
                throw "$Name did not power off within 30 min and no longer answers: it has generalized and hangs. Power it off (VBoxManage controlvm $Name poweroff), never start it, then: Set-VmTemplate $Name (lib)"
            }
            Start-Sleep 10
        }
        Set-VmTemplate $Name
        Write-Ok "$Name is a template: keep it powered off; clone with -CloneFrom $Name"
        return
    }

    Write-Step '8. Provision'
    $stage = Join-Path $env:TEMP "botfarm-vm-$PID"
    New-Item -ItemType Directory -Force $stage | Out-Null
    $remotes = [ordered]@{}
    $code = Get-FarmCode $fm $EngineRef $FarmRef
    # -q and no 2>&1: PS 5.1 turns redirected native stderr into a terminating error
    foreach ($r in @(@{ Dir = $Engine; Code = $code.engine }, @{ Dir = $fm.Repo; Code = $code.farm })) {
        $leaf = Split-Path $r.Dir -Leaf
        # a branch at the chosen commit (a bundle carries refs, not bare commits), HEAD (so the clone in the
        # VM has a HEAD), and main when this clone has it (older VMs' remotes.json follow main; a fresh
        # single-branch clone, e.g. the cold start's on command-center, has no local main)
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
    Write-Utf8 (Join-Path $stage 'remotes.json') ($remotes | ConvertTo-Json)
    # read-only R2 access only; never the publish keys
    $cfg = Get-Content (Join-Path $Engine 'config\assets.local.json') -Raw | ConvertFrom-Json
    $ro = [ordered]@{ backend = $cfg.backend; local_dir = ''; r2 = $cfg.r2 }
    Write-Utf8 (Join-Path $stage 'assets.local.json') ($ro | ConvertTo-Json -Depth 5)
    Copy-Item (Join-Path $PSScriptRoot 'guest-provision.ps1') $stage
    Guest "New-Item -ItemType Directory -Force '$GuestDrop' | Out-Null" 60 | Out-Null
    foreach ($f in Get-ChildItem $stage) { Copy-ToGuest $Name $f.FullName "$GuestDrop\$($f.Name)" }
    Remove-Item $stage -Recurse -Force
    Write-Ok "repos (engine $($code.engine.version), $($fm.RepoName) $($code.farm.version)) + R2 read config copied to $GuestDrop"
    $out = Guest "& '$GuestDrop\guest-provision.ps1' -Drop '$GuestDrop'" 3600
    $out.Trim() -split "`r?`n" | ForEach-Object { Write-Info $_ }
    Write-JobResult @{ code = $code; vms = @($Name) }
}

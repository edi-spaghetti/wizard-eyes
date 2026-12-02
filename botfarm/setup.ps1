<#
.SYNOPSIS
    Set a PC up to run a bot farm, from a bare Windows PC (after bootstrap.ps1
    has cloned the repos) to the bots working. Safe to re-run at any time.

.DESCRIPTION
    Every step checks first and only acts when it isn't done. It stops at the
    first step that is still not done after its turn (the later steps build on
    it): fix what it says and run it again. Steps that need a reboot register
    this script to run again after it (RunOnce) and offer to reboot.

      tools         git, VirtualBox (7.1+), Tailscale (only if the farm has a phone page)
      engine        the engine's own setup.ps1 (Python, venv, packages, R2 asset config)
      accounts      farm.local.json: the game account of each role (git-ignored)
      secrets       what the farm needs in Credential Manager (secrets.ps1); says how
                    to store what's missing
      template      farm.json "template" only: the template VM built, sysprep'd and
                    off (vm\new-bot-vm.ps1 -Template, ~60 min, once per PC)
      vm:NAME       each role's VM: a clone of the template (~9 min) or, without one
                    (or with -Fresh), built from the Windows ISO (~60 min; the ISO and
                    the hypervisor off, reboot)
      vpn:ROLE      roles with "vpn": the Proton WireGuard tunnel + firewall lock up
      checklist:ROLE  what only a person can do in the VM (Jagex login, RuneLite
                    profile, bank layouts, ...), from farm.json; ticked off here,
                    or done when the role's bot is working
      hypervisor    Windows hypervisor / Memory Integrity back on once the VMs are built
      services      install.ps1: default farm, service tasks, desktop icon
      alerts        Telegram (farm.json "alerts"): token, pairing with the phone, test
      phone         Tailscale (farm.json "phone"): logged in, page host + key, serve
      start         start-farm.ps1: services up, bots started

    Ticked checklists: %LOCALAPPDATA%\wizard-eyes\botfarm-setup.json
    -Yes: no one at it (answers the build / hypervisor / reboot questions, never
    ticks the checklist: stops there). Full guide: docs\botfarm (Sphinx).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File botfarm\setup.ps1 -Farm ..\wizard-eyes-experiments\botfarm\herbitrage

.EXAMPLE
    # only say what's done and what isn't; change nothing
    powershell -ExecutionPolicy Bypass -File botfarm\setup.ps1 -Look
#>
[CmdletBinding()]
param(
    # the farm's folder (default: $env:WIZARD_EYES_FARM, then this PC's default farm)
    [string]$Farm,
    # only check and report
    [switch]$Look,
    # step names (or patterns, e.g. 'vm:*') to leave out this time
    [string[]]$Skip = @(),
    # where a new VM's Windows ISO is (as new-bot-vm.ps1)
    [string]$Iso = (Join-Path $env:USERPROFILE 'VirtualBox VMs\iso\Win11_26H2_EnglishUK_x64.iso'),
    # answer "yes" to the questions that only ask leave (build a VM now? switch the hypervisor off?
    # reboot?), for a run with no one at it. Steps that need a person still stop the run.
    [switch]$Yes,
    # build every VM from the ISO, not as a clone of the farm's template
    [switch]$Fresh,
    # only these roles of the farm (e.g. -Roles check: one test role)
    [string[]]$Roles = @(),
    # only these steps (names or patterns, e.g. 'vm:*'); the rest are not looked at
    [string[]]$Only = @(),
    # with -Look: one line of JSON per step ("STEP {name,title,ok,detail}"), for the planner's setup page
    [switch]$Json,
    # tick a checklist item ("ROLE:INDEX") as done, then exit (the planner setup page's tick box)
    [string]$Tick,
    # progress lines for the planner's setup page (see Write-Mark)
    [switch]$Markers
)

$ErrorActionPreference = 'Stop'
# (powershell -File passes 'a','b' as the one string "a,b")
$Skip = @($Skip | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$Only = @($Only | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$Here = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
Import-Module (Join-Path $Here 'lib\BotFarm.psm1') -Force
$fm = Select-FarmRoles (Get-Farm $Farm) $Roles
$StateFile = Join-Path $env:LOCALAPPDATA 'wizard-eyes\botfarm-setup.json'
$HypervisorState = Join-Path $env:LOCALAPPDATA 'wizard-eyes\hypervisor-state.json'
$RunOnceKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce'
$RunOnceName = 'WizardEyesBotfarmSetup'
$Tailscale = Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe'
$WindowsIsoPage = 'https://www.microsoft.com/software-download/windows11'
$Working = 480   # seconds since a bot's last log line: working (as start-farm.ps1)

function Write-Step([string]$t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Write-Ok([string]$t) { Write-Host "   OK   $t" -ForegroundColor Green }
function Write-Todo([string]$t) { Write-Host "   TODO $t" -ForegroundColor Yellow }
function Write-Info([string]$t) { Write-Host "        $t" }
function Write-Action([string]$t) { Write-Host "   >>   $t" -ForegroundColor Yellow }

function Confirm-Yes([string]$Question) {
    if ($Yes) { Write-Info "$Question yes (-Yes)"; return $true }
    (Read-Host "   $Question [y/N]") -match '^(y|yes)$'
}
function Wait-Enter([string]$What) { [void](Read-Host "   $What, then press Enter") }

function Done([string]$Detail = '') { [pscustomobject]@{ Ok = $true; Detail = $Detail } }
function NotDone([string]$Detail) { [pscustomobject]@{ Ok = $false; Detail = $Detail } }
# from a step's Do: it needs the person (e.g. a sign-up by hand); the run stops there (exit 2), not failed
function Waiting([string]$What) { [pscustomobject]@{ Waiting = $What } }

# --- state (ticked checklists) ----------------------------------------------
function Get-SetupState {
    $all = if (Test-Path $StateFile) { Get-Content $StateFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
    $mine = $all.PSObject.Properties[$fm.Dir]
    if ($mine) { $mine.Value } else { [pscustomobject]@{ ticked = [pscustomobject]@{} } }
}
function Set-Ticked([string]$Key) {
    $all = if (Test-Path $StateFile) { Get-Content $StateFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
    if (-not $all.PSObject.Properties[$fm.Dir]) {
        $all | Add-Member -NotePropertyName $fm.Dir -NotePropertyValue ([pscustomobject]@{ ticked = [pscustomobject]@{} })
    }
    $all.($fm.Dir).ticked | Add-Member -NotePropertyName $Key -NotePropertyValue (Get-Date -Format s) -Force
    New-Item -ItemType Directory -Force (Split-Path $StateFile) | Out-Null
    Write-Utf8 $StateFile ($all | ConvertTo-Json -Depth 5)
}

# --- helpers -----------------------------------------------------------------
function Request-Reboot([string]$Why) {
    $cmd = "powershell.exe -NoExit -ExecutionPolicy Bypass -File `"$PSCommandPath`" -Farm `"$($fm.Dir)`""
    New-Item -Path $RunOnceKey -Force | Out-Null
    Set-ItemProperty -Path $RunOnceKey -Name $RunOnceName -Value $cmd
    Write-Action "$Why needs a reboot. This setup carries on by itself after it (when you log in)."
    if (Confirm-Yes 'Reboot now?') { Restart-Computer -Force }
    else { Write-Info 'Reboot when you are ready.' }
    exit 0
}

function Install-Winget([string]$Id, [string]$What) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "winget is missing (App Installer from the Microsoft Store); install $What by hand"
    }
    Write-Info "installing $What (winget $Id; accept the admin prompt)"
    winget install -e --id $Id --accept-source-agreements --accept-package-agreements --silent
    if ($LASTEXITCODE -ne 0) { Write-Info "winget exit code $LASTEXITCODE" }
}

# python -m MODULE ARGS with the engine + the farm's repo importable; output lines
function Invoke-FarmModule([string]$Module, [string[]]$ModuleArgs, [switch]$Live) {
    if (-not (Test-Path $fm.Python)) { return 'no engine venv yet (step "engine")' }
    $env:PYTHONPATH = "$($fm.Engine)\python;$($fm.Repo)"
    $env:WIZARD_EYES_FARM = $fm.Dir
    Push-Location $fm.Repo
    try {
        if ($Live) { & $fm.Python -m $Module @ModuleArgs; return }
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $out = & cmd /c "`"$($fm.Python)`" -m $Module $($ModuleArgs -join ' ') 2>&1"
        $ErrorActionPreference = $old
        $out
    } finally { Pop-Location }
}

function Get-BotStatus([string]$Role) {
    try {
        $j = & (Join-Path $Here 'bot-control.ps1') -Role $Role -Action status -Farm $fm.Dir | Out-String
        $j | ConvertFrom-Json
    } catch { $null }
}
function Test-BotWorking([string]$Role) {
    # (no bot runs on a Linux VM yet: bot-control can't ask one)
    if ($fm.Roles[$Role] -and $fm.Roles[$Role].VmType -eq 'linux') { return $false }
    $s = Get-BotStatus $Role
    $s -and $s.running -and $s.log_age -ne $null -and $s.log_age -lt $Working
}

function Get-TailscaleStatus {
    if (-not (Test-Path $Tailscale)) { return $null }
    try { & $Tailscale status --json | Out-String | ConvertFrom-Json } catch { $null }
}

# --- steps -------------------------------------------------------------------
$Steps = New-Object System.Collections.Generic.List[object]
# Check / Do get the step's -Arg as their first argument
function Add-Step([string]$Name, [string]$Title, [scriptblock]$Check, [scriptblock]$Do, $Arg = $null) {
    $Steps.Add([pscustomobject]@{ Name = $Name; Title = $Title; Check = $Check; Do = $Do; Arg = $Arg })
}

Add-Step 'tools' 'Tools: git, VirtualBox, Tailscale' {
    $miss = @()
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { $miss += 'git' }
    $vbox = Get-VBoxManage
    if (-not $vbox) { $miss += 'VirtualBox' }
    else {
        $ver = (Invoke-VBox @('--version')).Trim()
        if ([version]($ver -replace 'r\d+$', '') -lt [version]'7.1') { $miss += "VirtualBox 7.1+ (have $ver)" }
    }
    if ($fm.Def.phone -and -not (Test-Path $Tailscale)) { $miss += 'Tailscale' }
    if ($miss) { NotDone "missing: $($miss -join ', ')" } else { Done "git, VirtualBox $ver$(if ($fm.Def.phone) { ', Tailscale' })" }
} {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Install-Winget 'Git.Git' 'git' }
    if (-not (Get-VBoxManage)) { Install-Winget 'Oracle.VirtualBox' 'VirtualBox' }
    if ($fm.Def.phone -and -not (Test-Path $Tailscale)) { Install-Winget 'Tailscale.Tailscale' 'Tailscale' }
    # winget's installs change PATH / VBOX_MSI_INSTALL_PATH for new shells only
    $env:VBOX_MSI_INSTALL_PATH = [Environment]::GetEnvironmentVariable('VBOX_MSI_INSTALL_PATH', 'Machine')
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}

Add-Step 'engine' 'Engine: Python, venv, packages, R2 asset config' {
    if (-not (Test-Path $fm.Python)) { return NotDone 'no venv' }
    if (-not (Test-Path (Join-Path $fm.Engine 'config\assets.local.json'))) { return NotDone 'no R2 asset config' }
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $out = & cmd /c "`"$($fm.Python)`" -c `"import wizard_eyes, cv2, numpy`" 2>&1"
    $code = $LASTEXITCODE; $ErrorActionPreference = $old
    if ($code -ne 0) { NotDone "venv can't import the engine: $out" } else { Done $fm.Python }
} {
    $engineArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $fm.Engine 'setup.ps1'))
    if ($Yes) { $engineArgs += '-NonInteractive' }
    # R2 read access stored by the planner's setup page: the engine setup writes config\assets.local.json from it
    $r2 = Get-R2Credential
    if ($r2) {
        $env:WIZARD_ASSETS_R2_ACCOUNT_ID = $r2.account_id; $env:WIZARD_ASSETS_R2_BUCKET = $r2.bucket
        $env:WIZARD_ASSETS_R2_ACCESS_KEY_ID = $r2.access_key_id; $env:WIZARD_ASSETS_R2_SECRET_ACCESS_KEY = $r2.secret_access_key
    }
    try { & powershell.exe @engineArgs }
    finally {
        Remove-Item Env:WIZARD_ASSETS_R2_ACCOUNT_ID, Env:WIZARD_ASSETS_R2_BUCKET, Env:WIZARD_ASSETS_R2_ACCESS_KEY_ID, Env:WIZARD_ASSETS_R2_SECRET_ACCESS_KEY -ErrorAction SilentlyContinue
        $r2 = $null
    }
}

Add-Step 'accounts' "Accounts ($(Split-Path $fm.LocalPath -Leaf), not in git)" {
    $playing = @($fm.Roles.Values | Where-Object NeedsAccount | ForEach-Object Name)
    if (-not $playing) { return Done 'no role plays a game account' }
    git -C $fm.Repo check-ignore -q $fm.LocalPath
    if ($LASTEXITCODE -ne 0) { return NotDone "$($fm.LocalPath) is NOT git-ignored: add *.local.json to the repo's .gitignore" }
    # (the accounts themselves are made during the setup, at each role's launcher step)
    $miss = @($playing | Where-Object { -not (Get-Account $fm $_ -Quiet) })
    Done "$($playing.Count) roles, git-ignored$(if ($miss) { "; made at the launcher step: $($miss -join ', ')" })"
} {
    if ($Yes) { Write-Action "Game account names go in $($fm.LocalPath) (the planner's setup page asks for them)"; return }
    $local = $fm.Local
    if (-not $local.accounts) { $local | Add-Member -NotePropertyName accounts -NotePropertyValue ([pscustomobject]@{}) -Force }
    foreach ($r in @($fm.Roles.Values | Where-Object NeedsAccount | ForEach-Object Name)) {
        if (Get-Account $fm $r -Quiet) { continue }
        $name = (Read-Host "   Game account (display name) for the $r").Trim()
        if ($name) { $local.accounts | Add-Member -NotePropertyName $r -NotePropertyValue $name -Force }
    }
    Write-Utf8 $fm.LocalPath ($local | ConvertTo-Json -Depth 5)
    $script:fm = Select-FarmRoles (Get-Farm $fm.Dir) $Roles
}

Add-Step 'secrets' 'Secrets in Credential Manager (secrets.ps1)' {
    # (not the ones asked for at a later step: a role's new mailbox, its account)
    $todo = @(Get-FarmSecrets $fm | Where-Object { $_.state -in 'missing', 'bad' -and $_.target -ne $VmCredential -and -not $_.stage })
    if ($todo) { return NotDone (($todo | ForEach-Object { "$($_.for) ($($_.state))" }) -join '; ') }
    Done 'all needed secrets stored (optional ones: secrets.ps1)'
} {
    # (typed by the user, in this terminal: nothing shows, nothing is printed back)
    foreach ($s in @(Get-FarmSecrets $fm | Where-Object { $_.state -in 'missing', 'bad' -and $_.target -ne $VmCredential -and -not $_.stage })) {
        Write-Action "$($s.for): $($s.target) $(if ($s.note) { "($($s.note))" })"
        Write-Info "how: $($s.howto)"
    }
    if (-not $Yes) { Wait-Enter 'Store them (in this or another terminal of yours)' }
}

# the template the VMs are cloned from (farm.json "template": a VM name), unless -Fresh
$TemplateVm = if (-not $Fresh -and $fm.Def.template -and @($fm.Roles.Values | Where-Object VmType -ne 'linux')) { [string]$fm.Def.template } else { $null }
if ($TemplateVm) {
    Add-Step 'template' "Template $TemplateVm (clone source: Windows, lockdown, VC++, WireGuard, Jagex Launcher; sysprep'd)" {
        $info = Get-VmInfo $TemplateVm
        if (-not $info.ContainsKey('VMState')) { return NotDone 'not built yet' }
        if (-not (Test-VmTemplate $TemplateVm)) { return NotDone 'exists but is not a finished template (sysprep not done)' }
        if ($info['VMState'] -ne 'poweroff') { return NotDone "is $($info['VMState']): a template must stay powered off" }
        Done 'built, generalized, powered off'
    } {
        if ((Test-VmTemplate $TemplateVm) -or (Get-VmInfo $TemplateVm)['VMState'] -notin @($null, 'poweroff')) {
            Write-Info "$TemplateVm is running: never restart a generalized template (it would run Windows setup). Shut it down by hand once it is done."
            return
        }
        while (-not (Test-Path $Iso)) {
            Write-Action "Windows 11 ISO needed at $Iso"
            New-Item -ItemType Directory -Force (Split-Path $Iso) | Out-Null
            Start-Process $WindowsIsoPage
            Wait-Enter "Save it as $Iso"
        }
        if ((Get-CimInstance Win32_ComputerSystem).HypervisorPresent) {
            if (-not (Test-Path $HypervisorState)) {
                Write-Action 'The Windows hypervisor must be off while a VM installs (Windows setup hangs under it).'
                if (-not (Confirm-Yes 'Turn it off now (admin prompt)?')) { return }
                & (Join-Path $Here 'vm\hypervisor.ps1') off
            }
            Request-Reboot 'Switching the hypervisor off'
        }
        if (-not (Confirm-Yes "Build the template $TemplateVm now (unattended, about 45 min)?")) { return }
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here 'vm\new-bot-vm.ps1') -Name $TemplateVm -Template -Farm $fm.Dir -Iso $Iso
    }
}

# the Linux template (only when a bot here is to have a Linux VM): Debian + Xfce + Bolt, generalized, off
$LinuxTemplateVm = if (-not $Fresh -and @($fm.Roles.Values | Where-Object VmType -eq 'linux')) { Get-LinuxTemplateName $fm } else { $null }
if ($LinuxTemplateVm) {
    Add-Step 'template:linux' "Linux template $LinuxTemplateVm (clone source: Debian, Xfce, Bolt, WireGuard; generalized)" {
        $info = Get-VmInfo $LinuxTemplateVm
        if (-not $info.ContainsKey('VMState')) { return NotDone 'not built yet' }
        if (-not (Test-LinuxTemplate $LinuxTemplateVm)) { return NotDone "exists but is not a finished template$(if ($info['VMState'] -ne 'poweroff') { " (it is $($info['VMState']): being built?)" })" }
        if ($info['VMState'] -ne 'poweroff') { return NotDone "is $($info['VMState']): a template must stay powered off" }
        Done 'built, generalized, powered off'
    } {
        if (Test-LinuxTemplate $LinuxTemplateVm) { Write-Info "$LinuxTemplateVm is a template but running: power it off by hand (never use it)"; return }
        if (-not (Confirm-Yes "Build the Linux template $LinuxTemplateVm now (unattended Debian install, about 30 min)?")) { return }
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here 'vm\new-linux-vm.ps1') -Name $LinuxTemplateVm -Template -Farm $fm.Dir | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "the Linux template was not built (new-linux-vm.ps1 exit $LASTEXITCODE)" }
    }
}

# one build step per VM (roles may share one)
foreach ($vmName in @($fm.Roles.Values | ForEach-Object Vm | Select-Object -Unique)) {
    $roles = @($fm.Roles.Values | Where-Object Vm -eq $vmName | ForEach-Object Name)
    $vmType = @($fm.Roles.Values | Where-Object Vm -eq $vmName)[0].VmType
    Add-Step "vm:$vmName" "VM $vmName ($($roles -join ', '))$(if ($vmType -eq 'linux') { ', Linux' })" {
        param($vmName)
        $info = Get-VmInfo $vmName
        if (-not $info.ContainsKey('VMState')) { return NotDone 'not built yet' }
        if (-not (Test-VmRunning $vmName)) { return Done "exists ($($info['VMState'])); provisioning checked when it runs" }
        if (-not (Get-VmPassword)) { return NotDone "no VM password in Credential Manager ($VmCredential)" }
        $gr = Get-GuestRoot $vmName
        if (Test-LinuxVm $vmName) {
            # (no engine venv on Linux yet: the repos are what provisioning puts there)
            $r = (Use-VmPassword { Invoke-Guest $vmName "test -d '$gr/wizard-eyes/.git' && test -d '$gr/$($fm.RepoName)/.git' && echo REPOS=yes" 60 -AllowFail }) -join ' '
            if ($r -match 'REPOS=yes') { return Done 'running (Linux), repos provisioned; hand play in Bolt (the engine is not on Linux yet)' }
            return NotDone 'running (Linux), not provisioned (no repos)'
        }
        $r = Use-VmPassword { Invoke-Guest $vmName "Test-Path '$gr\wizard-eyes\venv\Scripts\python.exe'; Test-Path '$gr\$($fm.RepoName)\.git'" 60 -AllowFail }
        $r = @($r | Where-Object { $_ -match 'True|False' })
        if ($r.Count -ge 2 -and $r[0] -eq 'True' -and $r[1] -eq 'True') { Done 'running, engine + farm repo provisioned' }
        else { NotDone 'running, not provisioned (no engine venv or farm repo)' }
    } {
        param($vmName)
        # the bot's VM type and host (the planner's page): Windows and Linux VMs, on this PC only so far
        $vr = @($fm.Roles.Values | Where-Object Vm -eq $vmName)[0]
        if ($vr.VmType -and $vr.VmType -notin 'windows', 'linux') { throw "$vmName is to be a $($vr.VmType) VM: only Windows and Linux VMs are built" }
        if ($vr.BotHost -and $vr.BotHost -ne $env:COMPUTERNAME.ToLower()) { throw "$vmName is for host $($vr.BotHost): VMs on other machines can't be built yet" }
        $info = Get-VmInfo $vmName
        if ($vr.VmType -eq 'linux') {
            $linuxArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $Here 'vm\new-linux-vm.ps1'), '-Name', $vmName, '-Farm', $fm.Dir)
            if (-not $info.ContainsKey('VMState')) {
                if ($LinuxTemplateVm -and (Test-LinuxTemplate $LinuxTemplateVm)) {
                    if (-not (Confirm-Yes "Make $vmName now (a clone of the Linux template $LinuxTemplateVm + provisioning, about 5 min)?")) { return }
                    $linuxArgs += @('-CloneFrom', $LinuxTemplateVm)
                } elseif (-not (Confirm-Yes "Build $vmName now (Debian install + setup + provisioning, about 30 min)?")) { return }
            } elseif (-not (Test-LinuxVm $vmName)) {
                throw "$vmName exists but is a Windows VM, and its bot is to have a Linux one: a VM's type can't change"
            }
            # (| Out-Host: the build's progress on screen / the setup page, not in the step's result)
            & powershell.exe @linuxArgs | Out-Host
            if ($LASTEXITCODE -ne 0) { throw "$vmName was not built (new-linux-vm.ps1 exit $LASTEXITCODE)" }
            return
        }
        $info = Get-VmInfo $vmName
        if (-not $info.ContainsKey('VMState') -and $TemplateVm -and (Test-VmTemplate $TemplateVm)) {
            # a linked clone of the template: its own name + user at its first start, then provisioned
            if (-not (Confirm-Yes "Make $vmName now (a clone of $TemplateVm + provisioning, about 20 min)?")) { return }
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here 'vm\new-bot-vm.ps1') -Name $vmName -CloneFrom $TemplateVm -Farm $fm.Dir
            return
        }
        if (-not $info.ContainsKey('VMState')) {
            # a new Windows install: the ISO, then the hypervisor off (installs hang under it)
            while (-not (Test-Path $Iso)) {
                Write-Action "Windows 11 ISO needed at $Iso"
                Write-Info "Download page opened: $WindowsIsoPage (Windows 11 Disk Image (ISO) for x64, English)."
                New-Item -ItemType Directory -Force (Split-Path $Iso) | Out-Null
                Start-Process $WindowsIsoPage
                Wait-Enter "Save it as $Iso"
            }
            if ((Get-CimInstance Win32_ComputerSystem).HypervisorPresent) {
                if (-not (Test-Path $HypervisorState)) {
                    Write-Action 'The Windows hypervisor must be off while VMs install (Windows setup hangs under it).'
                    Write-Info 'This turns Memory Integrity and the hypervisor off (admin prompt); a later step turns them back on.'
                    if (-not (Confirm-Yes 'Turn them off now?')) { return }
                    & (Join-Path $Here 'vm\hypervisor.ps1') off
                }
                Request-Reboot 'Switching the hypervisor off'
            }
        }
        if (-not $info.ContainsKey('VMState') -and -not (Confirm-Yes "Build $vmName now (Windows install + provisioning, about an hour)?")) { return }
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here 'vm\new-bot-vm.ps1') -Name $vmName -Farm $fm.Dir -Iso $Iso
    } $vmName
}

# each role's VPN up (farm.json "vpn"): the tunnel + lock in its VM, exit address not this PC's
foreach ($role in @($fm.Roles.Values | Where-Object { $_.Vpn })) {
    Add-Step "vpn:$($role.Name)" "VPN in $($role.Vm) for the $($role.Name) ($($role.Vpn.provider))" {
        param($role)
        if (-not (Test-VmRunning $role.Vm)) { return NotDone "$($role.Vm) is not running" }
        $s = Use-VmPassword { Get-GuestVpnStatus $role.Vm }
        if (-not $s -or $s.state -ne 'Connected') { return NotDone "not connected ($(if ($s) { $s.state } else { 'not set up' }))" }
        if ($s.PSObject.Properties['lock'] -and -not $s.lock) { return NotDone 'connected, but the firewall lock is off' }
        Done "connected, exit address $($s.exit_ip)"
    } {
        param($role)
        if (-not (Test-VmRunning $role.Vm)) { Start-FarmVm $role.Vm; Wait-VmLoggedIn $role.Vm }
        Use-VmPassword { Start-GuestVpn $fm $role { param($t) Write-Info $t } } | Out-Null
    } $role
}

# each account role's email account, set up BY HAND (user, 2026-12-02: a new Gmail wanted phone checks, so no
# automation here): only its address is needed (the Jagex account is made with it); its app password is optional
foreach ($role in @($fm.Roles.Values | Where-Object NeedsAccount)) {
    Add-Step "mailbox:$($role.Name)" "Email account for the $($role.Name)'s new Jagex account (set up by you)" {
        param($role)
        $addr = Get-RoleEmail $fm $role.Name
        if ($addr) { return Done $addr }
        NotDone 'no email address yet'
    } {
        param($role)
        Waiting ("Set up an email account for the $($role.Name)'s new Jagex account (any provider, e.g. a new Gmail) and " +
            "enter its address on the setup page (`"email account for the $($role.Name)'s Jagex account`"), then Run again. " +
            "Its app password is optional (it only lets the farm read Jagex's codes by itself).")
    } $role
}

# each account role's Jagex Launcher signed in, behind the VM's VPN. With no stored Jagex login the account is made BY
# HAND in the VM's launcher (user, 2026-12-02) and this step then only sees that it's signed in (and reads the
# account's display name off the launcher); with a stored login it is signed in from this PC (M4: launcher_signin.py,
# screenshots + OCR, VirtualBox mouse / keyboard). The engine's own login then picks RuneLite, accepts the game terms
# and sets layout / zoom / brightness at the bot's first start.
function Invoke-LauncherSignin([string]$Vm, [string[]]$More) {
    $out = Invoke-FarmModule 'wizard_eyes.botfarm.launcher_signin' (@('--vm', $Vm) + $More)
    $out | Where-Object { $_ -notmatch '^RESULT ' } | ForEach-Object { Write-Info "  $_" }
    $line = @($out | Where-Object { $_ -match '^RESULT ' }) | Select-Object -Last 1
    if ($line) { $line.Substring(7) | ConvertFrom-Json } else { [pscustomobject]@{ ok = $false; state = 'none'; reason = "no result: $($out -join ' ')" } }
}
function Set-RoleAccount([string]$Role, [string]$Name) {
    $local = $fm.Local
    if (-not $local.accounts) { $local | Add-Member -NotePropertyName accounts -NotePropertyValue ([pscustomobject]@{}) -Force }
    $local.accounts | Add-Member -NotePropertyName $Role -NotePropertyValue $Name -Force
    Write-Utf8 $fm.LocalPath ($local | ConvertTo-Json -Depth 5)
    $script:fm = Select-FarmRoles (Get-Farm $fm.Dir) $Roles
}
foreach ($role in @($fm.Roles.Values | Where-Object NeedsAccount)) {
    Add-Step "launcher:$($role.Name)" "$(if ($role.VmType -eq 'linux') { 'Bolt launcher' } else { 'Jagex Launcher' }) in $($role.Vm) signed in with the $($role.Name)'s account" {
        param($role)
        $t = (Get-SetupState).ticked
        if ($t.PSObject.Properties["signedin:$($role.Vm):$($role.Name)"]) { return Done "signed in ($($t."signedin:$($role.Vm):$($role.Name)"))" }
        if ((Test-VmRunning $role.Vm) -and (Test-BotWorking $role.Name)) { return Done 'the bot is working' }
        NotDone 'not signed in yet'
    } {
        param($role)
        if (-not (Test-VmRunning $role.Vm)) { throw "$($role.Vm) is not running" }
        if ($role.Vpn) {
            $s = Use-VmPassword { Get-GuestVpnStatus $role.Vm }
            if (-not $s -or $s.state -ne 'Connected') { throw "not without the VPN: $($role.Vm)'s VPN is not connected (step vpn:$($role.Name))" }
        }
        $done = {
            param($r)
            if ($r.character -and -not (Get-Account $fm $role.Name -Quiet)) {
                Set-RoleAccount $role.Name $r.character; Write-Ok "account display name read from the launcher: $($r.character)"
            }
            Set-Ticked "signedin:$($role.Vm):$($role.Name)"
            Write-Ok 'the launcher is signed in'
        }
        # a RuneLite started from the launcher (e.g. the character already made by hand) = signed in; its window
        # title has the character's name
        $rl = Use-VmPassword { Get-GuestRuneLiteCharacter $role.Vm }
        if ($null -ne $rl) { & $done ([pscustomobject]@{ ok = $true; character = $rl }); return }
        if (Test-LinuxVm $role.Vm) {
            # Linux: the Bolt launcher, signed in BY HAND (the scripted sign-in reads the Jagex Launcher's own
            # screens: Windows only). Signed in = RuneLite started from Bolt (seen above)
            # (the window and the guest's screen at its own size first: Bolt then opens on the real desktop)
            Show-VmWindow $role.Vm
            $boltUp = Use-VmPassword { ((Invoke-Guest $role.Vm "pgrep -f com.adamcake.Bolt >/dev/null && echo UP=True" 60 -AllowFail) -join ' ') -match 'UP=True' }
            if (-not $boltUp) { Use-VmPassword { Restart-GuestLauncher $role.Vm } }
            $addr = Get-RoleEmail $fm $role.Name
            return Waiting ("In the $($role.Vm) window the Bolt launcher is open (Linux; behind the VM's VPN): log in with the " +
                "$($role.Name)'s Jagex account, or make it from there (Create account, with $addr; Jagex emails a code). Then pick " +
                "RuneLite as the game client and press Play; leave RuneLite on its Play Now screen and Run again (this step " +
                "takes the character's name from RuneLite). (Mouse: click into the VM window; Right Ctrl gives it back.)")
        }
        # signed in already (made by hand since the last run)? Don't touch the launcher then
        $running = Use-VmPassword { ((Invoke-Guest $role.Vm "'UP=' + [bool](Get-Process JagexLauncher -EA 0)" 60 -AllowFail) -join ' ') -match 'UP=True' }
        if ($running) {
            $r = Invoke-LauncherSignin $role.Vm @('--check')
            if ($r.ok) { & $done $r; return }
        }
        $acct = Get-Account $fm $role.Name -Quiet
        $jagex = if ($acct) { Get-StoredSecret (Get-JagexCredentialTarget $acct) } else { $null }
        if (-not $jagex) {
            Show-VmWindow $role.Vm
            if (-not $running) { Use-VmPassword { Restart-GuestLauncher $role.Vm } }
            $addr = Get-RoleEmail $fm $role.Name
            return Waiting ("Make the $($role.Name)'s Jagex account by hand in the $($role.Vm) window (the Jagex Launcher is open " +
                "there, behind the VM's VPN): Create account with $addr (Jagex emails a code there). Once it's made, the " +
                "launcher opens RuneLite on its Play Now screen: leave it there and Run again (this step then takes the " +
                "character's name from RuneLite; the bot presses Play Now itself). (Mouse: click into the VM window; Right " +
                "Ctrl gives it back.)")
        }
        $jagex = $null
        $layout = Use-VmPassword { Get-GuestKeyboardLayout $role.Vm }
        [void](Set-VmScreen $role.Vm)   # (the sign-in reads the launcher off the screen: at the VM's own size)
        for ($try = 1; $try -le 2; $try++) {
            Write-Info "starting the Jagex Launcher in $($role.Vm)"
            Use-VmPassword { Restart-GuestLauncher $role.Vm }
            Start-Sleep 20      # (it loads its page)
            Write-Info "signing in as $acct (typed from this PC; keyboard layout $layout)"
            $r = Invoke-LauncherSignin $role.Vm @('--account', $acct, '--layout', $layout)
            if ($r.ok) { & $done $r; return }
            # one more go only when the launcher itself failed (its error page); never for anything a person must see
            if ($try -eq 1 -and $r.state -eq 'launcher-error') { Write-Info 'the launcher failed by itself: restarting it once'; continue }
            throw "launcher sign-in stopped: $($r.reason)$(if ($r.screenshot) { " (screen: $($r.screenshot))" })"
        }
    } $role
}

# each account role's game character name (what the bots log in as, farm.local.json accounts). Once a new account is
# made the launcher opens RuneLite on its Play Now screen (user, 2026-12-02). A brand-new account has NO name until its
# first login (the launcher says "No Name Set" and gives RuneLite an empty name), so that first login is by hand: Play
# Now, choose the name. When the person says it's done (runs setup again), RuneLite and the launcher are closed and
# the launcher reopened: it then shows the new name (user, 2026-12-02), read off its Old School page.
foreach ($role in @($fm.Roles.Values | Where-Object NeedsAccount)) {
    Add-Step "character:$($role.Name)" "Character name of the $($role.Name)'s account" {
        param($role)
        $acct = Get-Account $fm $role.Name -Quiet
        if ($acct) { return Done $acct }
        NotDone 'not known yet'
    } {
        param($role)
        if (-not (Test-VmRunning $role.Vm)) { throw "$($role.Vm) is not running" }
        $asked = "character-asked:$($role.Vm):$($role.Name)"
        $take = { param($n) Set-RoleAccount $role.Name $n; Write-Ok "character name: $n" }
        $rl = Use-VmPassword { Get-GuestRuneLiteCharacter $role.Vm }
        if ($rl) { & $take $rl; return }
        $ask = {
            Show-VmWindow $role.Vm
            Set-Ticked $asked
            Waiting ("The character has no name yet (a brand-new account). In the $($role.Vm) window, in RuneLite: Play Now, " +
                "choose the character's name (and accept the game's terms). Then Run again: setup closes RuneLite and the " +
                "launcher, reopens the launcher and reads the new name from it. (Mouse: click into the VM window; Right Ctrl " +
                "gives it back.)")
        }
        if (Test-LinuxVm $role.Vm) {
            # Linux (Bolt): no launcher screens to read; RuneLite started from Bolt carries the name once there is one
            Show-VmWindow $role.Vm
            if ($rl -eq '' -and -not (Get-SetupState).ticked.PSObject.Properties[$asked]) {
                Set-Ticked $asked
                return Waiting ("The character has no name yet (a brand-new account). In the $($role.Vm) window, in RuneLite: " +
                    "Play Now, choose the character's name (and accept the game's terms). Then close RuneLite, press Play in Bolt " +
                    "again (it hands RuneLite the new name) and Run again. (Mouse: click into the VM window; Right Ctrl gives it back.)")
            }
            return Waiting ("Could not read the character's name in $($role.Vm): start RuneLite from Bolt (Play), or enter the " +
                "character's name on the setup page (`"game account of the $($role.Name)`"), then Run again.")
        }
        # the first time here with a nameless RuneLite open: the person names the character first
        if ($rl -eq '' -and -not (Get-SetupState).ticked.PSObject.Properties[$asked]) { return & $ask }
        # (named since, or no RuneLite): a fresh launcher shows the name
        Write-Info "closing RuneLite and the launcher in $($role.Vm), then reopening the launcher for the character's name"
        Use-VmPassword {
            Invoke-Guest $role.Vm "Get-Process RuneLite -EA 0 | Stop-Process -Force -EA 0; 'closed'" 60 -AllowFail | Out-Null
            Restart-GuestLauncher $role.Vm
        }
        Start-Sleep 25      # (it loads its Old School page)
        $r = Invoke-LauncherSignin $role.Vm @('--check')
        if ($r.ok -and $r.character -and $r.character -ne 'No Name Set') { & $take $r.character; return }
        if ($r.ok -and $r.character -eq 'No Name Set') {
            Write-Info 'the launcher still says No Name Set'
            return & $ask
        }
        Show-VmWindow $role.Vm
        Waiting ("Could not read the character's name from the launcher in $($role.Vm) (screen: $($r.state)). Pick Old School " +
            "in the launcher, or enter the character's name on the setup page (`"game account of the $($role.Name)`"), then Run again.")
    } $role
}

foreach ($role in $fm.Roles.Values) {
    $items = @($fm.Def.checklist.all) + @($fm.Def.checklist.($role.Name)) | Where-Object { $_ }
    if (-not $items) { continue }
    Add-Step "checklist:$($role.Name)" "By hand in $($role.Vm) for the $($role.Name) ($($items.Count) items)" {
        param($a); $role = $a.Role; $items = $a.Items
        $t = (Get-SetupState).ticked
        $left = @(for ($i = 0; $i -lt $items.Count; $i++) { if (-not $t.PSObject.Properties["$($role.Name):$i"]) { $i } })
        if (-not $left) { return Done 'all ticked' }
        if ((Test-VmRunning $role.Vm) -and (Test-BotWorking $role.Name)) { return Done 'the bot is working' }
        NotDone "$($left.Count) of $($items.Count) not ticked yet"
    } {
        param($a); $role = $a.Role; $items = $a.Items
        if ($Yes) {
            # (-Yes never ticks these: they need a person)
            Write-Action "Needs a person, in $($role.Vm) (run setup.ps1 without -Yes to tick them off):"
            $t = (Get-SetupState).ticked
            for ($i = 0; $i -lt $items.Count; $i++) { if (-not $t.PSObject.Properties["$($role.Name):$i"]) { Write-Info "[ ] $($items[$i])" } }
            return
        }
        if (-not (Test-VmRunning $role.Vm)) { Start-FarmVm $role.Vm -Window } else { Show-VmWindow $role.Vm }
        Write-Action "In the $($role.Vm) window (mouse: click into it; Right Ctrl gives it back):"
        $t = (Get-SetupState).ticked
        for ($i = 0; $i -lt $items.Count; $i++) {
            if ($t.PSObject.Properties["$($role.Name):$i"]) { Write-Ok $items[$i]; continue }
            Write-Info "[ ] $($items[$i])"
            if (Confirm-Yes 'Done?') { Set-Ticked "$($role.Name):$i" } else { Write-Info '    (left for later)'; return }
        }
    } ([pscustomobject]@{ Role = $role; Items = $items })
}

Add-Step 'hypervisor' 'Windows hypervisor + Memory Integrity back on' {
    if (Test-Path $HypervisorState) { return NotDone 'switched off for the VM builds; not back on yet' }
    $hvci = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\DeviceGuard\Scenarios\HypervisorEnforcedCodeIntegrity' -ErrorAction SilentlyContinue).Enabled
    $now = (Get-CimInstance Win32_ComputerSystem).HypervisorPresent
    if ($hvci -eq 1 -and -not $now) { return Done 'on from the next reboot' }
    Done $(if ($hvci -eq 1) { 'on' } else { 'as it was before (Memory Integrity was off)' })
} {
    & (Join-Path $Here 'vm\hypervisor.ps1') on
    Write-Info 'Takes effect at the next reboot (no hurry: the bots run either way).'
}

Add-Step 'services' 'Services as scheduled tasks, desktop icon (install.ps1)' {
    # a test farm (farm.json "test": true) never becomes this PC's default farm and gets no tasks / icon
    if ($fm.Def.test) { return Done 'test farm: no service tasks, not made the default farm' }
    if ((Get-MachineSettings).default -ne $fm.Dir){ return NotDone "this PC's default farm is $((Get-MachineSettings).default)" }
    $out = & (Join-Path $Here 'install.ps1') -Farm $fm.Dir -Look 6>&1 | Out-String
    $todo = @($out -split "`r?`n" | Where-Object { $_ -match 'would be' } | ForEach-Object { $_.Trim() })
    if ($todo) { NotDone ($todo -join '; ') } else { Done "$(@($fm.Def.services).Count) service tasks + icon up to date" }
} {
    & (Join-Path $Here 'install.ps1') -Farm $fm.Dir
}

if ($fm.Def.alerts.telegram) {
    $alertModule = $fm.Def.alerts.telegram
    $tgCred = if ($fm.Def.alerts.credential) { $fm.Def.alerts.credential } else { 'wizard-eyes/telegram' }
    Add-Step 'alerts' 'Telegram alerts' {
        if (-not (Get-StoredSecret $tgCred)) { return NotDone "no bot token in Credential Manager ($tgCred)" }
        $s = (Invoke-FarmModule $alertModule @('status')) -join ' '
        if ($s -match '\bpaired') { if ($s -match 'not paired') { NotDone 'token stored, phone not paired' } else { Done 'token stored, paired' } }
        else { NotDone "status: $s" }
    } {
        if (-not (Get-StoredSecret $tgCred)) {
            Write-Action 'Make a Telegram bot: in Telegram, open @BotFather, send /newbot, pick a name; it gives a token.'
            Start-Process 'https://t.me/BotFather'
            Write-Info 'Then paste the token at the password prompt below (nothing shows while you type).'
            cmdkey /generic:$tgCred /user:bot /pass
            if (-not (Get-StoredSecret $tgCred)) { Write-Info 'no token stored'; return }
        }
        $s = (Invoke-FarmModule $alertModule @('status')) -join ' '
        if ($s -match 'not paired') {
            Write-Action 'Pairing: send your bot the message shown below from your phone (waits a few minutes).'
            Invoke-FarmModule $alertModule @('pair') -Live
        }
        $s = (Invoke-FarmModule $alertModule @('status')) -join ' '
        if ($s -notmatch 'not paired' -and $s -match 'paired') {
            Invoke-FarmModule $alertModule @('test') -Live
            Write-Info 'A test alert went to your phone.'
        }
    }
}

if ($fm.Def.phone) {
    $phonePort = $fm.Def.phone.port
    $phoneModule = $fm.Def.phone.module
    Add-Step 'phone' "Phone page through Tailscale (port $phonePort)" {
        $ts = Get-TailscaleStatus
        if (-not $ts) { return NotDone 'Tailscale not installed / not answering' }
        if ($ts.BackendState -ne 'Running') { return NotDone "Tailscale: $($ts.BackendState) (log in)" }
        $host_ = $ts.Self.DNSName.TrimEnd('.')
        $s = (Invoke-FarmModule $phoneModule @('status')) -join ' '
        if ($s -notmatch "host: $([regex]::Escape($host_))") { return NotDone "page host not set to $host_ ($s)" }
        if ($s -notmatch 'key: set') { return NotDone 'no key for the page' }
        $serve = (& $Tailscale serve status --json) -join ' '
        if ($serve -notmatch "127\.0\.0\.1:$phonePort") { return NotDone "tailscale serve doesn't point at port $phonePort" }
        Done "https://$host_ (tailnet only)"
    } {
        $ts = Get-TailscaleStatus
        if (-not $ts -or $ts.BackendState -ne 'Running') {
            Write-Action 'Log in to Tailscale (a browser page opens); use the same account on the phone (Tailscale app).'
            & $Tailscale up
            $ts = Get-TailscaleStatus
            if (-not $ts -or $ts.BackendState -ne 'Running') { Write-Info 'Tailscale is not logged in yet'; return }
        }
        $host_ = $ts.Self.DNSName.TrimEnd('.')
        $s = (Invoke-FarmModule $phoneModule @('status')) -join ' '
        if ($s -notmatch "host: $([regex]::Escape($host_))") { Invoke-FarmModule $phoneModule @('host', $host_) -Live }
        if ($s -notmatch 'key: set') {
            Write-Action 'A new key for the phone page is shown ONCE: keep it in your password manager.'
            Invoke-FarmModule $phoneModule @('key') -Live
            Wait-Enter 'Saved it'
        }
        $serve = (& $Tailscale serve status --json) -join ' '
        if ($serve -notmatch "127\.0\.0\.1:$phonePort") {
            Write-Info 'HTTPS certificates must be on for the tailnet (admin console > DNS) the first time.'
            & $Tailscale serve --bg $phonePort
        }
        Write-Info "Phone: Tailscale app logged in, then open https://$host_"
        if ($fm.Def.phone.app) { Write-Info "App: $($fm.Def.phone.app)" }
    }
}

# farms run by the new planner (farm.json "planner": {"args": [...]}) instead of "services": its venv,
# then the planner itself at the farm's coordination address (it answers the bots there)
$PlannerPython = Join-Path $fm.Engine 'planner-venv\Scripts\python.exe'
function Test-PlannerUp { try { [void](Invoke-RestMethod "$($fm.Def.coordination)/bots" -TimeoutSec 5); $true } catch { $false } }
if ($fm.Def.planner) {
    Add-Step 'planner-venv' 'Planner venv (recent Python from uv, FastAPI)' {
        if (Test-Path $PlannerPython) { Done $PlannerPython } else { NotDone 'not made yet' }
    } {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here 'planner-venv.ps1')
    }
    Add-Step 'planner' "Planner running ($($fm.Def.coordination))" {
        if (Test-PlannerUp) { Done "answers at $($fm.Def.coordination)" } else { NotDone 'not running' }
    } {
        $port = ([uri]$fm.Def.coordination).Port
        New-Item -ItemType Directory -Force $fm.LogDir | Out-Null
        $log = Join-Path $fm.LogDir "planner-$($fm.Name).log"
        $plannerArgs = @('-m', 'wizard_eyes.planner', 'serve', '--farm', "`"$($fm.Dir)`"", '--port', $port) + @($fm.Def.planner.args)
        if ($Roles) { $plannerArgs += @('--setup-roles', (@($fm.Roles.Keys) -join ',')) }
        # hidden, outliving this script; PYTHONPATH = the engine (inherited by the child)
        $env:PYTHONPATH = Join-Path $fm.Engine 'python'
        Start-Process cmd -ArgumentList '/c', "`"`"$PlannerPython`" $($plannerArgs -join ' ') >> `"$log`" 2>&1`"" -WindowStyle Hidden -WorkingDirectory $fm.Engine
        $end = (Get-Date).AddSeconds(60)
        while (-not (Test-PlannerUp) -and (Get-Date) -lt $end) { Start-Sleep 2 }
        Write-Info "log: $log"
    }
}

# only bots in phase 'bot' with a script run one (the planner's page: new / played by hand bots don't)
# (bot scripts don't run on Linux VMs yet: the engine isn't ported)
$Runnable = @($fm.Roles.Values | Where-Object { $_.Script -and $_.Phase -eq 'bot' -and $_.VmType -ne 'linux' } | ForEach-Object Name)
$ByHand = @($fm.Roles.Values | Where-Object { $_.Name -notin $Runnable } | ForEach-Object { "$($_.Name) ($(if ($_.VmType -eq 'linux' -and $_.Phase -eq 'bot') { 'Linux: no engine yet' } else { $_.Phase }))" })
Add-Step 'start' 'Bots working' {
    $off = @($Runnable | Where-Object { -not (Test-BotWorking $_) })
    $hand = if ($ByHand) { "; no script: $($ByHand -join ', ')" } else { '' }
    if ($off) { NotDone "not working: $($off -join ', ')$hand" } else { Done "all $($Runnable.Count) working$hand" }
} {
    if ($fm.Def.planner) {
        # each bot that isn't working, through bot-control (starts its VM, VPN, deploys its code pin)
        foreach ($r in @($Runnable | Where-Object { -not (Test-BotWorking $_) })) {
            Write-Info "starting the $r"
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Here 'bot-control.ps1') -Role $r -Action start -Farm $fm.Dir
        }
    } else {
        & (Join-Path $Here 'start-farm.ps1') -Farm $fm.Dir
        Write-Info 'Started; logging in takes a few minutes. Watch them on the page.'
    }
    $script:StartedBots = $true
}

# --- run ---------------------------------------------------------------------
if ($Tick) { Set-Ticked $Tick; "ticked $Tick"; exit 0 }
if ($Only) { $Steps = @($Steps | Where-Object { $n = $_.Name; $Only | Where-Object { $n -like $_ } }) }
if ($Json) {
    if (-not $Look) { throw '-Json goes with -Look' }
    $tickedNow = (Get-SetupState).ticked
    foreach ($s in $Steps) {
        $isSkipped = [bool]($Skip | Where-Object { $s.Name -like $_ })
        $r = if ($isSkipped) { NotDone 'skipped' } else { try { @(& $s.Check $s.Arg 6>$null)[-1] } catch { NotDone "check failed: $($_.Exception.Message)" } }
        $o = [ordered]@{ name = $s.Name; title = $s.Title; ok = [bool]$r.Ok; detail = "$($r.Detail)"; skipped = $isSkipped }
        if ($s.Name -like 'checklist:*') {
            $o.items = @(for ($i = 0; $i -lt $s.Arg.Items.Count; $i++) {
                $key = "$($s.Arg.Role.Name):$i"
                [ordered]@{ key = $key; text = $s.Arg.Items[$i]; ticked = [bool]$tickedNow.PSObject.Properties[$key] } })
            $o.vm = $s.Arg.Role.Vm
        }
        [Console]::Out.WriteLine('STEP ' + ($o | ConvertTo-Json -Compress -Depth 5))
    }
    exit 0
}
Write-Host "$($fm.Name) farm setup$(if ($Look) { ' (look only)' })" -ForegroundColor Cyan
Write-Info "farm $($fm.Dir)"
Write-Info "engine $($fm.Engine)"
if ($Roles) { Write-Info "roles $($fm.Roles.Keys -join ', ') (-Roles)" }
if (-not $Look) { Remove-ItemProperty -Path $RunOnceKey -Name $RunOnceName -ErrorAction SilentlyContinue }

# -Markers: a line "@@STEP {step, state, detail}" at each change (checking / running / done / failed /
# skipped), for the planner setup page's progress view; the other output is unchanged
function Write-Mark([string]$Name, [string]$State, [string]$Detail = '') {
    if ($Markers) { [Console]::Out.WriteLine('@@STEP ' + (@{ step = $Name; state = $State; detail = $Detail } | ConvertTo-Json -Compress)) }
}
$todo = 0; $skipped = 0
foreach ($s in $Steps) {
    Write-Step "$($s.Name): $($s.Title)"
    if ($Skip | Where-Object { $s.Name -like $_ }) { Write-Info 'skipped (-Skip)'; Write-Mark $s.Name 'skipped'; $skipped++; continue }
    Write-Mark $s.Name 'checking'
    $r = @(& $s.Check $s.Arg)[-1]
    if ($r.Ok) { Write-Ok $r.Detail; Write-Mark $s.Name 'done' $r.Detail; continue }
    if ($Look) { Write-Todo $r.Detail; $todo++; continue }
    Write-Todo $r.Detail
    Write-Mark $s.Name 'running' $r.Detail
    $did = @(& $s.Do $s.Arg)
    $wait = $did | Where-Object { $_ -is [pscustomobject] -and $_.PSObject.Properties['Waiting'] } | Select-Object -Last 1
    if ($wait) {
        Write-Action $wait.Waiting
        Write-Mark $s.Name 'waiting' $wait.Waiting
        Write-Host "`nWaiting for you at '$($s.Name)': run this again once that's done (done steps are skipped)." -ForegroundColor Yellow
        exit 2
    }
    $r = @(& $s.Check $s.Arg)[-1]
    if ($r.Ok) { Write-Ok $r.Detail; Write-Mark $s.Name 'done' $r.Detail; continue }
    if ($s.Name -eq 'start' -and $script:StartedBots) { Write-Info $r.Detail; Write-Mark $s.Name 'done' "started ($($r.Detail))"; continue }
    Write-Todo $r.Detail
    Write-Mark $s.Name 'failed' $r.Detail
    Write-Host "`nStopped at '$($s.Name)': run this again once it's sorted (done steps are skipped)." -ForegroundColor Yellow
    exit 1
}
if ($Look -and $todo) { Write-Host "`n$todo step(s) to do." -ForegroundColor Yellow; exit 1 }
if ($skipped) { Write-Host "`nThe rest is set up ($skipped step(s) skipped)." -ForegroundColor Green }
else { Write-Host "`nEverything is set up." -ForegroundColor Green }

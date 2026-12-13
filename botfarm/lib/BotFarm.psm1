<#
Shared helpers for the botfarm scripts (Windows PowerShell 5.1).

A farm is a folder (usually in the bots' own repo) holding:
  farm.json         what the farm runs: roles (one bot each, in its own VM),
                    services on the host, the page, the icon; committed
  farm.local.json   this machine only, git-ignored: account names, ...
The engine's scripts take -Farm <folder>; without it they use
$env:WIZARD_EYES_FARM (set for a farm's services), then the default farm
registered on this machine (%LOCALAPPDATA%\wizard-eyes\botfarm.json).

    Import-Module "$PSScriptRoot\lib\BotFarm.psm1" -Force
    $fm = Get-Farm $Farm     # (not $farm: names ignore case, it would overwrite $Farm)
#>
$ErrorActionPreference = 'Stop'

$script:Engine = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$script:MachineFile = Join-Path $env:LOCALAPPDATA 'wizard-eyes\botfarm.json'
$script:PwFile = $null

# inside every bot VM (vm\guest-provision.ps1 sets them up). Each VM's Windows user has a human name of
# its own (Get-GuestUser; VMs from before 2026-11-27 are 'bot'); the repos are in its
# profile (Get-GuestRoot)
$GuestDrop = 'C:\wizard-eyes-provision'
$VmCredential = 'wizard-eyes/vm-user'

function Get-EngineRoot { $script:Engine }

# ---------------------------------------------------------------------------
# farms
# ---------------------------------------------------------------------------

function Get-MachineSettings {
    if (Test-Path $script:MachineFile) { Get-Content $script:MachineFile -Raw | ConvertFrom-Json }
    else { [pscustomobject]@{ default = $null } }
}

function Set-DefaultFarm([string]$Folder) {
    $s = Get-MachineSettings
    $s.default = (Resolve-Path $Folder).Path
    New-Item -ItemType Directory -Force (Split-Path $script:MachineFile) | Out-Null
    Write-Utf8 $script:MachineFile ($s | ConvertTo-Json)
}

# The FARM: the whole planner on this PC, above its groups (user, 2026-12-03); in the machine file beside "default"
# (wizard_eyes.botfarm.farm.farm_config has the same defaults).
function Get-FarmConfig {
    $s = Get-MachineSettings
    $groups = @($s.groups | Where-Object { $_ })
    [pscustomobject]@{
        Name        = if ($s.name) { $s.name } else { 'Farm' }
        Port        = if ($s.port) { [int]$s.port } else { 0 }
        Groups      = $groups
        PlannerArgs = @($s.planner_args | Where-Object { $_ -ne $null })
        AgentVms    = if ($s.agent_vms) { @($s.agent_vms) } else { @('wizard-eyes-vm*') }
    }
}

function Set-FarmConfig([hashtable]$Values) {
    $s = Get-MachineSettings
    foreach ($k in $Values.Keys) { $s | Add-Member -NotePropertyName $k -NotePropertyValue $Values[$k] -Force }
    New-Item -ItemType Directory -Force (Split-Path $script:MachineFile) | Out-Null
    Write-Utf8 $script:MachineFile ($s | ConvertTo-Json -Depth 5)
}

function Resolve-FarmFolder([string]$Farm) {
    if (-not $Farm) { $Farm = $env:WIZARD_EYES_FARM }
    if (-not $Farm) { $Farm = (Get-MachineSettings).default }
    if (-not $Farm) { throw 'No farm given (-Farm), and no default farm on this machine (botfarm\setup.ps1 sets one)' }
    if (-not (Test-Path (Join-Path $Farm 'farm.json'))) { throw "No farm.json in $Farm" }
    (Resolve-Path $Farm).Path
}

function Get-RepoRoot([string]$Folder) {
    $d = Get-Item $Folder
    while ($d) {
        if (Test-Path (Join-Path $d.FullName '.git')) { return $d.FullName }
        $d = $d.Parent
    }
    throw "$Folder is not inside a git repo"
}

function Get-Farm([string]$Farm) {
    $dir = Resolve-FarmFolder $Farm
    $def = Get-Content (Join-Path $dir 'farm.json') -Raw | ConvertFrom-Json
    $localPath = Join-Path $dir 'farm.local.json'
    $local = if (Test-Path $localPath) { Get-Content $localPath -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
    # (a group made on the planner page lives outside the repos: farm.json "repo" names its plugins' repo)
    $repo = if ($def.repo) { (Resolve-Path $def.repo).Path } else { Get-RepoRoot $dir }
    $f = [pscustomobject]@{
        Name = $def.name
        Dir = $dir
        Def = $def
        Local = $local
        LocalPath = $localPath
        Engine = $script:Engine
        Repo = $repo
        RepoName = Split-Path $repo -Leaf
        Python = Join-Path $script:Engine 'venv\Scripts\python.exe'
        StateDir = Join-Path $script:Engine $def.state_dir
        LogDir = Join-Path $script:Engine 'logs'
        Roles = [ordered]@{}
    }
    # VMs decommissioned for good and not given to a new bot since: their roles have no VM (planner farms.gone_vms)
    $gone = @($local.decommissioned | Where-Object { $_.vm } | ForEach-Object { $_.vm } | Where-Object {
        $b = if ($local.bots) { $local.bots.$_ } else { $null }
        -not $b -or -not $b.phase -or $b.phase -in 'retired', 'banned' })
    foreach ($p in $def.roles.PSObject.Properties) {
        $r = $p.Value
        # one bot per VM, the VM its home (user, 2026-12-02); its phase (new / hand / bot / retired / banned)
        # from farm.local.json "bots".<vm>.phase (the planner's page), else the role's, else bot
        $botHome = if ($local.bots -and $r.vm) { $local.bots.($r.vm) } else { $null }
        $phase = if ($botHome -and $botHome.phase) { $botHome.phase } elseif ($r.phase) { $r.phase } else { 'bot' }
        $f.Roles[$p.Name] = [pscustomobject]@{
            Phase = $phase
            VmType = if ($botHome -and $botHome.vm_type) { $botHome.vm_type } else { 'windows' }
            BotHost = if ($botHome -and $botHome.host) { $botHome.host } else { $null }
            Name = $p.Name
            Vm = if ($r.vm -in $gone) { $null } else { $r.vm }
            Task = if ($r.task) { $r.task } else { "WizardEyes-$($def.name)-$($p.Name)" }
            Script = $r.script
            # only watches and reports (no game input, no login): may run beside a person playing by hand
            Diagnostic = [bool]$r.diagnostic
            Vpn = Get-RoleVpnSetting $def $r
            Args = @($r.args)
            Log = "$($p.Name).log"
            Account = Get-Account $f $p.Name -Quiet
            # a role plays a game account only if its args name one ({account:ROLE} / {account})
            NeedsAccount = "$($r.args)" -match '\{account[:}]'
            Kind = $p.Name
            Group = if ($botHome -and $null -ne $botHome.group) { $botHome.group } elseif ($r.group) { $r.group } else {
                @($def.groups.PSObject.Properties | Where-Object { $p.Name -in @($_.Value.roles) } | ForEach-Object Name)[0] }
        }
    }
    # bots added on the planner's page with no farm.json role (farm.local.json "bots".<vm>): a role named after
    # their VM, with no script: setup builds the VM, its VPN, waits for the account made by hand and reads its
    # name, like any role's; nothing is started (played by hand until it gets a role and the phase 'bot')
    $homes = @($f.Roles.Values | ForEach-Object Vm)
    if ($local.bots) {
        $vpn = Get-RoleVpnSetting $def ([pscustomobject]@{})
        if (-not $vpn) { $vpn = @($f.Roles.Values | Where-Object Vpn | ForEach-Object Vpn | Select-Object -First 1)[0] }
        if (-not $vpn) { $vpn = [pscustomobject]@{ provider = 'proton' } }
        foreach ($p in $local.bots.PSObject.Properties) {
            if ($p.Name -in $gone -or $p.Name -in $homes -or $f.Roles.Contains($p.Name)) { continue }
            $b = $p.Value
            # its role from the catalog (bots.<vm>.role, picked on the planner's page): run under the VM's name
            $cat = if ($b.role -and $def.roles.($b.role)) { $def.roles.($b.role) } else { $null }
            $f.Roles[$p.Name] = [pscustomobject]@{
                Phase = if ($b.phase) { $b.phase } else { 'new' }
                VmType = if ($b.vm_type) { $b.vm_type } else { 'windows' }
                BotHost = if ($b.host) { $b.host } else { $null }
                Name = $p.Name
                Vm = $p.Name
                Task = "WizardEyes-$($def.name)-$($p.Name)"
                Script = if ($cat) { $cat.script } else { $null }
                Diagnostic = [bool]($cat -and $cat.diagnostic)
                Vpn = if ($cat -and (Get-RoleVpnSetting $def $cat)) { Get-RoleVpnSetting $def $cat } else { $vpn }
                Args = if ($cat) { @($cat.args) } else { @() }
                Log = "$($p.Name).log"
                Account = Get-Account $f $p.Name -Quiet
                NeedsAccount = $true
                Kind = if ($cat) { $b.role } else { $null }
                Group = if ($b.group) { $b.group } else { $null }
            }
        }
    }
    # {account} / {account:<its kind>} = its own account; for a page bot {account:<other role>} = the account of
    # the bot in its group with that role (two bots may share a role: user, 2026-12-02)
    foreach ($r in @($f.Roles.Values)) {
        if (-not $r.Args) { continue }
        $own = $r.Name; $kind = $r.Kind; $mine = $r
        $r.Args = @($r.Args | ForEach-Object {
            $a = "$_".Replace('{account}', "{account:$own}")
            [regex]::Replace($a, '\{account:([\w-]+)\}', {
                param($m)
                $x = $m.Groups[1].Value
                if ($x -eq $kind) { return "{account:$own}" }
                if ($mine.Kind -and $mine.Kind -ne $mine.Name -and $mine.Group) {
                    $partner = @($f.Roles.Values | Where-Object { $_.Kind -eq $x -and $_.Group -eq $mine.Group -and $_.Name -ne $own })
                    if ($partner.Count -eq 1) { return "{account:$($partner[0].Name)}" }
                }
                $m.Value
            })
        })
    }
    $f
}

# Only these roles of a farm (setup.ps1 / secrets.ps1 -Roles; the planner's setup page): e.g. one test role.
function Select-FarmRoles($Farm, [string[]]$Roles) {
    $Roles = @($Roles | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    if (-not $Roles) {
        # (setting up is per bot: a role no bot (VM) plays, e.g. Herbitrage's cleaner today, has nothing to set up)
        foreach ($k in @($Farm.Roles.Keys)) { if (-not $Farm.Roles[$k].Vm) { $Farm.Roles.Remove($k) } }
        return $Farm
    }
    $bad = @($Roles | Where-Object { -not $Farm.Roles.Contains($_) })
    if ($bad) { throw "no role $($bad -join ', ') in $($Farm.Name) (has: $($Farm.Roles.Keys -join ', '))" }
    foreach ($k in @($Farm.Roles.Keys)) { if ($k -notin $Roles) { $Farm.Roles.Remove($k) } }
    $Farm
}

function Get-Account($Farm, [string]$Role, [switch]$Quiet) {
    $a = $null
    if ($Farm.Local.accounts) { $a = $Farm.Local.accounts.$Role }
    if (-not $a -and -not $Quiet) { throw "No account for the $Role in $($Farm.LocalPath) (accounts.$Role)" }
    $a
}

# --- which code a VM gets (user, 2026-11-28): a commit, a tag (semantic version vX.Y.Z) or a branch ----------
# per repo: "engine" (this engine) and "farm" (the farm's repo), from -EngineRef / -FarmRef, else farm.json
#   "code": {"engine": "v0.2.0", "farm": "3bf18f5"}
# else HEAD of this PC's checkout. Resolved here to a commit, so a VM always runs a known commit; the VM
# keeps what it got in <repo>\code.json (the bots' heartbeat reports it, the planner shows it).
function Resolve-CodeRef([string]$Repo, [string]$Ref) {
    if (-not $Ref) { $Ref = 'HEAD' }
    $commit = (git -C $Repo rev-parse --verify -q "$Ref^{commit}")
    if ($LASTEXITCODE -ne 0 -or -not $commit) { throw "no commit '$Ref' in $(Split-Path $Repo -Leaf)" }
    $version = (git -C $Repo describe --tags --always $commit)
    [ordered]@{ repo = (Split-Path $Repo -Leaf); ref = $Ref; commit = "$commit".Trim(); short = "$commit".Trim().Substring(0, 7); version = "$version".Trim() }
}

function Get-FarmCode($Farm, [string]$EngineRef, [string]$FarmRef) {
    $pin = $Farm.Def.code
    if (-not $EngineRef -and $pin -and $pin.engine) { $EngineRef = $pin.engine }
    if (-not $FarmRef -and $pin -and $pin.farm) { $FarmRef = $pin.farm }
    [ordered]@{ engine = (Resolve-CodeRef $Farm.Engine $EngineRef); farm = (Resolve-CodeRef $Farm.Repo $FarmRef) }
}

# one line a host agent passes on to the planner as part of the job's result
function Write-JobResult($Result) { [Console]::Out.WriteLine('RESULT ' + ($Result | ConvertTo-Json -Compress -Depth 5)) }

# {engine} {farm} {repo} {control} {account:ROLE} in farm.json strings
function Expand-FarmText($Farm, [string]$Text) {
    $Text = $Text.Replace('{engine}', $Farm.Engine).Replace('{farm}', $Farm.Dir).Replace('{repo}', $Farm.Repo)
    $Text = $Text.Replace('{control}', (Join-Path $Farm.Engine 'botfarm\bot-control.ps1'))
    [regex]::Replace($Text, '\{account:([\w-]+)\}', { param($m) Get-Account $Farm $m.Groups[1].Value })
}

# the farm's coordination service as a VM sees it (NAT: the host's 127.0.0.1 is 10.0.2.2)
function Get-GuestCoordination($Farm) {
    $url = if ($Farm.Def.coordination) { $Farm.Def.coordination } else { 'http://127.0.0.1:8765' }
    $url -replace '//(127\.0\.0\.1|localhost)([:/]|$)', '//10.0.2.2$2'
}

# The teleports an ACCOUNT has (user, 2026-11-30: per account, not per bot): farm.json "accounts": {"<name>": {"teleports": [...]}};
# a role's args say "--teleports", "{teleports}" and get the list of the account that plays the role.
function Get-AccountTeleports($Farm, [string]$Role) {
    $acct = Get-Account $Farm $Role
    $t = $Farm.Def.accounts.$acct.teleports
    if (-not $t) { throw "No teleports for account $acct (farm.json accounts.$acct.teleports)" }
    @($t)
}

# Has the account that plays the role membership? farm.json "accounts": {"<name>": {"members": false}} for a free
# account (user, 2026-12-02: rawdogxtreme, vm9); not said = a member. A free account's bot logs in on a free world
# (the engine: WIZARD_EYES_MEMBERS=0, login.use_free_world).
function Test-AccountMember($Farm, [string]$Role) {
    $acct = Get-Account $Farm $Role -Quiet
    if (-not $acct -or -not $Farm.Def.accounts) { return $true }
    $a = $Farm.Def.accounts.$acct
    if (-not $a -or $null -eq $a.members) { return $true }
    [bool]$a.members
}

# the batch file a role's scheduled task runs in its VM (sent at every start)
function Get-RoleCmd($Farm, $Role) {
    if (Test-LinuxVm $Role.Vm) { return Get-RoleSh $Farm $Role }
    $engine = "$(Get-GuestRoot $Role.Vm)\wizard-eyes"
    $repo = "$(Get-GuestRoot $Role.Vm)\$($Farm.RepoName)"
    $argText = ($Role.Args | ForEach-Object {
        if ($_ -eq '{teleports}') { Get-AccountTeleports $Farm $Role.Name; return }
        $a = Expand-FarmText $Farm $_
        if ($a -match '[\s&|<>^]') { '"' + $a + '"' } else { $a }
    }) -join ' '
    $log = "$GuestDrop\$($Role.Log)"
    @(
        '@echo off'
        "set PYTHONPATH=$engine\python;$repo"
        'set PYTHONUNBUFFERED=1'
        'rem the engine sends a heartbeat as this role (wizard_eyes.heartbeat)'
        "set WIZARD_EYES_ROLE=$($Role.Name)"
        "set WIZARD_EYES_COORDINATOR=$(Get-GuestCoordination $Farm)"
        "set WIZARD_EYES_MEMBERS=$(if (Test-AccountMember $Farm $Role.Name) { 1 } else { 0 })"
        'rem bots only run while Num Lock (or Caps Lock) is on'
        'powershell -NoProfile -Command "if(-not [console]::NumberLock){(New-Object -ComObject WScript.Shell).SendKeys(''{NUMLOCK}'')}"'
        "cd /d $repo"
        "$engine\venv\Scripts\python.exe -u $($Role.Script) $argText > $log 2>&1"
        "echo exit %errorlevel% >> $log"
    ) -join "`r`n"
}

# Linux: the role's start script (bash), as Get-RoleCmd's .cmd: the bot on the VM's desktop (DISPLAY :0), its log in
# the drop folder, 'exit N' at its end. Run by its own systemd user unit (Start-GuestBot).
function Get-RoleSh($Farm, $Role) {
    $root = Get-GuestRoot $Role.Vm
    $engine = "$root/wizard-eyes"
    $repo = "$root/$($Farm.RepoName)"
    $q = { param($s) "'" + ($s -replace "'", "'\''") + "'" }
    $argText = ($Role.Args | ForEach-Object {
        if ($_ -eq '{teleports}') { Get-AccountTeleports $Farm $Role.Name; return }
        & $q (Expand-FarmText $Farm $_)
    }) -join ' '
    $log = "$(Get-GuestDrop $Role.Vm)/$($Role.Log)"
    @(
        '#!/bin/bash'
        "export PYTHONPATH=$(& $q "$engine/python:$repo") PYTHONUNBUFFERED=1"
        '# the engine sends a heartbeat as this role (wizard_eyes.heartbeat)'
        "export WIZARD_EYES_ROLE=$(& $q $Role.Name) WIZARD_EYES_COORDINATOR=$(& $q (Get-GuestCoordination $Farm))"
        "export WIZARD_EYES_MEMBERS=$(if (Test-AccountMember $Farm $Role.Name) { 1 } else { 0 })"
        'export DISPLAY=:0 XAUTHORITY="$HOME/.Xauthority"'
        "cd $(& $q $repo) || exit 1"
        '# bots only run while Num Lock (or Caps Lock) is on'
        "$(& $q "$engine/venv/bin/python") -m wizard_eyes.desktop numlock-on > $(& $q $log) 2>&1"
        "$(& $q "$engine/venv/bin/python") -u $(& $q ($Role.Script -replace '\\', '/')) $argText >> $(& $q $log) 2>&1"
        "echo `"exit `$?`" >> $(& $q $log)"
    ) -join "`n"
}

# Linux: the bot's systemd user unit (one per role; gone once it stops)
function Get-BotUnit($Role) { 'wizardeyes-bot-' + ($Role.Name -replace '[^\w-]', '-') }
$UserBus = 'uid=$(id -u); export XDG_RUNTIME_DIR=/run/user/$uid DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$uid/bus; '

# The bot's state in its VM: 'Running', 'Ready' (can start) or '' (not set up). Windows: its scheduled task's state.
# Inside Use-VmPassword.
function Get-GuestBotState($Role) {
    $n = $Role.Vm
    if (Test-LinuxVm $n) {
        $sh = "$(Get-GuestDrop $n)/$($Role.Name).sh"
        $out = (Invoke-Guest $n ($UserBus + "[ -f '$sh' ] && r=Ready || r=; systemctl --user is-active -q '$(Get-BotUnit $Role)' && r=Running; echo state=`$r") 60 -AllowFail) -join ' '
    } else {
        $out = (Invoke-Guest $n "'state=' + (Get-ScheduledTask '$($Role.Task)' -EA 0).State" 60 -AllowFail) -join ' '
    }
    if ($out -match 'state=(\w*)') { $Matches[1] } else { $null }
}

# Stops the bot in its VM (and any python left running its script). Inside Use-VmPassword.
function Stop-GuestBot($Role) {
    $n = $Role.Vm
    $leaf = [regex]::Escape((Split-Path $Role.Script -Leaf))
    if (Test-LinuxVm $n) {
        Invoke-Guest $n ($UserBus + "systemctl --user stop '$(Get-BotUnit $Role)' 2>/dev/null; sleep 1; pkill -f -- '$($leaf -replace "'", '')' ; true") 60 -AllowFail | Out-Null
        return
    }
    Invoke-Guest $n "Stop-ScheduledTask '$($Role.Task)'; Start-Sleep 1; Get-CimInstance Win32_Process -Filter `"Name='python.exe'`" | ? { `$_.CommandLine -match '$leaf' } | % { Stop-Process -Id `$_.ProcessId -Force -EA 0 }" 60 -AllowFail | Out-Null
}

# The RuneLite profile the VM's RuneLite starts with next (user, 2026-12-04): 'naughty' for a bot, 'good' for a
# person playing by hand. Nothing while RuneLite is open (it keeps its own; its profile panel switches by hand),
# nor with an engine older than --activate. Both are first brought up to date from the asset store (re-imported
# only when the published reference changed since the last import: user, 2026-12-13, a fixed reference reaches
# every bot at its next start, not only new VMs; the old one is kept as .bak-<time>; the account's own rsprofile
# file is not touched), so a VM provisioned before 'good' existed gets it too. -CloseStale (a bot start, user
# 2026-12-13): an open RuneLite whose naughty profile isn't the published reference as it is now is closed first
# (the bot logs in again), so the fix reaches it at once. Returns the tool's lines. Inside Use-VmPassword.
function Set-GuestRuneLiteProfile([string]$Vm, [ValidateSet('naughty', 'good')][string]$Name, [switch]$CloseStale) {
    $root = Get-GuestRoot $Vm
    $closeLinux = if ($CloseStale) {
        "if pgrep -f -i 'java.*runelite' >/dev/null && PYTHONPATH=python venv/bin/python utility/runelite_profile.py --stale | grep -q STALE; then " +
        "echo 'Closed RuneLite: its profile was out of date'; pkill -f -i 'java.*runelite'; " +
        "for i in `$(seq 30); do pgrep -f -i 'java.*runelite' >/dev/null || break; sleep 1; done; " +
        "pkill -9 -f -i 'java.*runelite'; sleep 1; fi; "
    } else { '' }
    $closeWindows = if ($CloseStale) {
        "if ((Get-Process RuneLite -EA 0) -and ((& `"`$e\venv\Scripts\python.exe`" `"`$e\utility\runelite_profile.py`" --stale) -match 'STALE')) { " +
        "'Closed RuneLite: its profile was out of date'; Get-Process RuneLite -EA 0 | % { [void]`$_.CloseMainWindow() }; " +
        "for (`$i = 0; `$i -lt 30 -and (Get-Process RuneLite -EA 0); `$i++) { Start-Sleep 1 }; Get-Process RuneLite -EA 0 | Stop-Process -Force; Start-Sleep 1 }; "
    } else { '' }
    $code = if (Test-LinuxVm $Vm) {
        "cd '$root/wizard-eyes' 2>/dev/null && [ -x venv/bin/python ] && { $closeLinux" + "pgrep -f -i 'java.*runelite' >/dev/null || " +
        "PYTHONPATH=python venv/bin/python utility/runelite_profile.py --import-profile --no-activate; " +
        "PYTHONPATH=python venv/bin/python utility/runelite_profile.py --import-profile --name good --no-activate; " +
        "PYTHONPATH=python venv/bin/python utility/runelite_profile.py --activate $Name; }"
    } else {
        "`$e = '$root\wizard-eyes'; if (Test-Path `"`$e\venv\Scripts\python.exe`") { `$env:PYTHONPATH = `"`$e\python`"; $closeWindows" +
        "if (-not (Get-Process RuneLite -EA 0)) { & `"`$e\venv\Scripts\python.exe`" `"`$e\utility\runelite_profile.py`" --import-profile --no-activate; " +
        "& `"`$e\venv\Scripts\python.exe`" `"`$e\utility\runelite_profile.py`" --import-profile --name good --no-activate }; " +
        "& `"`$e\venv\Scripts\python.exe`" `"`$e\utility\runelite_profile.py`" --activate $Name }"
    }
    @(Invoke-Guest $Vm $code 150 -AllowFail) | Where-Object { $_ -match '^(Profile|Not switched|Imported|Closed)' }
}

# Sends the role's start script (and makes its task, Windows) and starts the bot, its old log deleted.
# Inside Use-VmPassword.
# Linux VMs: Xfce's second panel (the dock at the bottom, auto-hidden) gone from the desktop (user, 2026-12-04):
# hidden, it is a white 3-pixel strip drawn over the game window (306x3, seen on vm9). Debian's default layout
# has it; a VM's user got it at the first login (the template's, so every clone). Done through the running
# session (xfconf over its D-Bus), then the panel started again (as a user unit: it must outlive this guest
# session; dropping it from the config alone shows the dock in full until the panel restarts). The top panel
# goes for a second meanwhile (a maximised window grows, then shrinks back): before a bot starts, not under one.
# Nothing when it's already gone, or nobody's logged in. Returns 'removed', 'none' or ''. Inside Use-VmPassword.
function Remove-GuestLinuxDock([string]$Vm) {
    if (-not (Test-LinuxVm $Vm)) { return '' }
    $sh = @'
uid=$(id -u)
pid=$(pgrep -u "$uid" -x xfce4-panel | head -1)
[ -n "$pid" ] || { echo DOCK=none; exit 0; }
export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/$uid $(tr '\0' '\n' < /proc/$pid/environ | grep '^DBUS_SESSION_BUS_ADDRESS=')
if xfconf-query -c xfce4-panel -p /panels 2>/dev/null | grep -qx 2; then
    keep=$(xfconf-query -c xfce4-panel -p /panels | grep -xE '[0-9]+' | grep -vx 2 | sed 's/^/-t int -s /' | tr '\n' ' ')
    xfconf-query -c xfce4-panel -p /panels $keep -a && xfconf-query -c xfce4-panel -p /panels/panel-2 -r -R
    xfce4-panel --quit
    for i in $(seq 10); do pgrep -u "$uid" -x xfce4-panel >/dev/null || break; sleep 0.5; done
    pkill -u "$uid" -x xfce4-panel; sleep 0.5
    pgrep -u "$uid" -x xfce4-panel >/dev/null || systemd-run --user --collect --quiet \
        --unit=wizardeyes-xfce4-panel-$(date +%s) --setenv=DISPLAY=:0 --setenv=XAUTHORITY=$HOME/.Xauthority \
        --setenv=DBUS_SESSION_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS xfce4-panel
    sleep 2
    echo DOCK=removed
else
    echo DOCK=none
fi
'@
    $out = (Invoke-Guest $Vm $sh 60 -AllowFail) -join ' '
    if ($out -match 'DOCK=(\w+)') { $Matches[1] } else { '' }
}

function Start-GuestBot($Farm, $Role) {
    $n = $Role.Vm
    if (Test-LinuxVm $n) {
        $drop = Get-GuestDrop $n
        $sh = "$drop/$($Role.Name).sh"
        Set-GuestText $n $sh (Get-RoleSh $Farm $Role)
        $out = (Invoke-Guest $n ($UserBus + "rm -f '$drop/$($Role.Log)'; systemctl --user reset-failed '$(Get-BotUnit $Role)' 2>/dev/null; " +
            "systemd-run --user --collect --quiet --unit='$(Get-BotUnit $Role)' bash '$sh' && echo STARTED") 60 -AllowFail) -join ' '
        if ($out -notmatch 'STARTED') { throw "the bot did not start in ${n}: $out" }
        return
    }
    Set-GuestText $n "$GuestDrop\$($Role.Name).cmd" (Get-RoleCmd $Farm $Role)
    [void](Install-RoleTask $Farm $Role)
    Invoke-Guest $n "Remove-Item '$GuestDrop\$($Role.Log)' -EA 0; Start-ScheduledTask '$($Role.Task)'" 60 | Out-Null
}

# The last lines of the bot's log in its VM (progress backspaces dropped). Inside Use-VmPassword.
function Get-GuestBotLog($Role, [int]$Lines = 1) {
    $n = $Role.Vm
    if (Test-LinuxVm $n) {
        $p = "$(Get-GuestDrop $n)/$($Role.Log)"
        return ((Invoke-Guest $n "[ -f '$p' ] && tr '\r\b' '\n\n' < '$p' | grep -v '^\s*$' | grep -v Downloaded | tail -n $Lines" 60 -AllowFail) -join "`n").Trim()
    }
    ((Invoke-Guest $n ("`$t = Get-Content '$GuestDrop\$($Role.Log)' -Raw -EA 0; if (`$t) { (`$t -split '[\r\n\x08]+' | ? { `$_.Trim() -and `$_ -notmatch 'Downloaded' } | select -last $Lines) }") 60 -AllowFail) -join "`n").Trim()
}

function Get-RoleVbs($Role) {
    "CreateObject(""WScript.Shell"").Run ""cmd /c $GuestDrop\$($Role.Name).cmd"", 0, True"
}

# ---------------------------------------------------------------------------
# small things
# ---------------------------------------------------------------------------

function Write-Utf8([string]$Path, [string]$Text) {
    [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding $false))
}

function Test-Url([string]$Url) {
    try { [void](Invoke-RestMethod $Url -TimeoutSec 5); $true } catch { $false }
}

# ---------------------------------------------------------------------------
# VirtualBox
# ---------------------------------------------------------------------------

function Get-VBoxManage {
    $dir = $env:VBOX_MSI_INSTALL_PATH
    if (-not $dir) { $dir = $env:VBOX_INSTALL_PATH }
    if (-not $dir) { $dir = 'C:\Program Files\Oracle\VirtualBox\' }
    $exe = Join-Path $dir 'VBoxManage.exe'
    if (Test-Path $exe) { $exe } else { $null }
}

# VBoxManage with a timeout (its service has hung before); returns stdout
function Invoke-VBox {
    param([string[]]$VBoxArgs, [int]$TimeoutSec = 120, [switch]$AllowFail)
    $vbox = Get-VBoxManage
    if (-not $vbox) { throw 'VirtualBox is not installed' }
    $out = Join-Path $env:TEMP "vbox-$PID-out.txt"; $err = Join-Path $env:TEMP "vbox-$PID-err.txt"
    $quoted = $VBoxArgs | ForEach-Object { if ($_ -match '[\s"]' -or $_ -eq '') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }
    $p = Start-Process $vbox -ArgumentList $quoted -NoNewWindow -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    $null = $p.Handle   # PS 5.1: without this ExitCode stays empty
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
        $p.Kill(); throw "VBoxManage $($VBoxArgs[0]) timed out after ${TimeoutSec}s"
    }
    $text = Get-Content $out -Raw -ErrorAction SilentlyContinue
    $script:VBoxErr = Get-Content $err -Raw -ErrorAction SilentlyContinue
    Remove-Item $out, $err -ErrorAction SilentlyContinue
    if ($p.ExitCode -ne 0 -and -not $AllowFail) { throw "VBoxManage $($VBoxArgs[0]) failed: $text $($script:VBoxErr)" }
    "$text"
}

function Get-VmInfo([string]$Vm) {
    $info = @{}
    if (Test-RemoteVm $Vm) {
        # (remote: only what the scripts ask of it, its state)
        $st = Get-RemoteVmStatus $Vm
        if ($st) { $info['VMState'] = if ($st -eq 'Running') { 'running' } else { 'poweroff' }; $info['LimaStatus'] = $st }
        return $info
    }
    foreach ($line in ((Invoke-VBox @('showvminfo', $Vm, '--machinereadable') -AllowFail) -split "`r?`n")) {
        if ($line -match '^"?([^"=]+)"?="?(.*?)"?$') { $info[$Matches[1]] = $Matches[2] }
    }
    $info
}

# A VM VirtualBox still calls "stopping" long after its process ended (vm9, 2026-12-03: its window closed at 14:25,
# VBoxSVC never heard the end; showvminfo then fails to lock it and it can't be started). Restarting VBoxSVC would
# take the running VMs down with it, so the VM is unregistered and registered again from its .vbox file (files and
# disks untouched: a linked clone's disk is in its template's media registry), which puts it back at "powered off".
# $true if it was repaired. Only when no VM process has it and its log hasn't moved for $Minutes.
function Repair-StuckVm([string]$Vm, [int]$Minutes = 2) {
    if (Test-RemoteVm $Vm) { return $false }
    $long = (Invoke-VBox @('list', 'vms', '--long') -TimeoutSec 180 -AllowFail) -join "`n"
    $block = ($long -split '(?m)^(?=Name:\s+\S)' | Where-Object { $_ -match "^Name:\s+$([regex]::Escape($Vm))\s*`n" }) | Select-Object -First 1
    if (-not $block -or $block -notmatch '(?m)^State:\s+(stopping|aborting)\b') { return $false }
    if (Test-VmRunning $Vm) { return $false }
    if ($block -notmatch '(?m)^Config file:\s+(.+\.vbox)\s*$') { return $false }
    $cfg = $Matches[1].Trim()
    $log = Join-Path (Split-Path $cfg) 'Logs\VBox.log'
    if ((Test-Path $log) -and (Get-Item $log).LastWriteTime -gt (Get-Date).AddMinutes(-$Minutes)) { return $false }
    if (@(Get-Process VirtualBoxVM, VBoxHeadless -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Vm *" })) { return $false }
    Invoke-VBox @('unregistervm', $Vm) | Out-Null
    Invoke-VBox @('registervm', $cfg) | Out-Null
    # its disks can still be "locked write" by the dead session (VBoxSVC's memory only: the files are free), and then
    # it won't power up (VBOX_E_INVALID_OBJECT_STATE): each such disk is copied under a new UUID and the copy put in
    # its place (a differencing disk keeps its parent). The old file stays until VBoxSVC restarts (then delete it).
    $info = Get-VmInfo $Vm
    foreach ($k in @($info.Keys | Where-Object { $_ -match '^(.+)-ImageUUID-(\d+)-(\d+)$' })) {
        $null = $k -match '^(.+)-ImageUUID-(\d+)-(\d+)$'
        $ctl, $port, $dev = $Matches[1], $Matches[2], $Matches[3]
        $path = $info["$ctl-$port-$dev"] -replace '\\\\', '\'
        if ($path -notmatch '\.vdi$' -or -not (Test-Path $path)) { continue }
        $state = (Invoke-VBox @('showmediuminfo', 'disk', $info[$k]) -AllowFail) -join "`n"
        if ($state -notmatch '(?m)^State:\s+locked write') { continue }
        $copy = Join-Path (Split-Path $path) ("$Vm-disk-{0}.vdi" -f (Get-Date -Format 'yyyyMMddHHmmss'))
        Copy-Item -LiteralPath $path $copy
        Invoke-VBox @('internalcommands', 'sethduuid', $copy) | Out-Null
        Invoke-VBox @('storageattach', $Vm, '--storagectl', $ctl, '--port', $port, '--device', $dev, '--type', 'hdd', '--medium', 'none') | Out-Null
        Invoke-VBox @('storageattach', $Vm, '--storagectl', $ctl, '--port', $port, '--device', $dev, '--type', 'hdd', '--medium', $copy) | Out-Null
        Write-Warning "${Vm}: its disk $path was still locked by the dead session: now runs on the copy $copy (delete the old file after VirtualBox restarts)"
    }
    $true
}

function Test-VmRunning([string]$Vm) {
    if (Test-RemoteVm $Vm) { return (Get-RemoteVmStatus $Vm) -eq 'Running' }
    (Invoke-VBox @('list', 'runningvms') -AllowFail) -match [regex]::Escape("`"$Vm`"")
}

function Test-VmLoggedIn([string]$Vm) {
    if (Test-RemoteVm $Vm) {
        # (remote: its desktop is the screen unit, up once the user's systemd is: linger, no login)
        if ((Get-RemoteVmStatus $Vm) -ne 'Running') { return $false }
        return ((Invoke-Guest $Vm 'systemctl --user is-active -q wizardeyes-screen && echo DESKTOP=up' 60 -AllowFail) -join ' ') -match 'DESKTOP=up'
    }
    (Invoke-VBox @('guestproperty', 'get', $Vm, '/VirtualBox/GuestInfo/OS/LoggedInUsers') -AllowFail) -match 'Value: [1-9]'
}

# Logical CPUs of the fastest cores (the P-cores of a hybrid CPU; all CPUs
# otherwise) in processor group 0, as a hex mask for "start /affinity".
# VMs pinned this way ran ~6x faster than unpinned on an i7-12700H.
function Get-FastCpuMask {
    if (-not ('BotFarm.CpuSets' -as [type])) {
        Add-Type -Namespace BotFarm -Name CpuSets -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError=true)]
public static extern bool GetSystemCpuSetInformation(IntPtr info, uint length, out uint returned, IntPtr process, uint flags);
'@
    }
    [uint32]$len = 0
    [void][BotFarm.CpuSets]::GetSystemCpuSetInformation([IntPtr]::Zero, 0, [ref]$len, [IntPtr]::Zero, 0)
    $buf = [Runtime.InteropServices.Marshal]::AllocHGlobal([int]$len)
    try {
        if (-not [BotFarm.CpuSets]::GetSystemCpuSetInformation($buf, $len, [ref]$len, [IntPtr]::Zero, 0)) { throw 'GetSystemCpuSetInformation failed' }
        $sets = @(); $off = 0
        while ($off -lt $len) {
            $size = [Runtime.InteropServices.Marshal]::ReadInt32($buf, $off)
            # SYSTEM_CPU_SET_INFORMATION: Size, Type, Id, Group(2), LogicalProcessorIndex, CoreIndex, LLC, Numa, EfficiencyClass
            $sets += [pscustomobject]@{
                Group = [Runtime.InteropServices.Marshal]::ReadInt16($buf, $off + 12)
                Index = [Runtime.InteropServices.Marshal]::ReadByte($buf, $off + 14)
                Class = [Runtime.InteropServices.Marshal]::ReadByte($buf, $off + 18)
            }
            $off += $size
        }
    } finally { [Runtime.InteropServices.Marshal]::FreeHGlobal($buf) }
    $g0 = @($sets | Where-Object Group -eq 0)
    $best = ($g0 | Measure-Object Class -Maximum).Maximum
    [uint64]$mask = 0
    foreach ($s in $g0 | Where-Object Class -eq $best) { $mask = $mask -bor ([uint64]1 -shl $s.Index) }
    '{0:X}' -f $mask
}

# Start a VM pinned to the fast cores (VirtualBox won't change it later).
# -Window also opens its window (closing that window can offer to stop the VM: detach).
function Start-FarmVm([string]$Vm, [switch]$Window) {
    $h = Get-VmHost $Vm
    if ($h) {
        Invoke-Lima $h @('start', '--tty=false', $Vm) -TimeoutSec 600 | Out-Null
        if ((Get-RemoteVmStatus $Vm) -ne 'Running') { throw "$Vm did not start on $($h.Name)" }
        if ($Window) { Show-VmWindow $Vm }
        return
    }
    $dir = Split-Path (Get-VBoxManage)
    $mask = Get-FastCpuMask
    # the last run's "logged in" can outlive a power-off (VM3, 2026-11-27): it would pass the login wait at once
    Invoke-VBox @('guestproperty', 'delete', $Vm, '/VirtualBox/GuestInfo/OS/LoggedInUsers') -AllowFail | Out-Null
    Start-Process cmd -ArgumentList '/c', "start `"`" /min /affinity $mask `"$dir\VBoxHeadless.exe`" --startvm $Vm" -WindowStyle Hidden
    # VBoxHeadless starts in the background: the state reads 'poweroff' for a few seconds
    $end = (Get-Date).AddSeconds(60)
    while (-not (Test-VmRunning $Vm)) {
        if ((Get-Date) -gt $end) { throw "$Vm did not start" }
        Start-Sleep 2
    }
    if ($Window) { Start-Sleep 8; Show-VmWindow $Vm }
}

# The VM's own screen size (extradata wizard-eyes/screen = "WxH"), set when it is built (new-bot-vm / new-linux-vm
# stage 7). A VM started headless, or a window attached to a running VM, can leave the guest at 800x600, which the
# scaled window then blows up to fill the screen (vm5 and vm9, 2026-12-02): Set-VmScreen puts it back.
function Set-VmScreenSize([string]$Vm, [int]$Width, [int]$Height) {
    Invoke-VBox @('setextradata', $Vm, 'wizard-eyes/screen', "${Width}x$Height") -AllowFail | Out-Null
}
function Get-VmScreenSize([string]$Vm) {
    $remote = Get-RemoteVmEntry $Vm
    if ($remote) {
        if ("$($remote.screen)" -match '^(\d{3,5})x(\d{3,5})$') { return @([int]$Matches[1], [int]$Matches[2]) }
        return @(1920, 1200)
    }
    foreach ($key in 'wizard-eyes/screen', 'GUI/LastGuestSizeHint') {
        $v = "$(@(Invoke-VBox @('getextradata', $Vm, $key) -AllowFail) -join ' ')"
        if ($v -match '(\d{3,5})\s*[x,]\s*(\d{3,5})' -and [int]$Matches[1] -gt 800) {
            # (the window's last hint can include its frame: 1924x1086; even it out)
            return @(([int]$Matches[1] -band -8), ([int]$Matches[2] -band -2))
        }
    }
    @(1920, 1200)   # (the build scripts' default, farm.json vm_defaults on every farm so far)
}
function Get-VmVideoMode([string]$Vm) {
    if (Test-RemoteVm $Vm) { return Get-VmScreenSize $Vm }     # (Xvfb: always its own size)
    # (Invoke-VBox gives the whole output as one string: the old per-line match here never matched, so the size
    # was never put back)
    $v = (Get-VmInfo $Vm)['VideoMode']
    if ("$v" -match '^(\d+),(\d+),') { return @([int]$Matches[1], [int]$Matches[2]) }
    $null
}
# The guest's screen at its own size (Get-VmScreenSize), waited on (the guest's additions apply the hint: on Linux,
# VBoxClient in the logged-in desktop). $true when it is (or there is no known size to set), $false if it didn't take.
function Set-VmScreen([string]$Vm, [int]$Seconds = 30) {
    if (Test-RemoteVm $Vm) { return $true }
    $want = Get-VmScreenSize $Vm
    if (-not $want) { return $true }
    $end = (Get-Date).AddSeconds($Seconds)
    do {
        $now = Get-VmVideoMode $Vm
        if ($now -and $now[0] -eq $want[0] -and $now[1] -eq $want[1]) { return $true }
        Invoke-VBox @('controlvm', $Vm, 'setvideomodehint', "$($want[0])", "$($want[1])", '32') -AllowFail | Out-Null
        Start-Sleep 3
    } while ((Get-Date) -lt $end)
    $false
}

# The VM's window on this PC's screen, the guest at its own size first (before any step a person does in it).
function Show-VmWindow([string]$Vm) {
    if (Test-RemoteVm $Vm) {
        # remote: its screen through VNC (remote-screen.ps1: SSH tunnel + viewer; it runs until the viewer closes)
        if (-not (Get-RemoteScreenProcess $Vm)) {
            Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
                '-File', (Join-Path $PSScriptRoot '..\remote-screen.ps1'), '-Vm', $Vm
        }
        return
    }
    $open = Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Vm*" }
    # the guest keeps its own screen size and the window shows all of it, scaled: a window resized by hand used to
    # shrink the guest, and the maximised RuneLite then stuck out of the screen (user, 2026-11-27)
    Invoke-VBox @('setextradata', $Vm, 'GUI/AutoresizeGuest', 'false') -AllowFail | Out-Null
    Invoke-VBox @('setextradata', $Vm, 'GUI/Scale', 'true') -AllowFail | Out-Null
    # closing the window only detaches it (the VM runs on, headless): no "Close Virtual Machine" question, which
    # pauses the VM while it is open (vm9, 2026-12-02)
    Invoke-VBox @('setextradata', $Vm, 'GUI/RestrictedCloseActions', 'SaveState,Shutdown,PowerOff,PowerOffRestoringSnapshot') -AllowFail | Out-Null
    Invoke-VBox @('setextradata', $Vm, 'GUI/DefaultCloseAction', 'Detach') -AllowFail | Out-Null
    # a VM without a recorded size (built before 2026-12-02) keeps the one it has now, if it's a real one
    if (-not (Invoke-VBox @('getextradata', $Vm, 'wizard-eyes/screen') -AllowFail | Where-Object { "$_" -match '\d+x\d+' })) {
        $now = Get-VmVideoMode $Vm
        if ($now -and $now[0] -gt 800) { Set-VmScreenSize $Vm $now[0] $now[1] }
    }
    if (-not $open) {
        Start-Process (Get-VBoxManage) -ArgumentList 'startvm', $Vm, '--type', 'separate' -WindowStyle Hidden
        $end = (Get-Date).AddSeconds(30)
        while ((Get-Date) -lt $end -and -not (Get-Process VirtualBoxVM -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "$Vm*" })) { Start-Sleep 1 }
        Start-Sleep 3   # (the window attaching is what drops the guest to 800x600: after it)
    }
    if (-not (Set-VmScreen $Vm)) { Write-Warning "$Vm's screen did not take its size $((Get-VmScreenSize $Vm) -join 'x')" }
}

function Wait-VmLoggedIn([string]$Vm, [int]$Minutes = 6) {
    $end = (Get-Date).AddMinutes($Minutes)
    while (-not (Test-VmLoggedIn $Vm)) {
        if ((Get-Date) -gt $end) { throw "$Vm did not get to its desktop" }
        Start-Sleep 5
    }
}

# ---------------------------------------------------------------------------
# inside the VMs (guest control as the bot user)
# ---------------------------------------------------------------------------

Add-Type -Namespace BotFarm -Name Cred -MemberDefinition @'
[DllImport("advapi32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
public static extern bool CredRead(string target, int type, int flags, out IntPtr cred);
[DllImport("advapi32.dll")] public static extern void CredFree(IntPtr cred);
'@ -ErrorAction SilentlyContinue

if (-not ('BotFarm.CredWriter' -as [type])) {
    Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
namespace BotFarm {
  public static class CredWriter {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct CREDENTIAL {
      public int Flags; public int Type; public string TargetName; public string Comment;
      public long LastWritten; public int CredentialBlobSize; public IntPtr CredentialBlob;
      public int Persist; public int AttributeCount; public IntPtr Attributes; public string TargetAlias; public string UserName;
    }
    [DllImport("advapi32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool CredWriteW(ref CREDENTIAL cred, int flags);
    // a generic credential, kept for this Windows user on this PC (CRED_PERSIST_LOCAL_MACHINE)
    public static void Write(string target, string user, string secret) {
      byte[] b = System.Text.Encoding.Unicode.GetBytes(secret);
      if (b.Length > 2560) throw new ArgumentException("secret too long for Credential Manager (" + b.Length + " bytes)");
      CREDENTIAL c = new CREDENTIAL(); c.Type = 1; c.TargetName = target; c.UserName = user; c.Persist = 2;
      c.CredentialBlobSize = b.Length; c.CredentialBlob = Marshal.AllocHGlobal(b.Length);
      try { Marshal.Copy(b, 0, c.CredentialBlob, b.Length); if (!CredWriteW(ref c, 0)) throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error()); }
      finally { Marshal.FreeHGlobal(c.CredentialBlob); }
    }
  }
}
'@
}

# Stores a generic credential (any text, also several lines, up to 1280 characters). Never print it.
function Set-StoredSecret([string]$Target, [string]$Secret, [string]$User = 'wizard-eyes') {
    [BotFarm.CredWriter]::Write($Target, $User, $Secret)
}

# A generic credential's secret from Credential Manager, or $null. Never print it.
function Get-StoredSecret([string]$Target) {
    $p = [IntPtr]::Zero
    if (-not [BotFarm.Cred]::CredRead($Target, 1, 0, [ref]$p)) { return $null }
    try {
        # CREDENTIALW: Flags, Type, TargetName*, Comment*, LastWritten(8), BlobSize, Blob*
        $off = 8 + [IntPtr]::Size * 2 + 8
        $size = [Runtime.InteropServices.Marshal]::ReadInt32($p, $off)
        $blob = [Runtime.InteropServices.Marshal]::ReadIntPtr($p, $off + 8)
        [Runtime.InteropServices.Marshal]::PtrToStringUni($blob, $size / 2)
    } finally { [BotFarm.Cred]::CredFree($p) }
}

function Get-VmPassword { Get-StoredSecret $VmCredential }

# The VMs' Windows password: made once, shared by all bot VMs (each has its own user name).
function New-VmPassword {
    $chars = 'abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789'.ToCharArray()
    $bytes = New-Object byte[] 20
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $pw = -join ($bytes | ForEach-Object { $chars[$_ % $chars.Length] })
    cmdkey /generic:$VmCredential /user:vm-user /pass:$pw | Out-Null
    $pw
}

# Runs $Block with the VM password in a temp file (for --passwordfile), then deletes it.
function Use-VmPassword([scriptblock]$Block) {
    $pw = Get-VmPassword
    if (-not $pw) { throw "No VM password in Credential Manager ($VmCredential)" }
    $script:PwFile = Join-Path $env:TEMP "botfarm-$PID.pw"
    [IO.File]::WriteAllText($script:PwFile, $pw)
    try { & $Block } finally { Remove-Item $script:PwFile -ErrorAction SilentlyContinue; $script:PwFile = $null }
}

function Get-VmPasswordFile {
    if (-not $script:PwFile) { throw 'Use-VmPassword { ... } around guest calls' }
    $script:PwFile
}

# --- remote hosts (user, 2026-12-11) ------------------------------------------------------------------
# VMs on another computer (first: the brother's Mac mini, Lima VMs), driven FROM this PC over SSH (inside
# Tailscale): this PC's agent runs their jobs, so secrets (VPN configs, logins) never leave this PC but into
# the VM that needs them, as for local VMs. The register is %LOCALAPPDATA%\wizard-eyes\hosts.json (botfarm\
# hosts.ps1 edits it):
#   {"mac-mini": {"ssh": "rsvm@100.96.189.9", "key": "motherbear_mac_ed25519", "hypervisor": "lima",
#                 "limactl": "~/wizard-eyes-host/lima/bin/limactl", "guest_gateway": "192.168.5.2",
#                 "vms": {"wizard-eyes-vm14": {"type": "linux", "screen": "1920x1200"}}}}
# key: a file in ~\.ssh (or a full path); limactl / guest_gateway as shown when left out. A VM named there is
# remote: every helper below (guest commands, files, start / stop / state, the VPN, its screen) goes through
# SSH + limactl instead of VirtualBox. Lima VMs are Linux only, run headless: their desktop is Xvfb :0 +
# xfwm4 + x11vnc on the VM's own localhost (vm\linux\guest-lima-desktop.sh), seen through remote-screen.ps1.
$HostsFile = Join-Path $env:LOCALAPPDATA 'wizard-eyes\hosts.json'
$DefaultLimactl = '~/wizard-eyes-host/lima/bin/limactl'
$LimaGateway = '192.168.5.2'

function Get-FarmHosts {
    if (Test-Path $HostsFile) { Get-Content $HostsFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
}
function Save-FarmHosts($All) {
    New-Item -ItemType Directory -Force (Split-Path $HostsFile) | Out-Null
    Write-Utf8 $HostsFile ($All | ConvertTo-Json -Depth 6)
}

# A remote host's entry, with its Name; $null if there's none of that name
function Get-FarmHost([string]$Name) {
    $h = (Get-FarmHosts).PSObject.Properties[$Name]
    if (-not $h) { return $null }
    $o = $h.Value.PSObject.Copy()
    $o | Add-Member -NotePropertyName Name -NotePropertyValue $h.Name -Force
    $o
}

# The remote host a VM lives on, or $null for a VM of this PC (VirtualBox)
function Get-VmHost([string]$Vm) {
    foreach ($p in (Get-FarmHosts).PSObject.Properties) {
        if ($p.Value.vms -and $p.Value.vms.PSObject.Properties[$Vm]) { return Get-FarmHost $p.Name }
    }
    $null
}
function Test-RemoteVm([string]$Vm) { [bool](Get-VmHost $Vm) }

# The VM's own settings in the register ({type, screen}), $null for a local VM
function Get-RemoteVmEntry([string]$Vm) {
    $h = Get-VmHost $Vm
    if ($h) { $h.vms.$Vm } else { $null }
}

function Get-HostKeyFile($HostInfo) {
    $k = if ($HostInfo.key) { "$($HostInfo.key)" } else { throw "host $($HostInfo.Name) has no SSH key in $HostsFile" }
    if (-not [IO.Path]::IsPathRooted($k)) { $k = Join-Path $env:USERPROFILE ".ssh\$k" }
    if (-not (Test-Path $k)) { throw "no SSH key $k for host $($HostInfo.Name)" }
    $k
}

# A command on the remote host over SSH; returns its output (stderr joins it). $InputText goes to its stdin (UTF-8,
# LF): secrets and scripts travel there, never on a command line. The command is read by the host's login shell
# (zsh on a Mac): no quotes, $ or backquotes in it (they would be the host's to expand, and lost on the way).
function Invoke-HostCommand($HostInfo, [string]$Command, [string]$InputText, [int]$TimeoutSec = 120, [switch]$AllowFail) {
    if ($Command -match '[''"$`\\\r\n]') { throw "not a plain host command: $Command" }
    $psi = New-Object Diagnostics.ProcessStartInfo 'ssh.exe'
    $psi.Arguments = "-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o StrictHostKeyChecking=accept-new " +
        "-i `"$(Get-HostKeyFile $HostInfo)`" $($HostInfo.ssh) $Command"
    $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
    $psi.RedirectStandardInput = $true; $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [Text.Encoding]::UTF8; $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
    # (.NET Framework writes the console input encoding's preamble down a redirected stdin at once: with a UTF-8
    # console (chcp 65001) that is a BOM before the script, which the host's bash reads as part of its first word)
    $inEnc = $null
    try { $inEnc = [Console]::InputEncoding; [Console]::InputEncoding = New-Object Text.UTF8Encoding($false) } catch { }
    try { $p = [Diagnostics.Process]::Start($psi) }
    finally { if ($inEnc) { try { [Console]::InputEncoding = $inEnc } catch { } } }
    $outTask = $p.StandardOutput.ReadToEndAsync(); $errTask = $p.StandardError.ReadToEndAsync()
    try {
        if ($InputText) {
            $bytes = (New-Object Text.UTF8Encoding($false)).GetBytes(($InputText -replace "`r`n", "`n"))
            $p.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
        }
        $p.StandardInput.Close()
    } catch { }     # (ssh gone already: its output says why)
    $bytes = $null; $InputText = $null
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
        try { $p.Kill() } catch { }
        throw "ssh to $($HostInfo.Name) timed out after ${TimeoutSec}s ($($Command -replace '\s.*'))"
    }
    $p.WaitForExit()
    $text = $outTask.Result + $errTask.Result
    $script:HostExit = $p.ExitCode
    if ($p.ExitCode -ne 0 -and -not $AllowFail) {
        throw "on $($HostInfo.Name) ($($Command -replace '^(\S+\s+\S+).*', '$1')) failed ($($p.ExitCode)): $($text.Trim())"
    }
    $text
}

# limactl on the VM's host, with plain-word arguments
function Invoke-Lima($HostInfo, [string[]]$LimaArgs, [string]$InputText, [int]$TimeoutSec = 120, [switch]$AllowFail) {
    foreach ($a in $LimaArgs) { if ($a -notmatch '^[\w./:=@,+-]+$') { throw "not a plain limactl argument: $a" } }
    $lima = if ($HostInfo.limactl) { "$($HostInfo.limactl)" } else { $DefaultLimactl }
    Invoke-HostCommand $HostInfo (@($lima) + $LimaArgs -join ' ') $InputText $TimeoutSec -AllowFail:$AllowFail
}

# Lima's view of a VM: Running / Stopped / Broken..., '' if its host doesn't have it
function Get-RemoteVmStatus([string]$Vm) {
    $h = Get-VmHost $Vm
    $out = Invoke-Lima $h @('list', '--json', $Vm) -TimeoutSec 60 -AllowFail
    $line = @($out -split "`r?`n" | Where-Object { $_ -like '{*' })[0]
    if (-not $line) { return '' }
    "$(($line | ConvertFrom-Json).status)"
}

# Every VM of every remote host and its Lima status: @{vm = status}
function Get-RemoteVms {
    $all = @{}
    foreach ($p in (Get-FarmHosts).PSObject.Properties) {
        $h = Get-FarmHost $p.Name
        $out = try { Invoke-Lima $h @('list', '--json') -TimeoutSec 60 -AllowFail } catch { '' }
        $seen = @{}
        foreach ($line in @($out -split "`r?`n" | Where-Object { $_ -like '{*' })) {
            $o = $line | ConvertFrom-Json
            $seen["$($o.name)"] = "$($o.status)"
        }
        foreach ($vm in @($h.vms.PSObject.Properties.Name)) {
            $all[$vm] = if ($seen.ContainsKey($vm)) { $seen[$vm] } elseif ($out) { 'Missing' } else { 'Unknown' }
        }
    }
    $all
}

# The host's own public address (a VPN that shows it is leaking)
function Get-HostPublicIp($HostInfo) {
    "$(Invoke-HostCommand $HostInfo 'curl -s -m 8 https://api.ipify.org' -TimeoutSec 30 -AllowFail)".Trim()
}

# The address the VM reaches its host at (the VPN lock lets it through): VirtualBox's NAT or Lima's gateway
function Get-GuestGateway([string]$Vm) {
    $h = Get-VmHost $Vm
    if (-not $h) { return '10.0.2.2' }
    if ($h.guest_gateway) { "$($h.guest_gateway)" } else { $LimaGateway }
}

# The VNC password of a remote VM's screen (Credential Manager wizard-eyes/vnc/<vm>): made the first time
function Get-VncPasswordTarget([string]$Vm) { "wizard-eyes/vnc/$Vm" }
function Get-VncPassword([string]$Vm) {
    $pw = Get-StoredSecret (Get-VncPasswordTarget $Vm)
    if (-not $pw) {
        $chars = 'abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789'.ToCharArray()
        $b = New-Object byte[] 8
        [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
        $pw = -join ($b | ForEach-Object { $chars[$_ % $chars.Length] })    # (VNC passwords are 8 characters)
        Set-StoredSecret (Get-VncPasswordTarget $Vm) $pw 'vnc'
    }
    $pw
}

# A VNC password as a viewer's password file holds it (the classic fixed-key DES obfuscation, as vncpasswd makes)
function ConvertTo-VncPasswordBytes([string]$Password) {
    $key = [byte[]](23, 82, 107, 6, 35, 78, 88, 7) | ForEach-Object {
        $r = 0; for ($i = 0; $i -lt 8; $i++) { if ($_ -band (1 -shl $i)) { $r = $r -bor (1 -shl (7 - $i)) } }; [byte]$r }
    $plain = New-Object byte[] 8
    $src = [Text.Encoding]::ASCII.GetBytes($Password)
    [Array]::Copy($src, $plain, [Math]::Min(8, $src.Length))
    $des = New-Object Security.Cryptography.DESCryptoServiceProvider
    $des.Mode = 'ECB'; $des.Padding = 'None'
    $enc = $des.CreateEncryptor([byte[]]$key, (New-Object byte[] 8))
    $enc.TransformFinalBlock($plain, 0, 8)
}

# A remote VM's screen on this PC (remote-screen.ps1): the TigerVNC viewer kept in %LOCALAPPDATA%\wizard-eyes\
# tools (vncviewer64.exe, the signed standalone build), this PC's end of the tunnel on 127.0.0.1:59<NN> (vm<NN>)
$VncViewer = Join-Path $env:LOCALAPPDATA 'wizard-eyes\tools\vncviewer64.exe'
function Get-VncViewerPath { $VncViewer }
# The browser for a remote VM's screen window (remote-screen.ps1 -Viewer browser): Chrome, else Edge; $null if neither
function Get-ScreenBrowserPath {
    foreach ($p in @("$env:ProgramFiles\Google\Chrome\Application\chrome.exe", "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
            "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe", "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
            "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe")) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    $null
}
# This PC's planner (the farm's port in the machine file, else 18766), straight on 127.0.0.1
function Get-PlannerUrl {
    $port = 18766
    try { $m = Get-MachineSettings; if ($m.port) { $port = [int]$m.port } } catch { }
    "http://127.0.0.1:$port"
}
function Get-HostsFile { $HostsFile }
function Get-RemoteScreenPort([string]$Vm) {
    if ($Vm -match 'vm(\d{1,2})$') { 5900 + [int]$Matches[1] } else { 5999 }
}
# The remote-screen.ps1 process showing this VM, if one runs
function Get-RemoteScreenProcess([string]$Vm) {
    @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object {
        $_.CommandLine -match 'remote-screen\.ps1' -and $_.CommandLine -match ('-Vm\s+"?' + [regex]::Escape($Vm) + '"?(\s|$)') })
}
# A remote VM's screen on its OWN host's display, for the person at that host (user, 2026-12-12: each planner user
# has a home workstation; Play by hand opens the screen there). macOS: Screen Sharing on the VM's VNC (Lima forwards
# it to the host's 127.0.0.1:5901 only). The password goes to osascript on stdin, never on a command line.
$HostVncPort = 5901
function Show-ScreenOnHost([string]$Vm) {
    $h = Get-VmHost $Vm
    if (-not $h) { throw "$Vm is not a remote VM" }
    $pw = Get-VncPassword $Vm
    if ($pw -notmatch '^[A-Za-z0-9]+$') { throw "$Vm's VNC password has characters a vnc:// link can't carry" }
    Invoke-HostCommand $h 'osascript -' -InputText "open location `"vnc://:$pw@127.0.0.1:$HostVncPort`"" -TimeoutSec 30 | Out-Null
    $pw = $null
}
# Its screen on its host closed (Screen Sharing quit). $true if it was open.
function Close-ScreenOnHost([string]$Vm) {
    $h = Get-VmHost $Vm
    if (-not $h) { throw "$Vm is not a remote VM" }
    $open = "$(Invoke-HostCommand $h 'pgrep -f Screen.Sharing.app/Contents/MacOS' -TimeoutSec 30 -AllowFail)".Trim()
    if (-not $open) { return $false }
    Invoke-HostCommand $h 'osascript -' -InputText 'tell application "Screen Sharing" to quit' -TimeoutSec 30 -AllowFail | Out-Null
    $true
}

# A VirtualBox (this PC's) Linux VM's screen for the planner page ("Play on this phone", user 2026-12-13): x11vnc
# of its desktop in the VM (vm\linux\guest-linux-vnc.sh, port 5901, the host only, password wizard-eyes/vnc/<vm>)
# and a NAT port forward "we-vnc" from this PC's 127.0.0.1:<Get-LocalVncPort> to it. The planner finds the port
# in the VM's forwards (planner/vnc.py local_port). Re-runnable, quick once in place. Inside Use-VmPassword; the
# VM running and logged in. Returns the port.
$LocalVncRule = 'we-vnc'
function Get-LocalVncPort([string]$Vm) {
    # (15900 + the VM's number: never one of remote-screen.ps1's 59<NN>)
    if ($Vm -match 'vm(\d{1,3})$') { 15900 + [int]$Matches[1] } else { 16900 + ([Math]::Abs($Vm.GetHashCode()) % 99) }
}
function Enable-GuestVnc([string]$Vm) {
    if (Test-RemoteVm $Vm) { throw "$Vm is a remote VM (its VNC desktop is guest-lima-desktop.sh's)" }
    if (-not (Test-LinuxVm $Vm)) { throw "$Vm is a Windows VM: its screen can only be played in its window" }
    $script = Copy-LinuxScript $Vm 'guest-linux-vnc.sh'
    $in = "$(Get-GuestDrop $Vm)/vnc-in.txt"
    Set-GuestText $Vm $in (Get-VncPassword $Vm)
    $out = (Invoke-Guest $Vm "bash '$script' '$in' $(Get-GuestGateway $Vm); rm -f '$in'" 300 -AllowFail) -join ' '
    if ($out -notmatch 'VNC-OK') { throw "${Vm}'s VNC desktop did not start: $(($out -replace '.*VNC-FAILED: ', '').Trim())" }
    $port = Get-LocalVncPort $Vm
    $want = "$LocalVncRule,tcp,127.0.0.1,$port,,5901"
    $have = (Get-VmInfo $Vm).GetEnumerator() | Where-Object { $_.Key -like 'Forwarding*' -and $_.Value -like "$LocalVncRule,*" } |
        ForEach-Object { $_.Value } | Select-Object -First 1
    if ($have -ne $want) {
        if ($have) { Invoke-VBox @('controlvm', $Vm, 'natpf1', 'delete', $LocalVncRule) -AllowFail | Out-Null }
        Invoke-VBox @('controlvm', $Vm, 'natpf1', $want) | Out-Null
    }
    $port
}

# Closes a remote VM's screen on this PC (the viewer; the script then closes its tunnel). $true if one was open.
function Close-RemoteScreen([string]$Vm) {
    $p = Get-RemoteScreenProcess $Vm
    if (-not $p) { return $false }
    foreach ($s in $p) {
        Get-CimInstance Win32_Process -Filter "ParentProcessId=$($s.ProcessId)" | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    }
    Start-Sleep 2
    foreach ($s in $p) { Stop-Process -Id $s.ProcessId -Force -ErrorAction SilentlyContinue }
    $true
}

# --- Linux VMs (user, 2026-12-02: the VM type is chosen per bot) -------------------------------------
# A VM's type is kept on the VM itself (extradata wizard-eyes/vm-type = linux; none = windows), so every
# guest call below can tell. Linux VMs: Debian 13 + Xfce (X11), the person's user with sudo without a
# password, guest control through bash; vm\new-linux-vm.ps1 builds them, vm\linux\*.sh run inside.
# (A remote VM's type is in the hosts register; Lima VMs are all Linux.)
$VmTypeKey = 'wizard-eyes/vm-type'
$script:LinuxVms = @{}

function Get-VmType([string]$Vm) {
    if ($script:LinuxVms[$Vm]) { return 'linux' }
    $remote = Get-RemoteVmEntry $Vm
    if ($remote) {
        $t = if ($remote.type) { "$($remote.type)" } else { 'linux' }
        if ($t -eq 'linux') { $script:LinuxVms[$Vm] = $true }
        return $t
    }
    if ((Invoke-VBox @('getextradata', $Vm, $VmTypeKey) -AllowFail) -match 'Value: linux') { $script:LinuxVms[$Vm] = $true; return 'linux' }
    'windows'
}
function Set-VmType([string]$Vm, [string]$Type) {
    if ($Type -eq 'linux') { Invoke-VBox @('setextradata', $Vm, $VmTypeKey, 'linux') | Out-Null; $script:LinuxVms[$Vm] = $true }
    else { Invoke-VBox @('setextradata', $Vm, $VmTypeKey) | Out-Null; $script:LinuxVms.Remove($Vm) }
}
function Test-LinuxVm([string]$Vm) { (Get-VmType $Vm) -eq 'linux' }

# The folder in the VM that the host copies files to (Windows: C:\wizard-eyes-provision; Linux: in the user's
# home, mode 700: it holds a VPN config for a moment)
function Get-GuestDrop([string]$Vm) {
    if (Test-LinuxVm $Vm) { "/home/$(Get-GuestUser $Vm)/.wizard-eyes-provision" } else { $GuestDrop }
}

# A script of vm\linux into the VM's drop folder, with LF line ends (git may have made them CRLF); its path there
function Copy-LinuxScript([string]$Vm, [string]$Name) {
    $drop = Get-GuestDrop $Vm
    $tmp = Join-Path $env:TEMP "botfarm-$PID-$Name"
    $text = (Get-Content (Join-Path $PSScriptRoot "..\vm\linux\$Name") -Raw) -replace "`r`n", "`n"
    [IO.File]::WriteAllText($tmp, $text, (New-Object Text.UTF8Encoding($false)))
    Invoke-Guest $Vm "install -d -m 700 '$drop'" 60 | Out-Null
    try { Copy-ToGuest $Vm $tmp "$drop/$Name" } finally { Remove-Item $tmp -ErrorAction SilentlyContinue }
    "$drop/$Name"
}

# The engine and the farm's repo into a Linux VM at the chosen commits (git bundles from this PC: the VM needs no
# GitHub login), the read-only R2 config, then the engine's Linux setup (vm\linux\guest-linux-provision.sh).
# Local (VirtualBox) or remote (Lima) VMs alike. Returns the code put in ({engine, farm}). Inside Use-VmPassword.
function Invoke-LinuxProvision([string]$Vm, $Fm, [string]$EngineRef, [string]$FarmRef, [scriptblock]$Say = { param($t) Write-Host $t }) {
    $drop = Get-GuestDrop $Vm
    $stage = Join-Path $env:TEMP "botfarm-vm-$PID"
    New-Item -ItemType Directory -Force $stage | Out-Null
    $remotes = [ordered]@{}
    $code = Get-FarmCode $Fm $EngineRef $FarmRef
    foreach ($r in @(@{ Dir = $Fm.Engine; Code = $code.engine }, @{ Dir = $Fm.Repo; Code = $code.farm })) {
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
    # (read-only R2 access only: the engine's file, else the stored credential)
    $ro = Get-R2ReadConfig $Fm.Engine
    if ($ro) { Write-Utf8 (Join-Path $stage 'assets.local.json') ($ro | ConvertTo-Json -Depth 5) }
    else { & $Say "no R2 config (none in $($Fm.Engine)\config, none stored as wizard-eyes/r2): none goes in" }
    $script = Copy-LinuxScript $Vm 'guest-linux-provision.sh'
    foreach ($f in Get-ChildItem $stage) { Copy-ToGuest $Vm $f.FullName "$drop/$($f.Name)" }
    Remove-Item $stage -Recurse -Force
    $out = (Invoke-Guest $Vm "bash '$script' '$drop'" 2400) -join "`n"
    $out.Trim() -split "`n" | Where-Object { $_ -notmatch 'PROVISION-OK' } | ForEach-Object { & $Say $_ }
    if ($out -notmatch 'PROVISION-OK') { throw "provisioning failed in $Vm" }
    $code
}

# Run code in the VM as its user; returns its output lines. Windows: PowerShell; Linux: bash (stderr joins
# stdout), and -Root runs it with sudo (no password: guest-linux-setup.sh). Call inside Use-VmPassword.
function Invoke-Guest([string]$Vm, [string]$Code, [int]$TimeoutSec = 90, [switch]$AllowFail, [switch]$Root) {
    $h = Get-VmHost $Vm
    if ($h) {
        # remote (Lima): the code goes to bash on stdin, never on a command line; as one { } group, which bash reads
        # whole before it runs any of it, so nothing in it can eat the rest of the script as its input
        $user = Get-GuestUser $Vm
        $sh = if ($Root) { @('sudo', '-n', 'bash', '-s') } else { @('bash', '-s') }
        $text = "{`nexec 2>&1`n" + ($Code -replace "`r`n", "`n") + "`n} < /dev/null`n"
        $out = Invoke-Lima $h (@('shell', '--workdir', "/home/$user", $Vm) + $sh) $text ($TimeoutSec + 30) -AllowFail:$AllowFail
        return ($out -split "`r?`n")
    }
    if (Test-LinuxVm $Vm) {
        $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes("exec 2>&1`n" + ($Code -replace "`r`n", "`n")))
        # (Linux guests: the words after -- are argv[1..]; the exe is argv[0])
        $run = @('-c', "eval `"`$(printf %s $b64 | base64 -d)`"")
        if ($Root) { $run = @('-n', '/bin/bash') + $run }
        $out = Invoke-VBox (@('guestcontrol', $Vm, 'run', '--username', (Get-GuestUser $Vm), '--passwordfile', (Get-VmPasswordFile),
            '--exe', $(if ($Root) { '/usr/bin/sudo' } else { '/bin/bash' }), '--wait-stdout', '--wait-stderr',
            "--timeout=$($TimeoutSec * 1000)", '--') + $run) -TimeoutSec ($TimeoutSec + 30) -AllowFail:$AllowFail
        return ($out -split "`r?`n")
    }
    if ($Root) { throw 'Invoke-Guest -Root is for Linux VMs (Windows: Invoke-GuestElevated)' }
    $Code = '$ProgressPreference = "SilentlyContinue"; ' + $Code
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Code))
    $out = Invoke-VBox @('guestcontrol', $Vm, 'run', '--username', (Get-GuestUser $Vm), '--passwordfile', (Get-VmPasswordFile),
        '--exe', 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe', '--wait-stdout', '--wait-stderr',
        "--timeout=$($TimeoutSec * 1000)", '--', 'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-EncodedCommand', $enc) -TimeoutSec ($TimeoutSec + 30) -AllowFail:$AllowFail
    $out -split "`r?`n" | Where-Object { $_ -notmatch 'CLIXML|<Objs' }
}

# $Target: the full path of the file in the VM
function Copy-ToGuest([string]$Vm, [string]$Source, [string]$Target) {
    if (Test-RemoteVm $Vm) {
        # (remote: base64 in the script on stdin; a target ending in / is a folder, as for VirtualBox)
        if ($Target.EndsWith('/')) { $Target += Split-Path $Source -Leaf }
        $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path $Source).Path), 'InsertLineBreaks')
        $q = "'" + ($Target -replace "'", "'\''") + "'"
        $out = (Invoke-Guest $Vm ("base64 -d > $q <<'WIZARD_EYES_FILE'`n" + $b64 + "`nWIZARD_EYES_FILE`necho COPIED") 600) -join ' '
        $b64 = $null
        if ($out -notmatch 'COPIED') { throw "copy of $(Split-Path $Source -Leaf) to $Vm failed: $out" }
        return
    }
    Invoke-VBox @('guestcontrol', $Vm, 'copyto', '--username', (Get-GuestUser $Vm), '--passwordfile', (Get-VmPasswordFile),
        '--target-directory', $Target, $Source) -TimeoutSec 600 | Out-Null
}

function Copy-FromGuest([string]$Vm, [string]$Source, [string]$TargetDir) {
    if (Test-RemoteVm $Vm) {
        $q = "'" + ($Source -replace "'", "'\''") + "'"
        $lines = @(Invoke-Guest $Vm "base64 -w0 $q && echo && echo COPIED" 600)
        if (($lines -join ' ') -notmatch 'COPIED') { throw "copy of $Source from $Vm failed: $($lines -join ' ')" }
        $b64 = ($lines | Where-Object { $_ -and $_ -ne 'COPIED' }) -join ''
        New-Item -ItemType Directory -Force $TargetDir | Out-Null
        [IO.File]::WriteAllBytes((Join-Path $TargetDir (Split-Path $Source -Leaf)), [Convert]::FromBase64String($b64))
        return
    }
    Invoke-VBox @('guestcontrol', $Vm, 'copyfrom', '--username', (Get-GuestUser $Vm), '--passwordfile', (Get-VmPasswordFile),
        # (a folder that exists needs its trailing \, else VBoxManage refuses it)
        '--target-directory', ($TargetDir.TrimEnd('\') + '\'), $Source) -TimeoutSec 600 | Out-Null
}

# Text into a file in the VM (through a temp file on the host)
function Set-GuestText([string]$Vm, [string]$Target, [string]$Text) {
    $tmp = Join-Path $env:TEMP ("botfarm-$PID-" + (Split-Path $Target -Leaf))
    [IO.File]::WriteAllText($tmp, $Text, [Text.Encoding]::ASCII)
    try { Copy-ToGuest $Vm $tmp $Target } finally { Remove-Item $tmp -ErrorAction SilentlyContinue }
}

# --- admin work in a VM, with no one at it ----------------------------------------------------------
# Guest control runs as the bot user without admin rights (UAC). Admin work is started with RunAs from
# the VM's desktop session. With the consent prompt off (ConsentPromptBehaviorAdmin=0: new VMs get it in
# the install's post-install command, older ones from Enable-GuestSilentAdmin) that is silent. Otherwise
# the prompt appears on the VM's secure desktop and the host answers it: VirtualBox's keyboard is virtual
# hardware, so its Alt+Y reaches the secure desktop (a program in the VM, or on motherbear for its own
# prompts, can't). Tested on VM4, 2026-11-27: the prompt opens with "No" focused, Alt+Y picks "Yes".
$UacPolicy = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System'

# Alt+Y as key presses (PS/2 set 1 scancodes: Alt down, Y down, Y up, Alt up)
function Send-VmAltY([string]$Vm) {
    Invoke-VBox @('controlvm', $Vm, 'keyboardputscancode', '38', '15', '95', 'b8') | Out-Null
}

# Runs PowerShell elevated in the VM, as the bot user on its desktop, and waits. Give a script already in
# the VM (-Script, with -ArgText) or -Code. Answers a consent prompt with Alt+Y (at most twice); throws if
# a prompt stays, or nothing finishes in time. Returns the run's output. Call inside Use-VmPassword.
function Invoke-GuestElevated([string]$Vm, [string]$Script, [string]$ArgText = '', [string]$Code, [int]$TimeoutSec = 600) {
    $tag = "elevated-$PID-$(Get-Random)"
    $log = "$GuestDrop\$tag.log"; $done = "$GuestDrop\$tag.done"
    $work = if ($Script) { "& '$Script' $ArgText" } else { $Code }
    $inner = "`$ProgressPreference = 'SilentlyContinue'; try { & { $work } *>&1 | Out-File '$log' -Encoding utf8; 'ok' | Set-Content '$done' } " +
        "catch { ('FAILED: ' + `$_.Exception.Message) | Add-Content '$log'; 'failed' | Set-Content '$done' }"
    $encInner = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($inner))
    $launch = "Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -ArgumentList '-NoProfile -ExecutionPolicy Bypass -EncodedCommand $encInner'"
    $encLaunch = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($launch))
    Invoke-Guest $Vm "New-Item -ItemType Directory -Force '$GuestDrop' | Out-Null" 60 | Out-Null
    # "start", not "run": RunAs waits for the prompt's answer, and the answer comes from out here
    Invoke-VBox @('guestcontrol', $Vm, 'start', '--username', (Get-GuestUser $Vm), '--passwordfile', (Get-VmPasswordFile),
        '--exe', 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe', '--',
        'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $encLaunch) | Out-Null
    $pressed = 0; $seen = 0
    $end = (Get-Date).AddSeconds($TimeoutSec)
    while ($true) {
        Start-Sleep 2
        $st = (Invoke-Guest $Vm "'DONE=' + (Get-Content '$done' -EA 0) + ' CONSENT=' + @(Get-Process consent -EA 0).Count" 60 -AllowFail) -join ' '
        if ($st -match 'DONE=(ok|failed)') { $result = $Matches[1]; break }
        if ($st -match 'CONSENT=[1-9]') {
            # (give the prompt a moment to draw; it ignores keys before that)
            if (++$seen -ge 2) {
                if ($pressed -ge 2) { throw "an admin prompt in $Vm is still open after Alt+Y twice" }
                Send-VmAltY $Vm; $pressed++; $seen = 0
                Write-Host "        answered an admin prompt in $Vm (Alt+Y)"
            }
        }
        if ((Get-Date) -gt $end) { throw "admin work in $Vm did not finish in ${TimeoutSec}s" }
    }
    $out = Invoke-Guest $Vm "Get-Content '$log' -EA 0; Remove-Item '$log', '$done' -Force -EA 0" 60 -AllowFail
    if ($result -ne 'ok') { throw "admin work in $Vm failed: $(($out | Where-Object { $_ -match 'FAILED' }) -join ' ')" }
    $out
}

# Turns the consent prompt off in the VM, so later admin work is silent (one Alt+Y if it was on).
# Returns 'already' or 'done'. Call inside Use-VmPassword.
function Enable-GuestSilentAdmin([string]$Vm) {
    $get = "'CPBA=' + (Get-ItemProperty '$UacPolicy' -EA 0).ConsentPromptBehaviorAdmin"
    if (((Invoke-Guest $Vm $get 60) -join ' ') -match 'CPBA=0\b') { return 'already' }
    Invoke-GuestElevated $Vm -Code "Set-ItemProperty '$UacPolicy' ConsentPromptBehaviorAdmin 0 -Type DWord" -TimeoutSec 120 | Out-Null
    if (((Invoke-Guest $Vm $get 60) -join ' ') -notmatch 'CPBA=0\b') { throw "the consent prompt in $Vm is still on" }
    'done'
}

# The role's scheduled task in its VM: runs <role>.vbs on the desktop, no time
# limit, on battery too. Created when missing; returns its state.
function Install-RoleTask($Farm, $Role) {
    $task = $Role.Task
    $vbs = "$GuestDrop\$($Role.Name).vbs"
    Set-GuestText $Role.Vm $vbs (Get-RoleVbs $Role)
    $code = "if (-not (Get-ScheduledTask '$task' -ErrorAction SilentlyContinue)) { " +
        "`$a = New-ScheduledTaskAction -Execute wscript.exe -Argument '$vbs'; " +
        "`$p = New-ScheduledTaskPrincipal -UserId `"`$env:USERDOMAIN\`$env:USERNAME`" -LogonType Interactive; " +
        '$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew; ' +
        "Register-ScheduledTask '$task' -Action `$a -Principal `$p -Settings `$s | Out-Null; 'created' }; " +
        "'state=' + (Get-ScheduledTask '$task').State"
    Invoke-Guest $Role.Vm $code 60
}

# --- VPN in a VM ------------------------------------------------------------------------------
# farm.json "vpn", on a role or for the whole farm ("vpn": false on a role leaves it out):
#   {"provider": "proton"}  Proton VPN through WireGuard (user, 2026-11-27): one WireGuard config per VM,
#                           made on the Proton account page and stored with botfarm\vpn-config.ps1;
#                           vm\guest-wireguard.ps1 makes it a tunnel service + the firewall lock
#   (ExpressVPN, the provider before, was dropped 2026-11-28: user)
function Get-RoleVpnSetting($Def, $Role) {
    $v = if ($Role.PSObject.Properties['vpn']) { $Role.vpn } else { $Def.vpn }
    if ($v -is [pscustomobject] -and $v.provider) { $v } else { $null }
}

$WgTunnel = 'wizardeyes'
$WgDoneFile = "$GuestDrop\vpn-config.sha256"

# The Credential Manager target holding a VM's WireGuard config
function Get-VpnConfigTarget([string]$Vm) { "wizard-eyes/vpn/$Vm" }

# VPN configs kept after their VM was deleted (vm-delete.ps1 -KeepVpn; user, 2026-12-12: "sometimes we want to
# reuse, sometimes not"), for a new VM to take over (new-lima-vm.ps1 -VpnFrom). The configs themselves stay in
# Credential Manager under the deleted VM's name; this file only lists which: %LOCALAPPDATA%\wizard-eyes\vpn-kept.json
$KeptVpnFile = Join-Path $env:LOCALAPPDATA 'wizard-eyes\vpn-kept.json'
function Get-KeptVpns {
    if (-not (Test-Path $KeptVpnFile)) { return @() }
    @((Get-Content $KeptVpnFile -Raw | ConvertFrom-Json).kept | Where-Object { $_ })
}
function Add-KeptVpn([string]$Vm, [string]$Server) {
    $all = @(Get-KeptVpns | Where-Object { $_.vm -ne $Vm }) + [pscustomobject]@{ vm = $Vm; server = $Server; kept = (Get-Date -Format s) }
    Write-Utf8 $KeptVpnFile (@{ kept = $all } | ConvertTo-Json -Depth 4)
}
function Remove-KeptVpn([string]$Vm) {
    if (-not (Test-Path $KeptVpnFile)) { return }
    Write-Utf8 $KeptVpnFile (@{ kept = @(Get-KeptVpns | Where-Object { $_.vm -ne $Vm }) } | ConvertTo-Json -Depth 4)
}

# The Proton server a WireGuard config is for, by the comment Proton writes in it ("# UK#2", "# CH-UK#1",
# "# US-FREE#12"); $null if it has none
function Get-WireGuardServer([string]$Conf) {
    if ($Conf -match '(?m)^\s*#\s*([A-Z]{2}(?:-[A-Z0-9]+)*#\d+)\b') { $Matches[1] } else { $null }
}

# The VPN as the VM sees it, for a WireGuard tunnel: {state, region, exit_ip, lock}. Inside Use-VmPassword.
function Get-GuestWireGuardStatus([string]$Vm) {
    if (Test-LinuxVm $Vm) {
        $code = "if [ ! -e /etc/wireguard/$WgTunnel.conf ]; then echo WG=none; exit 0; fi`n" +
            "st=`$(systemctl is-active wg-quick@$WgTunnel); ip=''`n" +
            "if [ `"`$st`" = active ]; then ip=`$(curl -s -m 8 https://api.ipify.org | tr -dc '0-9a-f.:'); fi`n" +
            "lock=false; nft list chain inet wizardeyes_lock output 2>/dev/null | grep -q 'policy drop' && lock=true`n" +
            "echo `"WG={\`"state\`":\`"`$st\`",\`"exit_ip\`":\`"`$ip\`",\`"lock\`":`$lock}`""
        $line = @(Invoke-Guest $Vm $code 60 -AllowFail -Root | Where-Object { $_ -like 'WG=*' })[0]
        if (-not $line -or $line -eq 'WG=none') { return $null }
        $o = $line.Substring(3) | ConvertFrom-Json
        $state = if ($o.state -eq 'active' -and $o.exit_ip) { 'Connected' } elseif ($o.state -eq 'active') { 'Connecting' } else { 'Disconnected' }
        return [pscustomobject]@{ state = $state; region = 'proton'; exit_ip = $o.exit_ip; lock = $o.lock; provider = 'proton' }
    }
    $code ="`$s = Get-Service 'WireGuardTunnel`$$WgTunnel' -EA 0; if (-not `$s) { 'WG=none' } else { " +
        "`$ip = ''; if (`$s.Status -eq 'Running') { try { `$ip = (Invoke-RestMethod https://api.ipify.org -TimeoutSec 8).ToString().Trim() } catch { } }; " +
        "`$lock = @(Get-NetFirewallProfile | ? { `$_.DefaultOutboundAction -ne 'Block' }).Count -eq 0; " +
        "'WG=' + (@{ state = [string]`$s.Status; exit_ip = `$ip; lock = `$lock } | ConvertTo-Json -Compress) }"
    $line = @(Invoke-Guest $Vm $code 60 -AllowFail | Where-Object { $_ -like 'WG=*' })[0]
    if (-not $line -or $line -eq 'WG=none') { return $null }
    $o = $line.Substring(3) | ConvertFrom-Json
    $state = if ($o.state -eq 'Running' -and $o.exit_ip) { 'Connected' } elseif ($o.state -eq 'Running') { 'Connecting' } else { 'Disconnected' }
    [pscustomobject]@{ state = $state; region = 'proton'; exit_ip = $o.exit_ip; lock = $o.lock; provider = 'proton' }
}

# The tunnel up in the VM, from its config in Credential Manager (put in again only when it changed),
# and connected with an exit address that isn't the ISP's. Throws if not. Inside Use-VmPassword.
function Start-GuestWireGuard($Role, [scriptblock]$Say) {
    $vm = $Role.Vm
    $conf = Get-StoredSecret (Get-VpnConfigTarget $vm)
    if (-not $conf) {
        throw ("no WireGuard config for $vm in Credential Manager ($(Get-VpnConfigTarget $vm)): make one on " +
            "account.protonvpn.com > Downloads > WireGuard configuration, then in your own terminal: " +
            "botfarm\vpn-config.ps1 -Vm $vm -Path <the .conf file>")
    }
    $linux = Test-LinuxVm $vm
    # (Linux: the script's own text counts too, so a fixed script is put in again: the MTU, 2026-12-04)
    $what = if ($linux) { $conf + (Get-Content (Join-Path $PSScriptRoot '..\vm\linux\guest-linux-wireguard.sh') -Raw) } else { $conf }
    $hash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($what))) -replace '-'
    $what = $null
    $doneFile = if ($linux) { "$(Get-GuestDrop $vm)/vpn-config.sha256" } else { $WgDoneFile }
    $done = if ($linux) { ((Invoke-Guest $vm "cat '$doneFile' 2>/dev/null" 60 -AllowFail) -join '').Trim() }
            else { ((Invoke-Guest $vm "Get-Content '$WgDoneFile' -EA 0" 60 -AllowFail) -join '').Trim() }
    $st = Get-GuestWireGuardStatus $vm
    # a config other than the one in place (changed on the setup page, 2026-12-10) on a tunnel that is up:
    # switching drops the connection, so the bot, the game client and the launcher are closed first, as for
    # any deliberate VPN disconnect (user's rule, 2026-11-26)
    if ($done -and $done -ne $hash -and $st -and $st.state -ne 'Disconnected') {
        & $Say "the VPN config for $vm has changed: switching to it"
        Stop-GuestVpn $null $Role $Say
        $st = Get-GuestWireGuardStatus $vm
    }
    # (put in again also when the tunnel service is stopped: Stop-GuestVpn, or it failed)
    if ($linux -and ($done -ne $hash -or -not $st -or -not $st.lock -or $st.state -eq 'Disconnected')) {
        & $Say "putting the WireGuard tunnel + nftables lock in $vm"
        $script = Copy-LinuxScript $vm 'guest-linux-wireguard.sh'
        $in = "$(Get-GuestDrop $vm)/wg-in.conf"
        Set-GuestText $vm $in ($conf -replace "`r`n", "`n")
        $conf = $null
        $out = (Invoke-Guest $vm "bash '$script' '$in' $WgTunnel $(Get-GuestGateway $vm); rm -f '$in'" 180 -Root) -join ' '
        if ($out -notmatch 'WG-OK') { throw "the WireGuard tunnel did not come up in ${vm}: $(($out -replace '.*WG-FAILED: ', '').Trim())" }
        Set-GuestText $vm $doneFile $hash
    }
    elseif (-not $linux -and ($done -ne $hash -or -not $st -or -not $st.lock -or $st.state -eq 'Disconnected')) {
        & $Say "putting the WireGuard tunnel + firewall lock in $vm"
        Copy-ToGuest $vm (Join-Path $PSScriptRoot '..\vm\guest-wireguard.ps1') "$GuestDrop\guest-wireguard.ps1"
        # (the config is in the VM's drop folder only until the elevated script moves it)
        Set-GuestText $vm "$GuestDrop\wg-in.conf" $conf
        $conf = $null
        $out = (Invoke-GuestElevated $vm -Script "$GuestDrop\guest-wireguard.ps1" -ArgText "-ConfFile $GuestDrop\wg-in.conf -Tunnel $WgTunnel" -TimeoutSec 180) -join ' '
        Invoke-Guest $vm "Remove-Item '$GuestDrop\wg-in.conf' -Force -EA 0" 60 -AllowFail | Out-Null
        if ($out -notmatch 'WG-OK') { throw "the WireGuard tunnel did not come up in ${vm}: $(($out -replace '.*WG-FAILED: ', '').Trim())" }
        Set-GuestText $vm $WgDoneFile $hash
    }
    $isp = try { (Invoke-RestMethod https://api.ipify.org -TimeoutSec 10).ToString().Trim() } catch { '' }
    # (a remote VM: its own host's address is the one that must not show)
    $h = Get-VmHost $vm
    $hostIp = if ($h) { Get-HostPublicIp $h } else { '' }
    $end = (Get-Date).AddSeconds(60)
    while ($true) {
        $st = Get-GuestWireGuardStatus $vm
        if ($st -and $st.state -eq 'Connected') {
            if ($isp -and $st.exit_ip -eq $isp) { throw "the VPN in $vm is up but the exit address is motherbear's ($isp)" }
            if ($hostIp -and $st.exit_ip -eq $hostIp) { throw "the VPN in $vm is up but the exit address is $($h.Name)'s ($hostIp)" }
            if (-not $st.lock) { throw "the VPN in $vm is up but the firewall lock is off" }
            return $st
        }
        if ((Get-Date) -gt $end) { throw "the VPN in $vm did not connect within a minute (last: $(($st | ConvertTo-Json -Compress)))" }
        Start-Sleep 5
    }
}

# The VM's VPN (its WireGuard tunnel), or $null if it has none. Call inside Use-VmPassword.
function Get-GuestVpnStatus([string]$Vm) { Get-GuestWireGuardStatus $Vm }

# Sets the VPN up in the VM and waits until it's connected with an exit address that isn't this PC's.
# Throws if not: a bot must not start without it. Call inside Use-VmPassword.
function Start-GuestVpn($Farm, $Role, [scriptblock]$Say = { param($t) Write-Host $t }) {
    $v = $Role.Vpn
    if (-not $v) { return $null }
    if ($v.provider -ne 'proton') { throw "VPN provider '$($v.provider)' is not supported (proton; ExpressVPN was dropped 2026-11-28)" }
    Start-GuestWireGuard $Role $Say
}

# Takes a VM's VPN down on purpose: the bot, the RuneLite client and the Jagex Launcher are closed
# first (user's rule, 2026-11-26), then the tunnel is stopped. The firewall lock stays on, so the VM
# then has no internet at all (tested on vm5, 2026-11-28). Call inside Use-VmPassword.
function Stop-GuestVpn($Farm, $Role, [scriptblock]$Say = { param($t) Write-Host $t }) {
    $vm = $Role.Vm
    $leaf = if ($Role.Script) { [regex]::Escape((Split-Path $Role.Script -Leaf)) } else { 'a^' }
    if (Test-LinuxVm $vm) {
        # (no bot scripts run on Linux yet; RuneLite runs on Java from Bolt's flatpak)
        & $Say "closing the game client and the Bolt launcher in $vm"
        $left = (Invoke-Guest $vm ("pkill -f -i 'runelite' ; pkill -f 'com.adamcake.Bolt' ; " +
            "for i in `$(seq 15); do n=`$(pgrep -f -i -c 'runelite|com.adamcake.Bolt'); [ `"`$n`" = 0 ] && break; sleep 1; done; echo LEFT`$n") 90 -AllowFail) -join ' '
        if ($left -notmatch 'LEFT0\s*$') { throw "the game client or launcher is still running in $vm ($left): not stopping the VPN" }
        & $Say "stopping the WireGuard tunnel"
        $out = (Invoke-Guest $vm "systemctl stop wg-quick@$WgTunnel; echo STATE `$(systemctl is-active wg-quick@$WgTunnel)" 120 -Root -AllowFail) -join ' '
        if ($out -notmatch 'STATE (inactive|failed)\s*$') { throw "the tunnel in $vm did not stop ($out)" }
        return
    }
    & $Say "closing the bot, the game client and the Jagex Launcher in $vm"
    $left = (Invoke-Guest $vm ("Stop-ScheduledTask '$($Role.Task)' -EA 0; " +
        "Get-CimInstance Win32_Process | ? { (`$_.Name -match '^python' -and `$_.CommandLine -match '$leaf') -or `$_.Name -match '^(RuneLite|JagexLauncher|Jagex Launcher)' -or (`$_.Name -match '^javaw?\.exe`$' -and `$_.CommandLine -match 'RuneLite|runelite') } | % { Stop-Process -Id `$_.ProcessId -Force -EA 0 }; " +
        "for (`$i = 0; `$i -lt 15; `$i++) { `$n = @(Get-CimInstance Win32_Process | ? { `$_.Name -match '^(RuneLite|JagexLauncher|Jagex Launcher)' -or (`$_.Name -match '^javaw?\.exe`$' -and `$_.CommandLine -match 'RuneLite|runelite') }).Count; if (-not `$n) { break }; Start-Sleep 1 }; " +
        "'LEFT' + `$n") 90) -join ' '
    if ($left -notmatch 'LEFT0\s*$') { throw "the game client or launcher is still running in $vm ($left): not stopping the VPN" }
    & $Say "stopping the WireGuard tunnel"
    $out = (Invoke-GuestElevated $vm -Code "Stop-Service 'WireGuardTunnel`$$WgTunnel' -Force -EA 0; 'STATE ' + (Get-Service 'WireGuardTunnel`$$WgTunnel' -EA 0).Status" -TimeoutSec 120) -join ' '
    if ($out -notmatch 'STATE (Stopped)?\s*$') { throw "the tunnel in $vm did not stop ($out)" }
}

# --- machine names (user, 2026-11-26): random, unique, with the ring of "motherbear" ------------
# A kin word / title + an animal, made once per machine and kept in
# %LOCALAPPDATA%\wizard-eyes\machine-names.json (key -> name). The key is the VM's VirtualBox name.
$MachineNameFirst = 'mother', 'father', 'sister', 'brother', 'auntie', 'uncle', 'cousin', 'granny', 'captain', 'duchess', 'baron', 'bishop', 'widow', 'hermit', 'pilgrim', 'abbot', 'squire', 'marshal', 'dowager', 'deacon'
$MachineNameSecond = 'bear', 'fox', 'wolf', 'otter', 'badger', 'heron', 'stoat', 'hare', 'owl', 'moth', 'newt', 'crow', 'stag', 'lynx', 'wren', 'mole', 'finch', 'vole', 'toad', 'swan'
$MachineNamesFile = Join-Path $env:LOCALAPPDATA 'wizard-eyes\machine-names.json'

function Get-MachineNames {
    if (Test-Path $MachineNamesFile) { Get-Content $MachineNamesFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
}

# The machine's name; made (and kept) the first time it's asked for. Never the same as another's.
function Get-MachineName([string]$Key, [string[]]$Taken = @('motherbear')) {
    $all = Get-MachineNames
    if ($all.PSObject.Properties[$Key]) { return $all.$Key }
    $used = @(@($all.PSObject.Properties.Value) + $Taken | Where-Object { $_ })
    # no first or second word repeated either, while there are words left (they should look different)
    $firsts = @($MachineNameFirst | Where-Object { $f = $_; -not ($used | Where-Object { $_.StartsWith($f) }) })
    $seconds = @($MachineNameSecond | Where-Object { $x = $_; -not ($used | Where-Object { $_.EndsWith($x) }) })
    if (-not $firsts) { $firsts = $MachineNameFirst }
    if (-not $seconds) { $seconds = $MachineNameSecond }
    do {
        $name = (Get-Random -InputObject $firsts) + (Get-Random -InputObject $seconds)
    } while ($used -contains $name)
    $all | Add-Member -NotePropertyName $Key -NotePropertyValue $name -Force
    New-Item -ItemType Directory -Force (Split-Path $MachineNamesFile) | Out-Null
    Write-Utf8 $MachineNamesFile ($all | ConvertTo-Json)
    $name
}

# --- the VMs' Windows users (user, 2026-11-27): a human name each, never the same twice -----------------
# A new VM is installed with a user of its own, made once and kept in %LOCALAPPDATA%\wizard-eyes\vm-users.json
# (VM name -> user, full name). VMs not in it (built before 2026-11-27) have 'bot'; they are not renamed.
# A linked clone has its source's user (to do: a sysprep'd template, so each clone makes its own).
$PersonFirst = 'dave', 'alan', 'rose', 'petunia', 'gordon', 'maureen', 'keith', 'brenda', 'colin', 'sheila', 'trevor',
    'pauline', 'derek', 'janet', 'nigel', 'beryl', 'clive', 'doris', 'graham', 'hazel', 'barry', 'marion', 'dennis',
    'joyce', 'malcolm', 'glenda', 'stanley', 'irene', 'roger', 'valerie'
$PersonLast = 'Hollis', 'Pryce', 'Atkins', 'Marsh', 'Fenwick', 'Doyle', 'Harker', 'Lomax', 'Briggs', 'Cotton', 'Whitlock',
    'Pennington', 'Sutcliffe', 'Rowe', 'Gill', 'Haines', 'Kemp', 'Ashworth', 'Barlow', 'Tate'
$LegacyGuestUser = 'bot'
$VmUsersFile = Join-Path $env:LOCALAPPDATA 'wizard-eyes\vm-users.json'

function Get-VmUsers {
    if (Test-Path $VmUsersFile) { Get-Content $VmUsersFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
}

function Save-VmUsers($All) {
    New-Item -ItemType Directory -Force (Split-Path $VmUsersFile) | Out-Null
    Write-Utf8 $VmUsersFile ($All | ConvertTo-Json)
}

# Records the VM's person ({user, full})
function Set-VmPerson([string]$Vm, $Person) {
    $all = Get-VmUsers
    $all | Add-Member -NotePropertyName $Vm -NotePropertyValue $Person -Force
    Save-VmUsers $all
}

# The VM's person ({user, full}); made (and kept) the first time it's asked for. -Name picks the
# first name (else a random unused one).
function Get-VmPerson([string]$Vm, [string]$Name) {
    $all = Get-VmUsers
    if ($all.$Vm -and $all.$Vm.user) { return $all.$Vm }
    $used = @($all.PSObject.Properties.Value | ForEach-Object { $_.user }) + $LegacyGuestUser
    $lasts = @($all.PSObject.Properties.Value | ForEach-Object { ("$($_.full)" -split ' ')[-1] })
    if (-not $Name) {
        $left = @($PersonFirst | Where-Object { $used -notcontains $_ })
        if (-not $left) { throw 'no first names left in $PersonFirst (lib\BotFarm.psm1): add some' }
        $Name = Get-Random -InputObject $left
    }
    $Name = $Name.ToLower()
    if ($Name -notmatch '^[a-z]{3,15}$') { throw "user names are 3-15 letters: '$Name'" }
    if ($used -contains $Name) { throw "$Name is another VM's user already" }
    $left = @($PersonLast | Where-Object { $lasts -notcontains $_ })
    if (-not $left) { $left = $PersonLast }
    $p = [pscustomobject]@{ user = $Name; full = "$((Get-Culture).TextInfo.ToTitleCase($Name)) $(Get-Random -InputObject $left)" }
    Set-VmPerson $Vm $p
    $p
}

# The user guest control logs in as
function Get-GuestUser([string]$Vm) {
    $p = (Get-VmUsers).$Vm
    if ($p -and $p.user) { $p.user } else { $LegacyGuestUser }
}

# The folder holding the repos in the VM (the user's profile)
function Get-GuestRoot([string]$Vm) {
    if (Test-LinuxVm $Vm) { "/home/$(Get-GuestUser $Vm)/wizard-eyes" } else { "C:\Users\$(Get-GuestUser $Vm)\wizard-eyes" }
}

# --- naming a VM's Windows computer (needs admin: done once by a SYSTEM task, registered elevated) ---
# The task (WizardEyesRename, at startup, as SYSTEM) renames the computer from the first line of
# C:\wizard-eyes-provision\name.txt if it is a plain name (letters / digits, 3-15), deletes the file and
# restarts. The task's code lives in the task, not in a folder the bot user can write; the file is data.
$RenameTask = 'WizardEyesRename'
$RenameFile = "$GuestDrop\name.txt"

# Registers the task, elevated. Inside Use-VmPassword.
function Register-GuestRenameTask([string]$Vm) {
    Copy-ToGuest $Vm (Join-Path $PSScriptRoot '..\vm\guest-register-rename-task.ps1') "$GuestDrop\register-rename-task.ps1"
    $out = (Invoke-GuestElevated $Vm -Script "$GuestDrop\register-rename-task.ps1" -TimeoutSec 120) -join ' '
    if ($out -notmatch "registered $RenameTask") { throw "the $RenameTask task did not get registered in $Vm ($out)" }
}

# Gives the VM its machine name: with the task in place it restarts into the new name; without it, the
# task is registered elevated (Invoke-GuestElevated) and renames + restarts at once. Returns 'already' or
# 'restarting' (then Wait-VmLoggedIn). Inside Use-VmPassword.
function Set-GuestMachineName([string]$Vm, [string]$Name) {
    $now = ((Invoke-Guest $Vm '$env:COMPUTERNAME' 60) -join '').Trim()
    if ($now -eq $Name.ToUpper()) { return 'already' }
    Set-GuestText $Vm $RenameFile $Name
    # (a SYSTEM task is hidden from the bot user without admin rights: look for it elevated)
    $has = (Invoke-GuestElevated $Vm -Code "'HAS=' + [bool](Get-ScheduledTask '$RenameTask' -EA 0)" -TimeoutSec 120) -join ' '
    if ($has -notmatch 'HAS=True') { Register-GuestRenameTask $Vm }
    Invoke-Guest $Vm "Restart-Computer -Force" 60 -AllowFail | Out-Null    # (the task renames at startup)
    'restarting'
}

# --- templates: a sysprep'd VM that clones are made from (new-bot-vm.ps1 -Template / -CloneFrom) ---------
# The template has Windows, the lockdown and the machine-wide software (VC++, WireGuard, Jagex Launcher),
# no logins, and is generalized by sysprep. Each linked clone of it gets, at its first start, its own
# machine SID, computer name and Windows user from an answer file on a small CD made here
# (New-CloneAnswerIso), then goes through guest-provision.ps1 like a fresh build.
$TemplateKey = 'wizard-eyes/template'
$InstallerDir = Join-Path $env:LOCALAPPDATA 'wizard-eyes\installers'

function Test-VmTemplate([string]$Vm) {
    if (Test-RemoteVm $Vm) { return $false }
    (Invoke-VBox @('getextradata', $Vm, $TemplateKey) -AllowFail) -match 'Value: sysprep'
}

function Set-VmTemplate([string]$Vm) { Invoke-VBox @('setextradata', $Vm, $TemplateKey, 'sysprep') | Out-Null }

function Clear-VmTemplate([string]$Vm) { Invoke-VBox @('setextradata', $Vm, $TemplateKey) | Out-Null }

# The Linux template (vm\new-linux-vm.ps1 -Template): Debian + Xfce, the setup (guest-linux-setup.sh: sudo,
# auto-login, no updates, Bolt), generalized and powered off; marked wizard-eyes/template = linux. Its name:
# farm.json "templates": {"linux": NAME}, else wizard-eyes-ltpl1 (the farm's "template" is the Windows one).
$DefaultLinuxTemplate = 'wizard-eyes-ltpl1'
function Get-LinuxTemplateName($Farm) {
    if ($Farm.Def.templates -and $Farm.Def.templates.linux) { [string]$Farm.Def.templates.linux } else { $DefaultLinuxTemplate }
}
function Test-LinuxTemplate([string]$Vm) {
    (Invoke-VBox @('getextradata', $Vm, $TemplateKey) -AllowFail) -match 'Value: linux'
}
function Set-LinuxTemplate([string]$Vm) { Invoke-VBox @('setextradata', $Vm, $TemplateKey, 'linux') | Out-Null }

# The Debian netinst ISO for Linux VMs (amd64), kept beside the Windows one: the newest one there, else the
# current release downloaded from cdimage.debian.org and checked against its SHA256SUMS. Its path.
$LinuxIsoDir = Join-Path $env:USERPROFILE 'VirtualBox VMs\iso'
$DebianIsoUrl = 'https://cdimage.debian.org/debian-cd/current/amd64/iso-cd'
function Get-LinuxIso([scriptblock]$Say = { param($t) Write-Host $t }) {
    New-Item -ItemType Directory -Force $LinuxIsoDir | Out-Null
    $have = Get-ChildItem $LinuxIsoDir -Filter 'debian-1*-amd64-netinst.iso' -EA 0 | Sort-Object Name | Select-Object -Last 1
    if ($have) { return $have.FullName }
    $old = $ProgressPreference; $ProgressPreference = 'SilentlyContinue'
    try {
        $sums = (Invoke-WebRequest "$DebianIsoUrl/SHA256SUMS" -UseBasicParsing).Content
        if ($sums -notmatch '(?m)^([0-9a-f]{64})\s+(debian-\d[\d.]*-amd64-netinst\.iso)\s*$') { throw "no netinst ISO listed in $DebianIsoUrl/SHA256SUMS" }
        $sum = $Matches[1]; $file = $Matches[2]
        $part = Join-Path $LinuxIsoDir "$file.part"
        & $Say "downloading $file (about 800 MB)"
        Invoke-WebRequest "$DebianIsoUrl/$file" -OutFile $part -UseBasicParsing
    } finally { $ProgressPreference = $old }
    if ((Get-FileHash $part -Algorithm SHA256).Hash -ne $sum) { Remove-Item $part -Force; throw "$file does not match its SHA256 sum: deleted" }
    $path = Join-Path $LinuxIsoDir $file
    Move-Item $part $path -Force
    $path
}

# An installer kept on motherbear (%LOCALAPPDATA%\wizard-eyes\installers): the newest file matching
# $Pattern; downloaded from $Url when there is none and a URL is known. Throws if neither.
function Get-HostInstaller([string]$Pattern, [string]$Url, [string]$FileName, [string]$Hint) {
    New-Item -ItemType Directory -Force $InstallerDir | Out-Null
    $f = Get-ChildItem $InstallerDir -Filter $Pattern -EA 0 | Sort-Object LastWriteTime | Select-Object -Last 1
    if ($f) { return $f.FullName }
    if (-not $Url) { throw "no installer '$Pattern' in $InstallerDir. $Hint" }
    $path = Join-Path $InstallerDir $FileName
    $old = $ProgressPreference; $ProgressPreference = 'SilentlyContinue'
    try { Invoke-WebRequest $Url -OutFile $path -UseBasicParsing } finally { $ProgressPreference = $old }
    $path
}

# Key presses into the VM (PS/2 set 1 scancodes, make + break)
$VmKeys = @{
    Enter = '1c', '9c'; Space = '39', 'b9'; Tab = '0f', '8f'; ShiftTab = '2a', '0f', '8f', 'aa'
}
function Send-VmKey([string]$Vm, [string]$Key) {
    Invoke-VBox (@('controlvm', $Vm, 'keyboardputscancode') + $VmKeys[$Key]) | Out-Null
}

# A screenshot of the VM's screen into %TEMP% (its path), for error messages
function Save-VmScreenshot([string]$Vm, [string]$Tag) {
    $p = Join-Path $env:TEMP "botfarm-$Vm-$Tag-$(Get-Date -Format HHmmss).png"
    Invoke-VBox @('controlvm', $Vm, 'screenshotpng', $p) -AllowFail | Out-Null
    $p
}

# The Jagex Launcher, installed machine-wide. Its installer (Qt) has no quiet mode that works (it ignores
# /quiet and the Qt-IFW command line, VM3 2026-11-27), so it runs elevated on the VM's desktop and the
# host presses its keys: Enter (Next), Shift+Tab + Space (accept the licence), Enter (Next), Enter
# (Install), then Enter (Finish). The launcher it starts is closed again: no one signs in to a template.
# Returns 'already' or 'installed'. Inside Use-VmPassword.
function Install-GuestJagexLauncher([string]$Vm) {
    $exe = 'C:\Program Files (x86)\Jagex Launcher\JagexLauncher.exe'
    $has = { ((Invoke-Guest $Vm "'HAS=' + (Test-Path '$exe')" 60 -AllowFail) -join ' ') -match 'HAS=True' }
    if (& $has) { return 'already' }
    $inst = Get-HostInstaller 'Jagex Launcher Installer*.exe' 'https://cdn.jagex.com/Jagex%20Launcher%20Installer.exe' 'Jagex Launcher Installer.exe'
    $sig = Get-AuthenticodeSignature $inst
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'O=Jagex Limited') { throw "the Jagex Launcher installer ($inst) is not signed by Jagex" }
    $target = "$GuestDrop\jagex-launcher-installer.exe"
    Copy-ToGuest $Vm $inst $target
    Invoke-GuestElevated $Vm -Code "Start-Process '$target'" -TimeoutSec 120 | Out-Null
    Start-Sleep 20      # (it loads)
    foreach ($k in 'Enter', 'ShiftTab', 'Space', 'Enter', 'Enter') { Send-VmKey $Vm $k; Start-Sleep 4 }
    $end = (Get-Date).AddMinutes(6)
    while (-not (& $has)) {
        if ((Get-Date) -gt $end) { throw "the Jagex Launcher did not install in $Vm (screen: $(Save-VmScreenshot $Vm jagex))" }
        Start-Sleep 10
    }
    Start-Sleep 15      # (the last page)
    Send-VmKey $Vm 'Enter'
    Start-Sleep 15
    # (the launcher it started runs elevated: closed elevated)
    Invoke-GuestElevated $Vm -Code ("Get-Process JagexLauncher, 'Jagex Launcher', installer -EA 0 | Stop-Process -Force -EA 0; " +
        "Start-Sleep 3; Remove-Item '$target' -Force -EA 0") -TimeoutSec 120 | Out-Null
    'installed'
}

# The guest user's keyboard layout id (e.g. '0809' en-GB): what text typed from the host must be turned into.
# Inside Use-VmPassword.
function Get-GuestKeyboardLayout([string]$Vm) {
    $out = (Invoke-Guest $Vm "'TIP=' + (Get-WinUserLanguageList)[0].InputMethodTips[0]" 60 -AllowFail) -join ' '
    if ($out -match 'TIP=[0-9A-Fa-f]{4}:[0-9A-Fa-f]{4}([0-9A-Fa-f]{4})') { $Matches[1] } else { '0809' }
}

# A RuneLite started from the launcher, and the character the launcher gave it (its JX_DISPLAY_NAME): $null = no
# such RuneLite; '' = one is running but the character has NO NAME yet (a brand-new account before its first login:
# the launcher says "No Name Set"; the window title then shows some other name, vm5 2026-12-02); else the name.
# Inside Use-VmPassword.
function Get-GuestRuneLiteCharacter([string]$Vm) {
    if (Test-LinuxVm $Vm) {
        # (Bolt hands RuneLite the same JX_* variables; root reads them, the process being in Bolt's sandbox)
        $code = "for p in `$(pgrep -f -i 'runelite'); do`n" +
            "  tr '\0' '\n' < /proc/`$p/environ 2>/dev/null | grep -q '^JX_\(SESSION\|CHARACTER\)_ID=' || continue`n" +
            "  echo `"RLNAME=`$(tr '\0' '\n' < /proc/`$p/environ | sed -n 's/^JX_DISPLAY_NAME=//p' | head -1)|`"; break`n" +
            "done"
        $out = (Invoke-Guest $Vm $code 60 -AllowFail -Root) -join "`n"
        if ($out -match 'RLNAME=([\w -]{0,12})\|') { return $Matches[1].Trim() } else { return $null }
    }
    $py ="$(Get-GuestRoot $Vm)\wizard-eyes\venv\Scripts\python.exe"
    $code = "import psutil`n" +
            "for p in psutil.process_iter(['name']):`n" +
            "    if (p.info['name'] or '').lower() == 'runelite.exe':`n" +
            "        print('RLNAME=' + (p.environ().get('JX_DISPLAY_NAME') or '') + '|')"
    $out = (Invoke-Guest $Vm ("`$f = Join-Path `$env:TEMP 'we-rl.py'; Set-Content `$f @'`n$code`n'@; & '$py' `$f 2>&1; Remove-Item `$f -EA 0") 90 -AllowFail) -join "`n"
    if ($out -match 'RLNAME=([\w -]{0,12})\|') { $Matches[1].Trim() } else { $null }
}

# Linux: RuneLite's GPU plugin off in Bolt's RuneLite (every profile; with none yet, the legacy settings.properties a
# first start takes its settings from). The VMs have no 3D: the plugin draws with Mesa's llvmpipe on the CPU and the
# game crawls (vm9, 2026-12-02: 4 vCPUs busy, MSAA, unlocked fps); the engine also needs it off
# (config\runelite_required.json). Only while RuneLite is closed (it writes its settings when it closes): returns
# 'running', 'off:N' (profiles set) or 'seeded'. On Windows the engine does it at the bot's start. Inside Use-VmPassword.
function Set-GuestRuneLiteNoGpu([string]$Vm) {
    if (-not (Test-LinuxVm $Vm)) { return 'windows' }
    $code = @'
rl="$HOME/.var/app/com.adamcake.Bolt/data/bolt-launcher/.runelite"
if pgrep -f -i runelite >/dev/null; then echo GPU=running; exit 0; fi
set_off() { if grep -q '^runelite\.gpuplugin=' "$1"; then sed -i 's/^runelite\.gpuplugin=.*/runelite.gpuplugin=false/' "$1"; else echo 'runelite.gpuplugin=false' >> "$1"; fi; }
n=0
for f in "$rl"/profiles2/*.properties; do
  [ -f "$f" ] || continue
  case "$(basename "$f")" in '$rsprofile'*) continue;; esac
  set_off "$f"; n=$((n+1))
done
if [ "$n" -gt 0 ]; then echo "GPU=off:$n"; else mkdir -p "$rl"; touch "$rl/settings.properties"; set_off "$rl/settings.properties"; echo GPU=seeded; fi
'@
    $out = (Invoke-Guest $Vm $code 60 -AllowFail) -join ' '
    if ($out -match 'GPU=(\S+)') { $Matches[1] } else { "failed: $out" }
}

# (Re)start the Jagex Launcher on the VM's desktop (the signed-in user's session, not guestcontrol's): any
# running copy is closed first (it may run elevated, e.g. left by its installer). Inside Use-VmPassword.
function Restart-GuestLauncher([string]$Vm) {
    if (Test-LinuxVm $Vm) {
        # Linux: the Bolt launcher (flatpak), started in the user's desktop session through its systemd user manager;
        # RuneLite's GPU plugin off first (no 3D in the VMs: Set-GuestRuneLiteNoGpu)
        [void](Set-GuestRuneLiteNoGpu $Vm)
        $out = Invoke-Guest $Vm ("pkill -f 'com.adamcake.Bolt'; sleep 2; uid=`$(id -u); export XDG_RUNTIME_DIR=/run/user/`$uid " +
            "DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/`$uid/bus; systemd-run --user --collect --quiet --unit=wizardeyes-bolt-`$(date +%s) " +
            "--setenv=DISPLAY=:0 --setenv=XAUTHORITY=`$HOME/.Xauthority flatpak run com.adamcake.Bolt; sleep 6; " +
            "pgrep -f 'com.adamcake.Bolt' >/dev/null && echo RUNNING=True || echo RUNNING=False") 120 -AllowFail
        if (($out -join ' ') -notmatch 'RUNNING=True') { throw "the Bolt launcher did not start in $Vm ($(($out | Where-Object { $_ }) -join ' '))" }
        return
    }
    $exe ='C:\Program Files (x86)\Jagex Launcher\JagexLauncher.exe'
    Invoke-GuestElevated $Vm -Code "Get-Process JagexLauncher -EA 0 | Stop-Process -Force -EA 0" -TimeoutSec 120 | Out-Null
    Start-Sleep 3
    $out = Invoke-Guest $Vm ("`$a = New-ScheduledTaskAction -Execute '$exe'; " +
        "`$p = New-ScheduledTaskPrincipal -UserId `"`$env:USERDOMAIN\`$env:USERNAME`" -LogonType Interactive; " +
        "`$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries; " +
        "Register-ScheduledTask WizardEyesLauncher -Action `$a -Principal `$p -Settings `$s -Force | Out-Null; " +
        "Start-ScheduledTask WizardEyesLauncher; Start-Sleep 5; Unregister-ScheduledTask WizardEyesLauncher -Confirm:`$false; " +
        "'RUNNING=' + [bool](Get-Process JagexLauncher -EA 0)") 120 -AllowFail
    if (($out -join ' ') -notmatch 'RUNNING=True') { throw "the Jagex Launcher did not start in $Vm" }
}

# An ISO 9660 + Joliet image of a folder (Windows' own IMAPI2, nothing to install)
function New-IsoFile([string]$SourceDir, [string]$IsoPath, [string]$Label = 'CLONE') {
    if (-not ('WizardEyes.IsoWriter' -as [type])) {
        Add-Type -TypeDefinition @'
using System; using System.IO; using System.Runtime.InteropServices; using System.Runtime.InteropServices.ComTypes;
namespace WizardEyes {
  public static class IsoWriter {
    public static void Write(object stream, string path) {
      IStream s = (IStream)stream; byte[] buf = new byte[65536]; IntPtr pRead = Marshal.AllocHGlobal(4);
      try {
        using (FileStream f = File.Create(path)) {
          while (true) { s.Read(buf, buf.Length, pRead); int n = Marshal.ReadInt32(pRead); if (n <= 0) break; f.Write(buf, 0, n); }
        }
      } finally { Marshal.FreeHGlobal(pRead); }
    }
  }
}
'@
    }
    $fs = New-Object -ComObject IMAPI2FS.MsftFileSystemImage
    $fs.FileSystemsToCreate = 3
    $fs.VolumeName = $Label
    $fs.Root.AddTree($SourceDir, $false)
    [WizardEyes.IsoWriter]::Write($fs.CreateResultImage().ImageStream, $IsoPath)
}

# The answer file a clone of a sysprep'd template reads at its first start (Windows looks for
# Unattend.xml at the root of a CD): computer name, the user (an administrator, signed in
# automatically), no setup screens. The password is in it in plain text: the ISO is deleted once the
# clone has logged in (new-bot-vm stage 5), and Windows blanks it in its own cached copy.
function Get-CloneAnswerXml([string]$ComputerName, $Person, [string]$Password) {
    $e = { param($t) [Security.SecurityElement]::Escape($t) }
    $c = 'processorArchitecture="amd64" publicKeyToken="31bf3856ad364e35" language="neutral" versionScope="nonSxS"'
    $pw = "<Password><Value>$(& $e $Password)</Value><PlainText>true</PlainText></Password>"
    @"
<?xml version="1.0" encoding="utf-8"?>
<unattend xmlns="urn:schemas-microsoft-com:unattend" xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
  <settings pass="specialize">
    <component name="Microsoft-Windows-Shell-Setup" $c>
      <ComputerName>$(& $e $ComputerName)</ComputerName>
      <TimeZone>GMT Standard Time</TimeZone>
    </component>
  </settings>
  <settings pass="oobeSystem">
    <component name="Microsoft-Windows-International-Core" $c>
      <InputLocale>0809:00000809</InputLocale>
      <SystemLocale>en-GB</SystemLocale>
      <UILanguage>en-GB</UILanguage>
      <UserLocale>en-GB</UserLocale>
    </component>
    <component name="Microsoft-Windows-Shell-Setup" $c>
      <OOBE>
        <HideEULAPage>true</HideEULAPage>
        <HideOEMRegistrationScreen>true</HideOEMRegistrationScreen>
        <HideOnlineAccountScreens>true</HideOnlineAccountScreens>
        <HideWirelessSetupInOOBE>true</HideWirelessSetupInOOBE>
        <HideLocalAccountScreen>true</HideLocalAccountScreen>
        <ProtectYourPC>3</ProtectYourPC>
        <!-- (no first-run screens at all: without these Windows sat on "Just a moment" for good,
             vm5 2026-11-28; old settings, still honoured) -->
        <SkipMachineOOBE>true</SkipMachineOOBE>
        <SkipUserOOBE>true</SkipUserOOBE>
      </OOBE>
      <UserAccounts>
        <LocalAccounts>
          <LocalAccount wcm:action="add">
            $pw
            <DisplayName>$(& $e $Person.full)</DisplayName>
            <Group>Administrators</Group>
            <Name>$(& $e $Person.user)</Name>
          </LocalAccount>
        </LocalAccounts>
      </UserAccounts>
      <AutoLogon>
        $pw
        <Enabled>true</Enabled>
        <LogonCount>999</LogonCount>
        <Username>$(& $e $Person.user)</Username>
      </AutoLogon>
    </component>
  </settings>
</unattend>
"@
}

# The clone's answer-file CD, in the VM's folder (named Unattended-*, so stage 5's clean-up deletes it),
# attached to its first CD drive. Inside Use-VmPassword.
function New-CloneAnswerIso([string]$Vm, [string]$ComputerName, $Person) {
    $dir = Split-Path (Get-VmInfo $Vm)['CfgFile']
    $src = Join-Path $env:TEMP "botfarm-answer-$PID"
    New-Item -ItemType Directory -Force $src | Out-Null
    try {
        $xml = Get-CloneAnswerXml $ComputerName $Person (Get-VmPassword)
        [IO.File]::WriteAllText((Join-Path $src 'Unattend.xml'), $xml, (New-Object Text.UTF8Encoding($false)))
        $iso = Join-Path $dir 'Unattended-clone.iso'
        Remove-Item $iso -Force -EA 0
        New-IsoFile $src $iso 'ANSWER'
    } finally { Remove-Item $src -Recurse -Force -EA 0 }
    Invoke-VBox @('storageattach', $Vm, '--storagectl', 'SATA', '--port', '1', '--device', '0', '--type', 'dvddrive', '--medium', $iso) | Out-Null
    $iso
}

# --- the farm's secrets (M3): what a farm needs, and whether it's there ---------------------------------
# All live in this PC's Credential Manager (typed in by the user, in their own terminal; never in the chat,
# never printed). Get-FarmSecrets lists them for a farm with a state each: ok / missing / bad (+ why).
# A login to a game account: wizard-eyes/jagex/<account> (user = its email, password = its password).
function Get-JagexCredentialTarget([string]$Account) { "wizard-eyes/jagex/$Account" }
# per game account (user, 2026-11-28): the mailbox the Jagex codes go to (user = address, pass = app password)
# and the authenticator secret (base32, optional: only accounts with an authenticator have one)
function Get-MailCredentialTarget([string]$Account) { "wizard-eyes/mail/$Account" }
function Get-TotpCredentialTarget([string]$Account) { "wizard-eyes/totp/$Account" }
# The email address of a role's account: farm.local.json "emails" (not secret), else its stored mailbox login's
function Get-RoleEmail($Farm, [string]$Role) {
    if ($Farm.Local.emails -and $Farm.Local.emails.$Role) { return [string]$Farm.Local.emails.$Role }
    $acct = Get-Account $Farm $Role -Quiet
    foreach ($t in @((Get-PendingMailTarget $Role)) + @(if ($acct) { Get-MailCredentialTarget $acct })) {
        $u = Get-StoredUser $t
        if ($u -and $u -match '@') { return $u }
    }
    $null
}
# A role's mailbox before its account has a name (signed up during the setup, before the Jagex account exists)
function Get-PendingMailTarget([string]$Role) { "wizard-eyes/mail/pending-$Role" }
# The mailbox of a role's account: the account's own once it has a name (a pending one moves there), else the pending one
function Get-RoleMailTarget([string]$Role, [string]$Account) {
    $pending = Get-PendingMailTarget $Role
    if (-not $Account) { return $pending }
    $own = Get-MailCredentialTarget $Account
    if (-not (Get-StoredSecret $own) -and (Get-StoredSecret $pending)) {
        Set-StoredSecret $own (Get-StoredSecret $pending) (Get-StoredUser $pending)
        if (Get-StoredSecret $own) { cmdkey /delete:$pending | Out-Null }
    }
    $own
}

# The user name stored with a generic credential (e.g. an account's email), or $null. Not a secret.
function Get-StoredUser([string]$Target) {
    $line = cmdkey /list:$Target | Where-Object { $_ -match '^\s*User:\s*(.+)$' } | Select-Object -First 1
    if ($line -and $line -match '^\s*User:\s*(.+)$') { $Matches[1].Trim() } else { $null }
}

# Problems in a WireGuard config's text (empty = fine); the same checks as vpn-config.ps1
function Test-WireGuardConfig([string]$Text) {
    $bad = @()
    if ($Text -notmatch '(?m)^\s*\[Interface\]') { $bad += 'no [Interface]' }
    if ($Text -notmatch '(?m)^\s*PrivateKey\s*=\s*\S{40,}') { $bad += 'no PrivateKey' }
    if ($Text -notmatch '(?m)^\s*Address\s*=\s*\d+\.\d+\.\d+\.\d+') { $bad += 'no IPv4 Address' }
    if (([regex]::Matches($Text, '(?m)^\s*\[Peer\]')).Count -ne 1) { $bad += 'not exactly one [Peer]' }
    if ($Text -notmatch '(?m)^\s*Endpoint\s*=\s*\d+\.\d+\.\d+\.\d+:\d+\s*$') { $bad += 'no Endpoint = IPv4:port' }
    $bad
}

# Where each kind of secret is made (the planner setup page's "Open" buttons; the howto text says the same)
$SecretLinks = @{
    vpn      = 'https://account.protonvpn.com/downloads'
    telegram = 'https://t.me/BotFather'
    jagex    = 'https://account.jagex.com/'
    mail     = 'https://myaccount.google.com/apppasswords'
    totp     = 'https://account.jagex.com/'
    r2       = 'https://dash.cloudflare.com/?to=/:account/r2/api-tokens'
}

# Every secret the farm needs (and the optional ones), checked. -Online also asks Telegram whether its
# token works. Returns objects: target, for, state (ok / missing / bad / optional), note, howto,
# kind (vm-password / telegram / vpn / account / jagex / mail / totp / bank-pin / r2), vm, role, link.
function Get-FarmSecrets($Farm, [switch]$Online) {
    $out = New-Object System.Collections.Generic.List[object]
    # stage: '' = needed before any setup run; 'mailbox' / 'launcher' = asked for at that setup step of the
    # role (user, 2026-12-01: a new mailbox is signed up during the VM's setup, and the Jagex account is made by
    # hand when the setup reaches the launcher), so they don't hold up the run before it
    function Add($Target, $For, $State, $Note, $HowTo, $Kind, $Vm = $null, $Role = $null, $Stage = '') {
        $out.Add([pscustomobject]@{ target = $Target; for = $For; state = $State; note = $Note; howto = $HowTo
                kind = $Kind; vm = $Vm; role = $Role; link = $SecretLinks[$Kind]; stage = $Stage })
    }
    # the VMs' Windows password (made by new-bot-vm when missing)
    if (Get-StoredSecret $VmCredential) { Add $VmCredential 'VM Windows logins' 'ok' '' '' 'vm-password' }
    else { Add $VmCredential 'VM Windows logins' 'missing' 'made by new-bot-vm.ps1 at the first build' '' 'vm-password' }

    # Telegram
    if ($Farm.Def.alerts -and $Farm.Def.alerts.telegram) {
        $t = if ($Farm.Def.alerts.credential) { $Farm.Def.alerts.credential } else { 'wizard-eyes/telegram' }
        $how = "@BotFather in Telegram, /newbot; then: cmdkey /generic:$t /user:bot /pass (paste the token)"
        $tok = Get-StoredSecret $t
        if (-not $tok) { Add $t 'alerts (Telegram)' 'missing' '' $how 'telegram' }
        elseif ($tok.Trim() -notmatch '^\d+:[\w-]{30,}$') { Add $t 'alerts (Telegram)' 'bad' 'not shaped like a bot token' $how 'telegram' }
        elseif ($Online) {
            $ok = try { (Invoke-RestMethod "https://api.telegram.org/bot$($tok.Trim())/getMe" -TimeoutSec 15).ok } catch { $false }
            if ($ok) { Add $t 'alerts (Telegram)' 'ok' 'Telegram knows the bot' '' 'telegram' } else { Add $t 'alerts (Telegram)' 'bad' 'Telegram refused the token' $how 'telegram' }
        } else { Add $t 'alerts (Telegram)' 'ok' '' '' 'telegram' }
        $tok = $null
    }

    $seenVpn = @{}
    foreach ($r in $Farm.Roles.Values) {
        # the role's VPN (one config per VM, shared by the roles on it)
        # (a role with no VM yet, e.g. the cleaner with no bot: nothing to connect)
        if ($r.Vm -and $r.Vpn -and $r.Vpn.provider -eq 'proton' -and -not $seenVpn[$r.Vm]) {
            $seenVpn[$r.Vm] = $true
            $t = Get-VpnConfigTarget $r.Vm
            $how = "account.protonvpn.com > Downloads > WireGuard configuration; then: botfarm\vpn-config.ps1 -Vm $($r.Vm) -Path <file.conf>"
            $c = Get-StoredSecret $t
            if (-not $c) { Add $t "VPN of $($r.Vm) ($($r.Name))" 'missing' '' $how 'vpn' $r.Vm $r.Name }
            else {
                $bad = Test-WireGuardConfig $c
                $ep = if ($c -match '(?m)^\s*Endpoint\s*=\s*(\S+)') { $Matches[1] } else { '?' }
                if ($bad) { Add $t "VPN of $($r.Vm) ($($r.Name))" 'bad' ($bad -join ', ') $how 'vpn' $r.Vm $r.Name }
                else { Add $t "VPN of $($r.Vm) ($($r.Name))" 'ok' "server $ep" '' 'vpn' $r.Vm $r.Name }
            }
            $c = $null
        }
        # the role's game account (only roles that play one), made BY HAND during the setup (user, 2026-12-01/02):
        # an email account for it (stage 'mailbox': its address is needed, an app password is optional and only lets
        # the farm read Jagex's codes itself), then the Jagex account made in the VM's launcher (stage 'launcher':
        # its display name is read from the launcher once signed in; storing its login is optional and only lets the
        # farm sign a launcher in by itself later)
        if (-not $r.NeedsAccount) { continue }
        $acct = Get-Account $Farm $r.Name -Quiet
        $addr = Get-RoleEmail $Farm $r.Name
        if ($addr) { Add "emails.$($r.Name)" "email account for the $($r.Name)'s Jagex account" 'ok' $addr '' 'email' $r.Vm $r.Name 'mailbox' }
        else { Add "emails.$($r.Name)" "email account for the $($r.Name)'s Jagex account" 'missing' 'its address (any provider): asked for during the setup (step mailbox)' 'set up an email account for the new Jagex account (e.g. a new Gmail) and enter its address' 'email' $r.Vm $r.Name 'mailbox' }
        $mt = Get-RoleMailTarget $r.Name $acct
        $how = "only so the farm can read Jagex's codes by itself: the mailbox's app password (Gmail: 2-Step Verification, then myaccount.google.com/apppasswords)"
        if (-not (Get-StoredSecret $mt)) { Add $mt "mailbox login for the $($r.Name)'s account" 'optional' 'optional: lets the farm read Jagex codes by itself' $how 'mail' $r.Vm $r.Name 'mailbox' }
        elseif ((Get-StoredUser $mt) -notmatch '@') { Add $mt "mailbox login for the $($r.Name)'s account" 'bad' 'the user name is not an email address' $how 'mail' $r.Vm $r.Name 'mailbox' }
        else { Add $mt "mailbox login for the $($r.Name)'s account" 'ok' (Get-StoredUser $mt) '' 'mail' $r.Vm $r.Name 'mailbox' }
        if (-not $acct) {
            Add "accounts.$($r.Name)" "game account of the $($r.Name) (its display name)" 'optional' 'read from the launcher once it is signed in (or type it)' "the account's display name" 'account' $r.Vm $r.Name 'launcher'
            continue
        }
        $t = Get-JagexCredentialTarget $acct
        $how = "optional (lets the farm sign a launcher in by itself, e.g. on a new VM): the account's email + password"
        if (-not (Get-StoredSecret $t)) { Add $t "Jagex login of $acct ($($r.Name))" 'optional' 'optional: lets the farm sign a launcher in by itself' $how 'jagex' $r.Vm $r.Name 'launcher' }
        elseif ((Get-StoredUser $t) -notmatch '@') { Add $t "Jagex login of $acct ($($r.Name))" 'bad' 'the user name is not an email address' $how 'jagex' $r.Vm $r.Name 'launcher' }
        else { Add $t "Jagex login of $acct ($($r.Name))" 'ok' '' '' 'jagex' $r.Vm $r.Name 'launcher' }
        $t = Get-TotpCredentialTarget $acct
        $how = "only if $acct has an authenticator: its setup key (base32), from when the authenticator was added"
        if (Get-StoredSecret $t) { Add $t "authenticator of $acct ($($r.Name))" 'ok' '' '' 'totp' $r.Vm $r.Name 'launcher' }
        else { Add $t "authenticator of $acct ($($r.Name))" 'optional' 'none stored: sign-in codes come by email' $how 'totp' $r.Vm $r.Name 'launcher' }
        # its bank PIN lives in the VM's own Credential Manager (bank_pin.py), not here
        if ($Farm.Local.bank_pin -and $Farm.Local.bank_pin.($r.Name) -eq $false) { }
        else { Add "wizard-eyes/bank-pin/$acct (in $($r.Vm))" "bank PIN of $acct" 'optional' 'kept in the VM, checked at the bot start' "in the VM: cmdkey /generic:wizard-eyes/bank-pin/$acct /user:$acct /pass" 'bank-pin' $r.Vm $r.Name 'launcher' }
    }

    # read-only asset storage (R2): the engine's config\assets.local.json, written by the engine step from
    # the Credential Manager entry wizard-eyes/r2 (the planner setup page's form) or typed into engine setup.ps1
    $cfg = Join-Path $Farm.Engine 'config\assets.local.json'
    $how = "Cloudflare dashboard > R2 > Manage API tokens: a READ-ONLY token for the bucket; then the planner's setup page, or engine setup.ps1"
    if (Test-Path $cfg) { Add $R2Credential 'assets (R2, read-only into the VMs)' 'ok' 'config\assets.local.json' '' 'r2' }
    elseif (Get-R2Credential) { Add $R2Credential 'assets (R2, read-only into the VMs)' 'ok' 'stored; written to config\assets.local.json by the engine step' '' 'r2' }
    else { Add $R2Credential 'assets (R2, read-only into the VMs)' 'missing' '' $how 'r2' }
    $out
}

# R2 read-only access for the asset store: user = "<account id>/<bucket>/<access key id>", secret = the
# secret access key. Returns a hashtable or $null.
$R2Credential = 'wizard-eyes/r2'

# The read-only R2 config a VM gets (its engine's config\assets.local.json): from this engine's own file, else
# from the stored credential (the planner's setup page keeps it there: an engine clone made since, like the live
# one, has no file of its own; vm10 was built without one, 2026-12-04). Never the publish keys. $null if neither.
function Get-R2ReadConfig([string]$Engine) {
    $file = Join-Path $Engine 'config\assets.local.json'
    if (Test-Path $file) {
        $cfg = Get-Content $file -Raw | ConvertFrom-Json
        return [ordered]@{ backend = $cfg.backend; local_dir = ''; r2 = $cfg.r2 }
    }
    $r2 = Get-R2Credential
    if (-not $r2) { return $null }
    [ordered]@{ backend = 'r2'; local_dir = ''; r2 = [ordered]@{ account_id = $r2.account_id; bucket = $r2.bucket
        access_key_id = $r2.access_key_id; secret_access_key = $r2.secret_access_key } }
}

function Get-R2Credential {
    $secret = Get-StoredSecret $R2Credential
    if (-not $secret) { return $null }
    $parts = "$(Get-StoredUser $R2Credential)" -split '/'
    if ($parts.Count -ne 3) { return $null }
    @{ account_id = $parts[0]; bucket = $parts[1]; access_key_id = $parts[2]; secret_access_key = $secret }
}

Export-ModuleMember -Function * -Variable GuestDrop, VmCredential

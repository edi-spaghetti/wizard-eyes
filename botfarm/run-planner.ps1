<#
Runs the FARM's planner on this PC (the whole planner, above its groups: user, 2026-12-03), or this PC's host
agent. The action of their scheduled tasks (install.ps1 -Planner registers them: at logon, restarted if they stop).

    run-planner.ps1 -What planner    # python -m wizard_eyes.planner serve: every group of the farm, at its port
    run-planner.ps1 -What agent      # python -m wizard_eyes.agent: the farm's VMs here (agent_vms patterns)

The farm (name, port, groups, planner_args, agent_vms) is in the machine file (%LOCALAPPDATA%\wizard-eyes\
botfarm.json; BotFarm.psm1 Get-FarmConfig). Old way, one group: -Farm <group folder> (its farm.json "planner").

Python: the engine's planner-venv. Logs: <engine>\logs\planner.log, agent.log (-Farm: planner-<group>.log ...)
#>
param([Parameter(Mandatory)][ValidateSet('planner', 'agent')][string]$What, [string]$Farm)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force
$engine = Split-Path $PSScriptRoot -Parent
$me = $env:COMPUTERNAME.ToLower()
if ($Farm) {
    $fm = Get-Farm $Farm
    if (-not $fm.Def.planner) { throw "$($fm.Name) isn't run by the planner (no farm.json ""planner"")" }
    $engine = $fm.Engine
    $port = ([uri]$fm.Def.coordination).Port
    $log = Join-Path $fm.LogDir "$What-$($fm.Name).log"
    $env:WIZARD_EYES_FARM = $fm.Dir
    if ($What -eq 'planner') {
        $a = @('serve', '--farm', "`"$($fm.Dir)`"", '--port', $port) + @($fm.Def.planner.args)
    } else {
        # only the VMs of this group's bots that live on this PC
        $vms = @($fm.Roles.Values | Where-Object { $_.Vm -and (-not $_.BotHost -or $_.BotHost -eq $me) } |
            ForEach-Object Vm | Sort-Object -Unique)
        if (-not $vms) { throw "no VMs of $($fm.Name) on $me" }
        $a = @($vms | ForEach-Object { '--vm', $_ })
    }
} else {
    $farm = Get-FarmConfig
    if (-not $farm.Groups) { throw "no farm on this PC yet (machine file ""groups""): install.ps1 -Planner" }
    $port = if ($farm.Port) { $farm.Port } else { 18766 }
    $log = Join-Path $engine "logs\$What.log"
    if ($What -eq 'planner') {
        $a = @('serve', '--port', $port) + @($farm.Groups | ForEach-Object { '--farm', "`"$_`"" }) + $farm.PlannerArgs
    } else {
        $a = @($farm.AgentVms | ForEach-Object { '--vm', $_ })
    }
}
$a = if ($What -eq 'planner') { @('-m', 'wizard_eyes.planner') + $a }
     else { @('-m', 'wizard_eyes.agent', '--planner', "http://127.0.0.1:$port", '--host', $me) + $a }
$py = Join-Path $engine 'planner-venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "no planner venv: run botfarm\planner-venv.ps1" }
$env:PYTHONPATH = Join-Path $engine 'python'
$env:PYTHONUNBUFFERED = '1'
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
Set-Location $engine
# kept running: started again if it stops (a crash, a port briefly taken)
while ($true) {
    cmd /c "`"$py`" $($a -join ' ') >> `"$log`" 2>&1"
    Add-Content $log "$(Get-Date -Format s) run-planner: $What exited ($LASTEXITCODE), starting it again in 15 s"
    Start-Sleep 15
}

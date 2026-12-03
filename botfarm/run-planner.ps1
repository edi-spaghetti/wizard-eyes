<#
Runs a planner farm's hub on this PC (farm.json "planner"): the planner itself, or this PC's host agent. The
action of their scheduled tasks (install.ps1 registers them: at logon, restarted if they stop).

    run-planner.ps1 -What planner -Farm <folder>   # python -m wizard_eyes.planner serve, at farm.json "coordination"
    run-planner.ps1 -What agent   -Farm <folder>   # python -m wizard_eyes.agent, given only the farm's VMs here

Python: the engine's planner-venv. Logs: <engine>\logs\planner-<farm>.log, agent-<farm>.log
#>
param([Parameter(Mandatory)][ValidateSet('planner', 'agent')][string]$What, [string]$Farm)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force
$fm = Get-Farm $Farm
if (-not $fm.Def.planner) { throw "$($fm.Name) isn't run by the planner (no farm.json ""planner"")" }
$py = Join-Path $fm.Engine 'planner-venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "no planner venv: run botfarm\planner-venv.ps1" }
$env:PYTHONPATH = Join-Path $fm.Engine 'python'
$env:PYTHONUNBUFFERED = '1'
$env:WIZARD_EYES_FARM = $fm.Dir
New-Item -ItemType Directory -Force $fm.LogDir | Out-Null
$port = ([uri]$fm.Def.coordination).Port
$log = Join-Path $fm.LogDir "$What-$($fm.Name).log"
if ($What -eq 'planner') {
    $a = @('-m', 'wizard_eyes.planner', 'serve', '--farm', "`"$($fm.Dir)`"", '--port', $port) + @($fm.Def.planner.args)
} else {
    # only the VMs of this farm's bots that live on this PC
    $me = $env:COMPUTERNAME.ToLower()
    $vms = @($fm.Roles.Values | Where-Object { $_.Vm -and (-not $_.BotHost -or $_.BotHost -eq $me) } |
        ForEach-Object Vm | Sort-Object -Unique)
    if (-not $vms) { throw "no VMs of $($fm.Name) on $me" }
    $a = @('-m', 'wizard_eyes.agent', '--planner', "http://127.0.0.1:$port", '--host', $me) +
        @($vms | ForEach-Object { '--vm', $_ })
}
Set-Location $fm.Engine
# kept running: started again if it stops (a crash, a port briefly taken)
while ($true) {
    cmd /c "`"$py`" $($a -join ' ') >> `"$log`" 2>&1"
    Add-Content $log "$(Get-Date -Format s) run-planner: $What exited ($LASTEXITCODE), starting it again in 15 s"
    Start-Sleep 15
}

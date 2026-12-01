<#
The farm's planner, the first thing started: it answers the bots, runs the farm, and serves the setup page
(/setup), which walks you through the rest: credentials (typed into the page on this PC, kept in Credential
Manager; "Open" buttons for Proton, BotFather, ...), then each setup step with its output live, to the bots working.

    botfarm\planner.ps1 -Farm ..\wizard-eyes-experiments\botfarm\vmtest -Roles check

Runs on the planner's venv (planner-venv.ps1 makes it if it's missing), at the farm's coordination address
(farm.json "coordination"), with farm.json "planner": {"args": [...]}. If the planner is already running, this only
opens the setup page. Close this window to stop the planner (whatever a setup step started keeps going).
#>
param([string]$Farm, [string[]]$Roles = @(), [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force
$fm = Select-FarmRoles (Get-Farm $Farm) $Roles
$engine = $fm.Engine
$port = ([uri]$fm.Def.coordination).Port
$python = Join-Path $engine 'planner-venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    Write-Host 'No planner venv yet: making it first (Python from uv, no admin prompt)'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'planner-venv.ps1')
    if (-not (Test-Path $python)) { throw 'the planner venv could not be made (see above)' }
}
$env:PYTHONPATH = Join-Path $engine 'python'

$up = $false
try { [void](Invoke-RestMethod "http://127.0.0.1:$port/api/health" -TimeoutSec 5); $up = $true } catch { }
if ($up) {
    Write-Host "The planner already runs on port $port."
    if (-not $NoBrowser) { & $python -m wizard_eyes.planner open --port $port }
    exit 0
}

$a = @('-m', 'wizard_eyes.planner', 'serve', '--farm', $fm.Dir, '--port', $port) + @($fm.Def.planner.args)
if ($Roles) { $a += @('--setup-roles', (@($fm.Roles.Keys) -join ',')) }
if (-not $NoBrowser) { $a += '--open' }
Write-Host "Planner for $($fm.Name) on port $port; the setup page opens in the browser. Keep this window open."
& $python @a
exit $LASTEXITCODE

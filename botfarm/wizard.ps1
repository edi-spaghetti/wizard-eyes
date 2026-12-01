<#
The setup wizard: opens a page on this PC that walks you through a farm's setup, from the credentials
(typed into the page, kept in Credential Manager; "Open" buttons for Proton, BotFather, ...) to the bots
working (each setup.ps1 step run from the page, its output shown live).

    botfarm\wizard.ps1 -Farm ..\wizard-eyes-experiments\botfarm\vmtest -Roles check

Runs on the planner's venv (planner-venv.ps1 makes it if it's missing), else the engine's.
Close this window to stop the wizard (whatever a step started keeps going).
#>
param([string]$Farm, [string[]]$Roles = @(), [int]$Port = 18770, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force
$fm = Select-FarmRoles (Get-Farm $Farm) $Roles
$engine = $fm.Engine
$python = Join-Path $engine 'planner-venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = Join-Path $engine 'venv\Scripts\python.exe' }
if (-not (Test-Path $python)) {
    Write-Host 'No Python venv yet: making the planner venv first (uv, no admin prompt)'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'planner-venv.ps1')
    $python = Join-Path $engine 'planner-venv\Scripts\python.exe'
}
$env:PYTHONPATH = Join-Path $engine 'python'
$wizardArgs = @('-m', 'wizard_eyes.botfarm.wizard', '--farm', $fm.Dir, '--port', $Port)
$names = @($fm.Roles.Keys)
if ($Roles) { $wizardArgs += @('--roles', ($names -join ',')) }
if ($NoBrowser) { $wizardArgs += '--no-browser' }
& $python @wizardArgs

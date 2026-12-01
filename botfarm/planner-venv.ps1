<#
Makes (or updates) the planner's own venv, <engine>\planner-venv, on a recent
Python (the bots keep their 3.9 venv), with python\wizard_eyes\planner\requirements.txt.

Python comes from uv (https://docs.astral.sh/uv/): a per-user download, no
installer and no admin prompt (python.org's installer asks for admin for the py
launcher, even with --scope user). uv itself is pip-installed for the user from
any Python the py launcher knows, if it isn't there yet.

  botfarm\planner-venv.ps1                 # make it / install what's missing
  botfarm\planner-venv.ps1 -Version 3.16    # another version (remakes the venv)
  botfarm\planner-venv.ps1 -Look           # say what's there, change nothing

Then (PYTHONPATH=<engine>\python):
  planner-venv\Scripts\python.exe -m wizard_eyes.planner serve --farm <folder>
#>
param([string]$Version = '3.15', [switch]$Look)
$ErrorActionPreference = 'Stop'
$engine = Split-Path $PSScriptRoot -Parent
$venv = Join-Path $engine 'planner-venv'
$python = Join-Path $venv 'Scripts\python.exe'
$reqs = Join-Path $engine 'python\wizard_eyes\planner\requirements.txt'

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $local = Join-Path $env:USERPROFILE '.local\bin\uv.exe'      # where uv's own installer puts it
    if (Test-Path $local) { return $local }
    Get-ChildItem (Join-Path $env:APPDATA 'Python\*\Scripts\uv.exe') -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName
}

$have = $null
if (Test-Path $python) {
    $have = & $python -c "import sys; print('%d.%d' % sys.version_info[:2])"
    # (PS 5.1: a native command's stderr is a terminating error under 'Stop', even with 2>$null)
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $ok = & $python -c "import fastapi, uvicorn, segno; print('ok')" 2>$null
    $ErrorActionPreference = $old
    Write-Host "Planner venv: $venv (Python $have, packages $(if ($ok -eq 'ok') { 'installed' } else { 'missing' }))"
} else {
    Write-Host "No planner venv yet ($venv)"
}
$uv = Find-Uv
Write-Host "uv: $(if ($uv) { $uv } else { 'not installed' })"
if ($Look) { return }

if (-not $uv) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -m pip install --user --quiet --disable-pip-version-check uv
        if ($LASTEXITCODE) { throw "pip install uv failed ($LASTEXITCODE)" }
    } else {
        # no Python at all (a bare PC): uv's own installer, per user, no admin prompt
        Write-Host 'installing uv (astral.sh, per user)'
        $env:UV_NO_MODIFY_PATH = '1'
        powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        if ($LASTEXITCODE) { throw "uv install failed ($LASTEXITCODE)" }
    }
    $uv = Find-Uv
    if (-not $uv) { throw 'uv installed but not found' }
}
if ($have -ne $Version) {
    & $uv python install $Version
    if ($LASTEXITCODE) { throw "uv python install $Version failed ($LASTEXITCODE)" }
    & $uv venv --clear --python $Version $venv
    if ($LASTEXITCODE) { throw "uv venv failed ($LASTEXITCODE)" }
}
& $uv pip install --quiet --python $python -r $reqs
if ($LASTEXITCODE) { throw "package install failed ($LASTEXITCODE)" }
& $python -c "import sys, fastapi, uvicorn; print('Planner venv ready: Python', sys.version.split()[0], '/ fastapi', fastapi.__version__, '/ uvicorn', uvicorn.__version__)"

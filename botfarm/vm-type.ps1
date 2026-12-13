<#
Types one line of text into a remote (Lima) VM's focused window with xdotool, as if typed on its keyboard. The planner's
signup helper uses it (planner\identity.py); VirtualBox VMs on this PC are typed into by the planner itself.

    <base64 of the text> | vm-type.ps1 -Vm wizard-eyes-vm15

The text comes on stdin (base64, one line) and goes to the VM inside the script on ssh's stdin: never on a command line.
#>
param([Parameter(Mandatory)][string]$Vm)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force -DisableNameChecking

$b64 = [Console]::In.ReadLine()
if (-not $b64 -or $b64 -notmatch '^[A-Za-z0-9+/=]+$') { throw 'give the text on stdin, base64' }
if (-not (Test-RemoteVm $Vm)) { throw "$Vm is not a remote VM (VirtualBox VMs are typed into by the planner)" }
$status = Get-RemoteVmStatus $Vm
if ($status -ne 'Running') { throw "$Vm is not running ($status)" }
$out = Invoke-Guest $Vm @"
command -v xdotool >/dev/null || { echo 'no xdotool in the VM'; exit 3; }
printf %s '$b64' | base64 -d | DISPLAY=:0 xdotool type --clearmodifiers --delay 70 --file -
echo typed
"@ -TimeoutSec 60
if (($out -join "`n") -notmatch '(?m)^typed$') { throw "typing into $Vm failed: $(($out -join ' ').Trim())" }
'typed'

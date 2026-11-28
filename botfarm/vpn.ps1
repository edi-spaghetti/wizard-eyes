<#
A role's VPN in its VM (the host agent runs it for the planner's vpn_up /
vpn_down jobs; fine by hand too):

    vpn.ps1 -Role tester -Action up     [-Vm <vm>] [-Farm <folder>]   # tunnel + firewall lock, exit not motherbear's
    vpn.ps1 -Role tester -Action down   ...   # bot, RuneLite, launcher closed first (Stop-GuestVpn)
    vpn.ps1 -Role tester -Action status ...   # one line of JSON

-Vm: the VM the role is on now, when not its farm.json one (the planner moves
bots). A line per step; the last starts with OK or FAILED.
#>
param([Parameter(Mandatory)][string]$Role,
      [Parameter(Mandatory)][ValidateSet('up', 'down', 'status')][string]$Action,
      [string]$Vm, [string]$Farm)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force

# (straight to the console: Start-GuestVpn's result is kept, so a line on the pipeline would vanish into it)
function Say($text) { [Console]::Out.WriteLine(('{0} {1}' -f (Get-Date -Format 'HH:mm:ss'), $text)) }

try {
    $fm = Get-Farm $Farm
    $Bot = $fm.Roles[$Role]
    if (-not $Bot) { throw "No role '$Role' in $($fm.Name)" }
    if ($Vm) { $Bot.Vm = $Vm }
    if (-not $Bot.Vpn) { throw "the $Role has no VPN in farm.json" }
    if (-not (Test-VmRunning $Bot.Vm)) { throw "$($Bot.Vm) is not running" }
    Use-VmPassword {
        switch ($Action) {
            'status' { $s = Get-GuestVpnStatus $Bot.Vm; if ($s) { $s | ConvertTo-Json -Compress } else { '{"state":"none"}' } }
            'up' {
                $s = Start-GuestVpn $fm $Bot { param($t) Say $t }
                Say "OK VPN connected in $($Bot.Vm), exit address $($s.exit_ip)"
            }
            'down' {
                Stop-GuestVpn $fm $Bot { param($t) Say $t }
                Say "OK VPN stopped in $($Bot.Vm) (the firewall lock keeps it offline)"
            }
        }
    }
} catch {
    Say "FAILED $($_.Exception.Message)"
    exit 1
}

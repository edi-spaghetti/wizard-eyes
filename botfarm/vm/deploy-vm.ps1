<#
Put a chosen commit of the engine and of the farm's repo into bot VMs, over what's there (data / venv
stay). Windows VMs (C:\Users\<user>\wizard-eyes) and Linux VMs (/home/<user>/wizard-eyes, unpacked with python3). Bots keep running their old code until they're restarted (bot-control.ps1 -Action restart, or the
farm's page).

    deploy-vm.ps1 [-Name wizard-eyes-vm1] [-Farm <folder>] [-EngineRef <commit|tag|branch>] [-FarmRef <...>]

Which code: -EngineRef / -FarmRef, else farm.json "code" ({"engine": "v0.2.0", "farm": "3bf18f5"}), else
HEAD of this PC's checkouts. Only committed code goes. Each repo in the VM gets a code.local.json saying what it
has (repo, ref, commit, version = git describe); the bots' heartbeat reports it.

Without -Name: every running VM of the farm. farm.json "deploy_paths" limits what's copied of the farm's
repo (default: all). Packages are not reinstalled: if a commit needs new ones, provision the VM again
(new-bot-vm.ps1 -Name <vm> -EngineRef ...).
#>
param([string]$Name, [string]$Farm, [string]$EngineRef, [string]$FarmRef)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot '..\lib\BotFarm.psm1') -Force
$fm = Get-Farm $Farm

$vms = if ($Name) { @($Name) } else { @($fm.Roles.Values | ForEach-Object Vm | Select-Object -Unique | Where-Object { Test-VmRunning $_ }) }
if (-not $vms) { throw 'No running VMs to deploy to' }
$code = Get-FarmCode $fm $EngineRef $FarmRef
$repos = @(
    @{ Dir = $fm.Engine; Paths = @('python', 'config', 'scripts', 'utility', 'botfarm'); Code = $code.engine },
    @{ Dir = $fm.Repo; Paths = @($fm.Def.deploy_paths | Where-Object { $_ }); Code = $code.farm }
)
$work = Join-Path $env:TEMP "botfarm-deploy-$PID"
New-Item -ItemType Directory -Force $work | Out-Null
try {
    foreach ($r in $repos) {
        $leaf = Split-Path $r.Dir -Leaf
        $r.Zip = Join-Path $work "$leaf.zip"
        $r.Leaf = $leaf
        [string[]]$paths = $r.Paths
        git -C $r.Dir archive --format=zip -o $r.Zip $r.Code.commit @paths
        if ($LASTEXITCODE -ne 0) { throw "git archive of $leaf failed" }
    }
    Use-VmPassword {
        foreach ($vm in $vms) {
            $linux = Test-LinuxVm $vm
            foreach ($r in $repos) {
                $c = [ordered]@{}; foreach ($k in $r.Code.Keys) { $c[$k] = $r.Code[$k] }
                $c.deployed = (Get-Date).ToUniversalTime().ToString('o')
                $json = $c | ConvertTo-Json
                if ($linux) {
                    # (the zip by its own name into the drop folder; python3 unpacks it: unzip may be missing;
                    # code.local.json written from base64, no temp file name to carry over)
                    $drop = Get-GuestDrop $vm
                    $dest = "$(Get-GuestRoot $vm)/$($r.Leaf)"
                    Invoke-Guest $vm "install -d -m 700 '$drop'" 60 | Out-Null
                    Copy-ToGuest $vm $r.Zip "$drop/"
                    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($json))
                    $count = Invoke-Guest $vm ("mkdir -p '$dest' && python3 -c `"import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])`" " +
                        "'$drop/$($r.Leaf).zip' '$dest' && echo '$b64' | base64 -d > '$dest/code.local.json' && " +
                        "echo FILES `$(find '$dest' -name '*.py' -not -path '*/venv/*' | wc -l)") 180
                } else {
                    Copy-ToGuest $vm $r.Zip "$GuestDrop\$($r.Leaf).zip"
                    $dest = "$(Get-GuestRoot $vm)\$($r.Leaf)"
                    Set-GuestText $vm "$GuestDrop\$($r.Leaf).code.local.json" $json
                    $count = Invoke-Guest $vm ("Expand-Archive -Force $GuestDrop\$($r.Leaf).zip $dest; " +
                        "Copy-Item -Force $GuestDrop\$($r.Leaf).code.local.json $dest\code.local.json; " +
                        "'FILES ' + (Get-ChildItem $dest -Recurse -Filter *.py | ? FullName -notmatch 'venv').Count") 180
                }
                $files = @($count | Where-Object { $_ -match '^FILES ' })
                if (-not $files) { throw "unpacking $($r.Leaf) in $vm failed: $($count -join ' ')" }
                $n = $files[-1] -replace '^FILES ', ''
                "$vm  $($r.Leaf) at $($r.Code.version) ($($r.Code.short), from '$($r.Code.ref)'): $n py files"
            }
        }
    }
    Write-JobResult @{ code = $code; vms = @($vms) }
} finally { Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue }

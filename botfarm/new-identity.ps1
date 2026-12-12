<#
Makes up the details a new email signup asks for: name, date of birth, gender, town, proposed addresses, security
answers and a password.

    new-identity.ps1 -Vm wizard-eyes-vm15                 # the VM's person (vm-users.json); kept, same answer next time
    new-identity.ps1 -Vm wizard-eyes-vm15 -Domain gmx.com # the proposed addresses at that domain
    new-identity.ps1 -Vm wizard-eyes-vm15 -New            # throw the kept one away and make another
    new-identity.ps1 -Vm wizard-eyes-vm15 -Email nigel.pryce71@gmx.com   # record the address actually signed up with
    new-identity.ps1                                      # a random person, not kept anywhere
    new-identity.ps1 -Json                                # the same as JSON

With -Vm the identity is kept in %LOCALAPPDATA%\wizard-eyes\identities.json (no password in it): an email provider
may ask for the date of birth or a security answer again at a recovery. The password goes to Credential Manager
wizard-eyes/mail-signup/<vm> (user = the address) and to the clipboard; it is printed only with -ShowPassword.
Once the mailbox exists, store its IMAP login as usual (wizard-eyes/mail/<account>).
#>
param(
    [string]$Vm, [string]$Domain, [string]$Email,
    [switch]$New, [switch]$ShowPassword, [switch]$Json
)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'lib\BotFarm.psm1') -Force -DisableNameChecking

$IdentitiesFile = Join-Path $env:LOCALAPPDATA 'wizard-eyes\identities.json'
# Women's names in BotFarm.psm1's $PersonFirst (the rest are men's)
$Female = 'rose', 'petunia', 'maureen', 'brenda', 'sheila', 'pauline', 'janet', 'beryl', 'doris', 'hazel', 'marion',
    'joyce', 'glenda', 'irene', 'valerie'
$Towns = @(
    @('Barnsley', 'South Yorkshire'), @('Bolton', 'Greater Manchester'), @('Darlington', 'County Durham'),
    @('Kettering', 'Northamptonshire'), @('Shrewsbury', 'Shropshire'), @('Taunton', 'Somerset'),
    @('Lincoln', 'Lincolnshire'), @('Worcester', 'Worcestershire'), @('Carlisle', 'Cumbria'),
    @('Ipswich', 'Suffolk'), @('Swindon', 'Wiltshire'), @('Hereford', 'Herefordshire'), @('Wigan', 'Greater Manchester'),
    @('Stockport', 'Greater Manchester'), @('Doncaster', 'South Yorkshire'), @('Chelmsford', 'Essex'),
    @('Maidstone', 'Kent'), @('Peterborough', 'Cambridgeshire'), @('Stafford', 'Staffordshire'), @('Exeter', 'Devon'),
    @('Harrogate', 'North Yorkshire'), @('Kendal', 'Cumbria'), @('Bedford', 'Bedfordshire'), @('Grimsby', 'Lincolnshire')
)
$Pets = 'Biscuit', 'Toby', 'Sooty', 'Bramble', 'Patch', 'Smudge', 'Pepper', 'Monty', 'Rusty', 'Bonnie', 'Tilly',
    'Barney', 'Misty', 'Oscar', 'Muffin', 'Shep', 'Ginger', 'Bella', 'Jasper', 'Poppy'
$Schools = 'St Mary''s', 'Hillside', 'Park Lane', 'Oakfield', 'Church Road', 'Westgate', 'Moorside', 'Greenfield',
    'St John''s', 'Brookside', 'Highfield', 'Elmwood'

function Get-Pick($List) { $List[(Get-Random -Maximum $List.Count)] }

function New-Password([int]$Length = 16) {
    # no look-alikes (0/O, 1/l/I); at least one of each kind
    $lower = 'abcdefghijkmnpqrstuvwxyz'; $upper = 'ABCDEFGHJKLMNPQRSTUVWXYZ'; $digit = '23456789'; $sym = '!#%+-=?@_'
    $all = $lower + $upper + $digit + $sym
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    $byte = New-Object byte[] 1
    $pick = { param($s) do { $rng.GetBytes($byte) } while ($byte[0] -ge 256 - (256 % $s.Length)); $s[$byte[0] % $s.Length] }
    $chars = @((& $pick $lower), (& $pick $upper), (& $pick $digit), (& $pick $sym))
    while ($chars.Count -lt $Length) { $chars += & $pick $all }
    # shuffle (Fisher-Yates on the same generator)
    for ($i = $chars.Count - 1; $i -gt 0; $i--) {
        do { $rng.GetBytes($byte) } while ($byte[0] -ge 256 - (256 % ($i + 1)))
        $j = $byte[0] % ($i + 1); $t = $chars[$i]; $chars[$i] = $chars[$j]; $chars[$j] = $t
    }
    -join $chars
}

# Address local parts that look like a person picked them; the domain only as a suggestion
function Get-ProposedEmails($First, $Last, [datetime]$Dob, [string]$Domain) {
    $f = $First.ToLower(); $l = $Last.ToLower(); $yy = $Dob.ToString('yy'); $yyyy = $Dob.Year; $n = $Dob.DayOfYear % 97 + 2   # same each run
    $parts = "$f.$l", "$f.$l$yy", "$($f[0])$l$yy", "$f$l$yyyy", "$($f)_$l$n", "$l.$f$n", "$f.$($l[0])$($Dob.ToString('ddMM'))"
    $d = if ($Domain) { $Domain.TrimStart('@') } else { 'example.com' }
    $parts | ForEach-Object { "$_@$d" }
}

function New-Identity($First, $Last) {
    # the names are old-fashioned: ages 38-66 suit them
    $today = Get-Date
    $dob = $today.Date.AddYears(-(Get-Random -Minimum 38 -Maximum 67)).AddDays(-(Get-Random -Minimum 0 -Maximum 365))
    $town = Get-Pick $Towns
    $maiden = Get-Pick @($script:PersonLastAll | Where-Object { $_ -ne $Last })
    [ordered]@{
        first = $First; last = $Last; full = "$First $Last"
        gender = if ($Female -contains $First.ToLower()) { 'Female' } else { 'Male' }
        dob = $dob.ToString('yyyy-MM-dd'); dob_uk = $dob.ToString('dd/MM/yyyy')
        town = $town[0]; county = $town[1]; country = 'United Kingdom'
        security = [ordered]@{
            mothers_maiden_name = $maiden; first_pet = (Get-Pick $Pets)
            town_of_birth = $town[0]; first_school = "$(Get-Pick $Schools) Primary"
        }
        made = $today.ToString('yyyy-MM-dd HH:mm')
    }
}

$mod = Get-Module BotFarm
$script:PersonLastAll = & $mod { $PersonLast }
$personFirstAll = & $mod { $PersonFirst }

$all = if (Test-Path $IdentitiesFile) { Get-Content $IdentitiesFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
$id = $null
if ($Vm) {
    $kept = $all.PSObject.Properties[$Vm]
    if ($kept -and -not $New) { $id = $kept.Value }
    else {
        $p = Get-VmPerson $Vm
        $parts = "$($p.full)" -split ' '
        $id = [pscustomobject](New-Identity $parts[0] $parts[-1])
        $id | Add-Member -NotePropertyName vm -NotePropertyValue $Vm
    }
} else {
    $first = (Get-Culture).TextInfo.ToTitleCase((Get-Pick $personFirstAll))
    $id = [pscustomobject](New-Identity $first (Get-Pick $script:PersonLastAll))
}

$dobDate = [datetime]::ParseExact($id.dob, 'yyyy-MM-dd', $null)
$proposed = @(Get-ProposedEmails $id.first $id.last $dobDate $Domain)
$id | Add-Member -NotePropertyName proposed -NotePropertyValue $proposed -Force
if ($Email) { $id | Add-Member -NotePropertyName email -NotePropertyValue $Email -Force }
$address = if ($id.email) { $id.email } else { $proposed[0] }

# The password: made once per VM (kept in Credential Manager), a fresh one with -New or without -Vm
$target = if ($Vm) { "wizard-eyes/mail-signup/$Vm" } else { $null }
$password = if ($target -and -not $New) { Get-StoredSecret $target } else { $null }
if (-not $password) { $password = New-Password }
if ($target) { Set-StoredSecret $target $password $address }
Set-Clipboard -Value $password

if ($Vm) {
    $all | Add-Member -NotePropertyName $Vm -NotePropertyValue $id -Force
    New-Item -ItemType Directory -Force (Split-Path $IdentitiesFile) | Out-Null
    Write-Utf8 $IdentitiesFile ($all | ConvertTo-Json -Depth 5)
}

if ($Json) {
    $out = $id | Select-Object *
    if ($ShowPassword) { $out | Add-Member -NotePropertyName password -NotePropertyValue $password }
    $out | ConvertTo-Json -Depth 5 -Compress
    return
}
$age = [int][math]::Floor(((Get-Date) - $dobDate).TotalDays / 365.2425)
@"
Name:            $($id.full)   ($($id.gender))
Date of birth:   $($id.dob_uk)   (age $age)
Lives in:        $($id.town), $($id.county), $($id.country)
Address:         $address$(if (-not $id.email) { '   (proposed; record the real one with -Email)' })
Other ideas:     $(($proposed | Select-Object -Skip 1) -join "`n                 ")
Security:        mother's maiden name $($id.security.mothers_maiden_name); first pet $($id.security.first_pet);
                 town of birth $($id.security.town_of_birth); first school $($id.security.first_school)
Password:        $(if ($ShowPassword) { $password } else { 'on the clipboard (-ShowPassword prints it)' })$(if ($target) { "`n                 kept in Credential Manager $target" })
"@

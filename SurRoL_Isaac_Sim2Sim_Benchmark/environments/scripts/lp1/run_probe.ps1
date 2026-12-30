param([Parameter(Mandatory=$true)][string]$Project,[Parameter(Mandatory=$true)][string]$Run,
      [string]$IsaacHome='F:\W2Isaac\sim',[ValidateSet('probe_contacts','probe_fingers','probe_contact_matrix','probe_constraint','probe_constraint_reset','probe_constraint_loss','probe_constraint_regrasp','evaluate_pick','evaluate_pick_history','collect_pick_demo','evaluate_pick_bc','test_pick_contract')][string]$Probe='probe_contacts')
$ErrorActionPreference='Stop'
if ($Run -notmatch '^[A-Za-z0-9_-]+$') { throw 'Invalid run name' }
$out=New-Item -ItemType Directory "$Project\runs\lp1\$Run"
$temp=New-Item -ItemType Directory (Join-Path $env:TEMP ('LP1_' + [guid]::NewGuid().ToString('N')))
$env:SURROL_LOCAL_KIT=Join-Path $temp.FullName 'surrol.physics.kit'
$env:SURROL_SOURCE_USD=Join-Path $temp.FullName 'psm.usdc'
$env:PYTHONDONTWRITEBYTECODE='1'
Copy-Item "$Project\configs\local\physics_only.kit" $env:SURROL_LOCAL_KIT
Copy-Item "$Project\runs\local\20261202-win-urdf-r2\surrol_psm_flattened.usdc" $env:SURROL_SOURCE_USD
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json | Set-Content "$out\host-before.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv | Set-Content "$out\gpu-before.csv"
$timer=[Diagnostics.Stopwatch]::StartNew()
Push-Location $IsaacHome
try {
    $ErrorActionPreference='Continue'
    $env:SURROL_LP1_PROBE = $Probe
    $entry = if ($Probe -eq "probe_fingers" -or $Probe -like "probe_constraint*") { "probe_contacts" } elseif ($Probe -in @("evaluate_pick_history","collect_pick_demo","evaluate_pick_bc")) { "evaluate_pick" } else { $Probe }
    & "$IsaacHome\python.bat" "$Project\scripts\lp1\$entry.py" "$($out.FullName)" *> "$out\kit.log"
    $code=$LASTEXITCODE
} finally { Pop-Location }
$code | Set-Content "$out\exit.txt"
$timer.Elapsed.TotalSeconds | Set-Content "$out\wall-seconds.txt"
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json | Set-Content "$out\host-after.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv | Set-Content "$out\gpu-after.csv"
if ($code -ne 0 -or (Select-String "$out\kit.log" -Pattern 'Traceback|Windows fatal exception')) { throw "Probe failed: $out" }












param([string]$Project,[string]$Run,[ValidateSet("sprint","extended","evaluate","ddpgbc")][string]$Mode,
      [string]$Checkpoint,[string]$IsaacHome="F:\W2Isaac\sim")
$ErrorActionPreference="Stop"
if ($Run -notmatch "^[A-Za-z0-9_-]+$") { throw "Invalid run name" }
if ($Mode -eq "ddpgbc") {
    $state=@(for ($i=0; $i -lt 3; $i++) {
        $mem=Get-CimInstance Win32_OperatingSystem
        [ordered]@{free_physical_kib=$mem.FreePhysicalMemory; free_virtual_kib=$mem.FreeVirtualMemory}
        if ($i -lt 2) { Start-Sleep -Seconds 2 }
    })
    ConvertTo-Json -InputObject $state | Set-Content "$Project\runs\lp1\ddpgbc-memory-gate.json"
    if (@($state | Where-Object {$_.free_physical_kib -lt 1048576}).Count -eq 3) {
        throw "Stopped optional DDPGBC at the sustained-memory gate before starting Kit"
    }
}
$out=New-Item -ItemType Directory "$Project\runs\lp1\$Run"
$tmp=New-Item -ItemType Directory (Join-Path $env:TEMP ("LP1Learner_" + [guid]::NewGuid().ToString("N")))
$env:SURROL_LOCAL_KIT=Join-Path $tmp.FullName "surrol.physics.kit"
$env:SURROL_SOURCE_USD=Join-Path $tmp.FullName "psm.usdc"
$env:PYTHONDONTWRITEBYTECODE="1"
Copy-Item "$Project\configs\local\physics_only.kit" $env:SURROL_LOCAL_KIT
Copy-Item "$Project\runs\local\20261202-win-urdf-r2\surrol_psm_flattened.usdc" $env:SURROL_SOURCE_USD
Push-Location $IsaacHome
try {
    $ErrorActionPreference="Continue"
    if ($Mode -eq "evaluate" -and $Run -like "pick-ddpgbc-*") {
        $wslProject="/home/zwh/work/SurRoL-SR-VPPV/Isaac-Surgical-Research"
        wsl -d Ubuntu --cd $wslProject -- env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 /home/zwh/miniconda3/envs/SurRoL/bin/python scripts/lp1/export_actor.py "runs/lp1/$Run" $Checkpoint *> "$out\reload.log"
        if ($LASTEXITCODE) { throw "Independent actor reload failed" }
        $env:SURROL_LP1_PROBE="evaluate_pick_export"
        & "$IsaacHome\python.bat" "$Project\scripts\lp1\evaluate_pick.py" "$($out.FullName)" *> "$out\kit.log"
        if (!(Test-Path "$out\summary.json")) { throw "Independent Isaac task evaluation did not finish" }
    } elseif ($Checkpoint) {
        & "$IsaacHome\python.bat" "$Project\scripts\lp1\train_pick_her.py" "$($out.FullName)" $Mode $Checkpoint *> "$out\kit.log"
    } else {
        & "$IsaacHome\python.bat" "$Project\scripts\lp1\train_pick_her.py" "$($out.FullName)" $Mode *> "$out\kit.log"
    }
    $exitCode=$LASTEXITCODE
} finally { Pop-Location }
$exitCode | Set-Content "$out\exit.txt"
if ($exitCode -or !(Test-Path "$out\integrity.json")) {throw "Learner failed: $Run"}





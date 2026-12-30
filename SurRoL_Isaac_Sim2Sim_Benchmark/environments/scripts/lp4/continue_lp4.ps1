param([string]$Project,[switch]$SkipRL,[switch]$Late)
$ErrorActionPreference="Stop"
$runs="$Project\runs\lp4"
$wsl="/home/zwh/work/SurRoL-SR-VPPV/Isaac-Surgical-Research"
$runner=Join-Path $env:TEMP ("LP4_"+[guid]::NewGuid().ToString("N")+".ps1")
Copy-Item "$Project\scripts\lp4\run_lp4.ps1" $runner
function AwaitRoom($Stage,$Minutes=4) {
    $deadline=(Get-Date).AddMinutes($Minutes)
    do {
        if (!(Get-Process kit -ErrorAction SilentlyContinue)) {
            $m=@(foreach($i in 1..3){(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory;if($i -lt 3){Start-Sleep 2}})
            [ordered]@{stage=$Stage;samples_kib=$m;at=(Get-Date).ToString("o")}|ConvertTo-Json -Compress|Add-Content "$runs\offline-gates.jsonl"
            if (($m|Measure-Object -Minimum).Minimum -ge 2097152) {return $true}
        }
        Start-Sleep 9
    } while ((Get-Date) -lt $deadline)
    return $false
}
function RunCpu($Script,$Log) {
    if (!(AwaitRoom $Script)) {Write-Warning "Memory gate for $Script";return $false}
    $command="cd $wsl; export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/lp4-mpl; /home/zwh/miniconda3/envs/SurRoL/bin/python scripts/lp4/$Script > runs/lp4/$Log 2>&1"
    & wsl -d Ubuntu -- bash -lc $command | Out-Host
    return $LASTEXITCODE -eq 0
}
function RunNative($Name,$Mode) {
    if (Test-Path "$runs\$Name\summary.json") {return $true}
    for($try=0;$try -lt 3;$try++){
        if (!(AwaitRoom $Name)) {Write-Warning "Memory gate for $Name";return $false}
        try { & $runner -Project $Project -Run $Name -Mode $Mode | Out-Host; return $true }
        catch {Write-Warning $_; if(Test-Path "$runs\$Name\kit.log"){return $false}}
    }
    return $false
}

if ($Late) {
    if (!(Test-Path "$runs\bc\bc_classifier.npz")) {
        if (!(RunCpu "train_bc.py" "bc-retry.log")) { return }
    }
    if (!(Test-Path "$runs\bc-evaluation\summary.json")) {
        if (Test-Path "$runs\bc-evaluation\kit.log") {
            $null=RunNative "bc-evaluation-resume-1" "bc-evaluation-resume"
        } else {
            $null=RunNative "bc-evaluation" "bc-evaluation"
        }
    }
    $bcComplete=(Test-Path "$runs\bc-evaluation\summary.json") -or (Test-Path "$runs\bc-evaluation-resume-1\summary.json")
    $null=RunNative "mechanism-loss" "mechanism-loss"
    if ($bcComplete) {
        if (RunCpu "correction_plan.py" "correction-plan.log") {
            if (RunNative "correction" "correction") {
                if (RunCpu "train_correction.py" "correction-train.log") {$null=RunNative "correction-evaluation" "correction-evaluation"}
            }
        }
        if (!$SkipRL -and !(Test-Path "$runs\rl\kit.log")) {
            if (RunNative "rl" "rl") {$null=RunNative "rl-evaluation" "rl-evaluation"}
        }
    }
    return
}
$deadline=(Get-Date).AddMinutes(22)
while (!(Test-Path "$runs\development\exit.txt") -and (Get-Date) -lt $deadline) {Start-Sleep 8}
if (!(Test-Path "$runs\development\summary.json")) {
    if (!(RunNative "development-resume-1" "development-resume")) {throw "Development run did not finish"}
}
if (!(Test-Path "$runs\fixed-regression\summary.json")) {$null=RunNative "fixed-regression" "fixed"}
Start-Sleep 12
if (!(RunCpu "analyze.py" "oracle-analysis.log")) {throw "Oracle evidence analysis failed"}
if (!(Test-Path "$runs\source-replay.json")) {
    if (!(RunCpu "source_replay.py" "source-replay-retry.log")) {Write-Warning "Source replay failed"}
}
if (!(RunCpu "her_contract.py" "her-contract.log")) {Write-Warning "HER contract probe failed"}
$gate=Get-Content "$Project\reports\lp4\LP4_ORACLE_GATE.json" -Raw|ConvertFrom-Json
if (!$gate.release) {throw "Oracle gate did not release policy and learning stages"}
$null=RunNative "mechanism" "mechanism"
if (RunCpu "export_history.py" "historical-numerics.log") {$null=RunNative "policies" "policies"}
if (RunNative "demonstrations" "demonstrations") {
    if (RunCpu "train_bc.py" "bc.log") {$null=RunNative "bc-evaluation" "bc-evaluation"}
}
if (!$SkipRL -and (Test-Path "$runs\bc-evaluation\summary.json")) {
    if (RunNative "rl" "rl") {$null=RunNative "rl-evaluation" "rl-evaluation"}
}

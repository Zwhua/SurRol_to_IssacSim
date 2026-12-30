param([string]$Project,[switch]$Sealed)
$ErrorActionPreference='Stop'
$r="$Project\runs\lp5"
$runner=Join-Path $env:TEMP ('LP5_'+[guid]::NewGuid().ToString('N')+'.ps1')
Copy-Item "$Project\scripts\lp5\run_native.ps1" $runner
function Gate($stage) {
    $end=(Get-Date).AddMinutes(4)
    while ((Get-Date) -lt $end) {
        $m=@(foreach($i in 1..3){(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory;if($i -lt 3){Start-Sleep 2}})
        [ordered]@{stage=$stage;samples_kib=$m;time=(Get-Date).ToString('o')}|ConvertTo-Json -Compress|Add-Content "$r\preflight.jsonl"
        if (($m|Measure-Object -Minimum).Minimum -ge 2097152 -and !(Get-Process kit -ErrorAction SilentlyContinue)){return $true}
        Start-Sleep 9
    }
    return $false
}
function Train($mode) {
    if (!(Gate "train-$mode")){return $false}
    $cmd="cd /home/zwh/work/SurRoL-SR-VPPV/Isaac-Surgical-Research && env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /home/zwh/miniconda3/envs/SurRoL/bin/python scripts/lp5/train.py $mode > runs/lp5/train-$mode.log 2>&1"
    & wsl -d Ubuntu -- bash -lc $cmd | Out-Host
    return $LASTEXITCODE -eq 0
}
function Native($mode) {
    for($i=1;$i -le 4;$i++){
        $name="$mode-$i"
        if(Test-Path "$r\$name\summary.json"){
            if($mode -ne "phase2"){return $true}
            $models=Get-Content "$r\phase2-models.json" -Raw|ConvertFrom-Json
            $finished=@(Get-ChildItem "$r\phase2-*" -Directory|ForEach-Object{Get-Content "$($_.FullName)\episodes.jsonl" -ErrorAction SilentlyContinue}|ForEach-Object{$_|ConvertFrom-Json})
            if($finished.Count -ge 30*@($models).Count){return $true}
            continue
        }
        if(Test-Path "$r\$name\kit.log"){continue}
        if(!(Gate $name)){return $false}
        try { & $runner -Project $Project -Run $name -Mode $mode | Out-Host; return $true }
        catch {Write-Warning $_}
    }
    return $false
}
if($Sealed) {
    $cmd="cd /home/zwh/work/SurRoL-SR-VPPV/Isaac-Surgical-Research && env OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/zwh/miniconda3/envs/SurRoL/bin/python scripts/lp5/seal.py"
    & wsl -d Ubuntu -- bash -lc $cmd
    if($LASTEXITCODE -ne 0){throw "LP5 candidate freeze failed"}
    $null=Native "sealed"
    return
}
if (!(Test-Path "$r\models\M1.npz") -and !(Train "phase1")) {throw 'M1 training did not complete'}
$null=Native "phase1"
$current=@(Get-ChildItem "$r\phase1-*" -Directory|ForEach-Object{Get-Content "$($_.FullName)\episodes.jsonl" -ErrorAction SilentlyContinue}).Count
$last=if(Test-Path "$r\phase2-input-count.json"){[int](Get-Content "$r\phase2-input-count.json" -Raw)}else{-1}
if ((!(Test-Path "$r\phase2-models.json") -or $last -ne $current) -and !(Train "phase2")) {throw 'Phase 2 training did not complete'}
$null=Native "phase2"

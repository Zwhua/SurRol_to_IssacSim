param([string]$Project, [string]$WslProject)
$ErrorActionPreference="Stop"
if (Get-Process kit -ErrorAction SilentlyContinue) {throw "Another Kit process is active"}
$runs=Join-Path $Project "runs\lp3"
$mem=@(foreach($i in 1..3){(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory; if($i -lt 3){Start-Sleep 2}})
ConvertTo-Json -InputObject $mem | Set-Content "$runs\offline-final-preflight.json"
if (($mem | Measure-Object -Minimum).Minimum -lt 2097152) {throw "Offline memory preflight below 2 GiB"}
$cmd="cd $WslProject; export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1; python3 scripts/lp3/dataset.py && /home/zwh/miniconda3/envs/SurRoL/bin/python scripts/lp3/calibrate.py > runs/lp3/offline-calibrate-final.log 2>&1 && /home/zwh/miniconda3/envs/SurRoL/bin/python scripts/lp3/decomposition.py > runs/lp3/offline-decomposition-final.log 2>&1 && /home/zwh/miniconda3/envs/SurRoL/bin/python scripts/lp3/archive_audit.py > runs/lp3/archive-audit.log 2>&1"
& wsl -d Ubuntu -- bash -lc $cmd
if ($LASTEXITCODE -ne 0) {throw "Offline LP3 analysis failed"}
$runner=Join-Path $env:TEMP ("LP3_runner_"+[guid]::NewGuid().ToString("N")+".ps1")
Copy-Item "$Project\scripts\lp3\run_lp3.ps1" $runner
& $runner -Project $Project -Run checkpoint-eval -Mode checkpoints

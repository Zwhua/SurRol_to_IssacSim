param([string]$Project,[string]$Run,[string]$Mode,[string]$IsaacHome="F:\W2Isaac\sim")
$ErrorActionPreference="Stop"
if ($Run -notmatch "^[a-zA-Z0-9_-]+$") {throw "Invalid run name"}
$out=New-Item -Force -Type Directory "$Project\runs\lp4\$Run"
if (Test-Path "$out\kit.log") {throw "Run already entered Kit"}
if (Test-Path "$out\memory-preflight.json") {Rename-Item "$out\memory-preflight.json" ("preflight-"+[guid]::NewGuid().ToString("N")+".json")}
$memory=@(foreach($i in 1..3){(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory;if($i -lt 3){Start-Sleep 2}})
ConvertTo-Json -InputObject $memory | Set-Content "$out\memory-preflight.json"
if (($memory|Measure-Object -Minimum).Minimum -lt 2097152){throw "LP4 memory start gate requires three samples of at least 2 GiB"}
if (Get-Process kit -ErrorAction SilentlyContinue){throw "Another Kit is running"}
$tmp=New-Item -Type Directory (Join-Path $env:TEMP ("LP4_"+[guid]::NewGuid().ToString("N")))
$env:SURROL_LOCAL_KIT=Join-Path $tmp.FullName "physics.kit"
$env:SURROL_SOURCE_USD=Join-Path $tmp.FullName "psm.usdc"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
Copy-Item "$Project\configs\local\physics_only.kit" $env:SURROL_LOCAL_KIT
Copy-Item "$Project\runs\local\20261202-win-urdf-r2\surrol_psm_flattened.usdc" $env:SURROL_SOURCE_USD
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv | Set-Content "$out\gpu-pre.csv"
Push-Location $IsaacHome
try {
    $ErrorActionPreference="Continue"
    if ($Mode -eq "rl") { & "$IsaacHome\python.bat" "$Project\scripts\lp4\rl_bridge.py" "$($out.FullName)" *> "$out\kit.log" } else {
    & "$IsaacHome\python.bat" "$Project\scripts\lp4\evaluate.py" "$($out.FullName)" $Mode *> "$out\kit.log"
    }
    $code=$LASTEXITCODE
} finally {Pop-Location}
$code | Set-Content "$out\exit.txt"
(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory | Set-Content "$out\memory-after-kib.txt"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv | Set-Content "$out\gpu-post.csv"
if ($code -ne 0 -or !(Test-Path "$out\summary.json")){throw "LP4 run failed: $Run"}

param([string]$Project,[string]$Run,[string]$Mode,[string]$Actor="none",[int]$Count=20,[int]$Cycles=10,[switch]$Train,[string]$IsaacHome="F:\W2Isaac\sim")
$ErrorActionPreference="Stop"
if ($Run -notmatch "^[a-zA-Z0-9_-]+$") {throw "Invalid run name"}
$out=New-Item -ItemType Directory "$Project\runs\lp2\$Run"
$mem=@(foreach($i in 1..3){(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory; if($i -lt 3){Start-Sleep 2}})
ConvertTo-Json -InputObject $mem | Set-Content "$out\memory-preflight.json"
if (($mem | Measure-Object -Minimum).Minimum -lt 2097152) {throw "Start gate requires three samples above 2 GiB"}
if (Get-Process kit -ErrorAction SilentlyContinue) {throw "Another Kit process is active"}
$tmp=New-Item -ItemType Directory (Join-Path $env:TEMP ("LP2_"+[guid]::NewGuid().ToString("N")))
$env:SURROL_LOCAL_KIT=Join-Path $tmp.FullName "surrol.physics.kit"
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
    if ($Train) { & "$IsaacHome\python.bat" "$Project\scripts\lp2\ddpgbc_bridge.py" "$($out.FullName)" $Mode $Count $Cycles $Actor *> "$out\kit.log" } else { & "$IsaacHome\python.bat" "$Project\scripts\lp2\evaluate_lp2.py" "$($out.FullName)" $Mode $Actor $Count *> "$out\kit.log" }
    $code=$LASTEXITCODE
} finally {Pop-Location}
$code | Set-Content "$out\exit.txt"
(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory | Set-Content "$out\memory-after-kib.txt"
$evidence=if($Train){"integrity.json"}else{"summary.json"}
if ($code -ne 0 -or !(Test-Path "$out\$evidence")) {throw "Evaluation failed: $Run"}



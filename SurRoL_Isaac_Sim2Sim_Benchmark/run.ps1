param($tasks="RFP",$n=0,$pol="AXOU")
$root=$PSScriptRoot
$kit="F:\W2Isaac\sim"
$tmp=New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("sim2sim_"+[guid]::NewGuid().ToString("N")))
$env:SURROL_LOCAL_KIT="$tmp\physics.kit"
$env:SURROL_SOURCE_USD="$tmp\psm.usdc"
Copy-Item "$root\environments\configs\local\physics_only.kit" $env:SURROL_LOCAL_KIT
Copy-Item "$root\..\Isaac-Surgical-Research\runs\local\20261202-win-urdf-r2\surrol_psm_flattened.usdc" $env:SURROL_SOURCE_USD
$env:OPENBLAS_NUM_THREADS=1
$env:PYTHONDONTWRITEBYTECODE=1
$log="$root\raw_data\kit$(Get-Date -Format yyyyMMddHHmmss).log"
Push-Location $kit
try { & "$kit\python.bat" "$root\experiment_scripts\run.py" $tasks $n $pol *> $log } finally {Pop-Location}
Get-Content $log -Tail 15

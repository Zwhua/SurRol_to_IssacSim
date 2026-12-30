param([Parameter(Mandatory)][string]$Project,[string]$IsaacHome="F:\W2Isaac\sim",[int]$MaxWaitMinutes=10)
$ErrorActionPreference="Stop"
$base=Join-Path $Project "runs/lp6"
if (!(Test-Path "$base/secondary-plan.json")) { throw "Missing frozen plan" }
$lock=[IO.File]::Open("$base/controller.lock",[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
try {
  $deadline=(Get-Date).AddMinutes($MaxWaitMinutes)
  $env:PYTHONDONTWRITEBYTECODE="1"
  $env:OPENBLAS_NUM_THREADS="1"
  $env:MKL_NUM_THREADS="1"
  $tmp=New-Item -Type Directory (Join-Path $env:TEMP ("LP6_"+[guid]::NewGuid().ToString("N")))
  $env:SURROL_LOCAL_KIT=Join-Path $tmp.FullName "physics.kit"
  $env:SURROL_SOURCE_USD=Join-Path $tmp.FullName "psm.usdc"
  Copy-Item "$Project/configs/local/physics_only.kit" $env:SURROL_LOCAL_KIT
  Copy-Item "$Project/runs/local/20261202-win-urdf-r2/surrol_psm_flattened.usdc" $env:SURROL_SOURCE_USD
  while ((Get-Date) -lt $deadline) {
    $n=@(Get-ChildItem "$base/secondary-episodes/*.json" -ErrorAction SilentlyContinue).Count
    if ($n -eq 130) {break}
    $free=@(foreach($i in 1..3) {
      (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory
      if($i -lt 3){Start-Sleep 2}
    })
    $wsl=Get-Process vmmemWSL -ErrorAction SilentlyContinue
    $other=Get-Process kit -ErrorAction SilentlyContinue
    [ordered]@{time=(Get-Date).ToString("o");samples_kib=$free;wsl_ws_mib=[int]($wsl.WorkingSet64/1MB);kit_running=[bool]$other;completed=$n}|ConvertTo-Json -Compress|Add-Content "$base/secondary-preflight.jsonl"
    if ($other -or ($free|Measure-Object -Minimum).Minimum -lt 2097152){Start-Sleep 10;continue}
    $out=New-Item -Type Directory "$base/secondary-batch-$(Get-Date -Format yyyyMMdd-HHmmss)"
    Push-Location $IsaacHome
    try {
        $ErrorActionPreference="Continue"
        & "$IsaacHome/python.bat" "$Project/scripts/lp6/secondary.py" $out.FullName *> "$out/kit.log"
        $code=$LASTEXITCODE
    } finally {Pop-Location; $ErrorActionPreference="Stop"}
    Start-Sleep 3
    [ordered]@{exit=$code;memory_after_kib=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory;kit_remaining=[bool](Get-Process kit -ErrorAction SilentlyContinue)}|ConvertTo-Json|Set-Content "$out/exit.json"
    if ($code -ne 0 -and $code -ne 75) {throw "Batch failed $code, see $out"}
    $deadline=(Get-Date).AddMinutes($MaxWaitMinutes)
  }
} finally {$lock.Dispose()}

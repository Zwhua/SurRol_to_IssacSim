param(
    [Parameter(Mandatory=$true)][string]$RunName,
    [string]$Project = "$PSScriptRoot\..\..",
    [string]$IsaacHome = 'F:\W2Isaac\sim',
    [ValidateSet('physics_only', 'test_psm')][string]$Test = 'physics_only'
)
$ErrorActionPreference = 'Stop'
if ($RunName -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]*$') { throw 'Invalid run name' }
$project = (Get-Item -LiteralPath $Project).FullName
$out = Join-Path $project "runs\local\$RunName"
if (Test-Path -LiteralPath $out) { throw "Run already exists: $out" }
New-Item -ItemType Directory -Path $out | Out-Null
$temp = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ('SurrolLocal_' + [guid]::NewGuid().ToString('N')))
$env:SURROL_LOCAL_KIT = Join-Path $temp.FullName 'surrol.physics.kit'
Copy-Item -LiteralPath "$project\configs\local\physics_only.kit" -Destination $env:SURROL_LOCAL_KIT
$asset = Get-ChildItem "$project\third_party\orbit-surgical\*\psm_col.usd" | Select-Object -First 1
if ($Test -eq 'test_psm') {
    $env:SURROL_LOCAL_PSM = Join-Path $temp.FullName 'psm_col.usd'
    Copy-Item -LiteralPath $asset.FullName -Destination $env:SURROL_LOCAL_PSM
}
$hostOs = Get-CimInstance Win32_OperatingSystem
$hostOs | Select-Object Caption,Version,TotalVisibleMemorySize,FreePhysicalMemory | ConvertTo-Json | Set-Content "$out\host-start.json"
& nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu --format=csv | Set-Content "$out\gpu-start.csv"
Copy-Item -LiteralPath "$IsaacHome\VERSION" -Destination "$out\isaac-version.txt"
Push-Location -LiteralPath $IsaacHome
try {
    $ErrorActionPreference = 'Continue'
    & "$IsaacHome\python.bat" "$project\scripts\local\$Test.py" $out *> "$out\kit.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    $code | Set-Content "$out\exit.txt"
} finally {
    Pop-Location
}
Get-Content "$out\kit.log" -Tail 25
$summary = if ($Test -eq 'physics_only') { 'physics_summary.json' } else { 'psm_summary.json' }
if ($code -ne 0 -or -not (Test-Path "$out\$summary")) { exit 1 }



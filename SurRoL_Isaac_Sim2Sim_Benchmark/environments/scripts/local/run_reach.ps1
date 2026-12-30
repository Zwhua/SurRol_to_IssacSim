param([string]$Project,[string]$Name,[string]$Mode,[string]$Checkpoint,[string]$IsaacHome='F:\W2Isaac\sim')
$ErrorActionPreference='Stop'
if ($Name -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]+$') { throw 'Invalid run name' }
$out=New-Item -ItemType Directory -Path "$Project\runs\local\$Name"
$temp=New-Item -ItemType Directory -Path (Join-Path $env:TEMP ('Surrol_' + [guid]::NewGuid().ToString('N')))
$env:SURROL_LOCAL_KIT=Join-Path $temp.FullName 'surrol.physics.kit'
$env:SURROL_SOURCE_USD=Join-Path $temp.FullName 'psm.usdc'
Copy-Item "$Project\configs\local\physics_only.kit" $env:SURROL_LOCAL_KIT
Copy-Item "$Project\runs\local\20261202-win-urdf-r2\surrol_psm_flattened.usdc" $env:SURROL_SOURCE_USD
$env:PYTHONDONTWRITEBYTECODE='1'
$scriptName=@{contract='test_needle_reach';oracle='evaluate_oracle';source_control='source_control'}[$Mode]
$extra=@()
if (-not $scriptName) {
    $scriptName='train_ddpg_her'
    $extra=@($Mode)
    if ($Checkpoint) { $extra+= $Checkpoint }
}
Push-Location $IsaacHome
try {
    $ErrorActionPreference='Continue'
    & "$IsaacHome\python.bat" "$Project\scripts\local\$scriptName.py" $out.FullName @extra *> "$out\kit.log"
    $code=$LASTEXITCODE
} finally { Pop-Location }
$code | Set-Content "$out\exit.txt"
$artifact=@{source_control='source_control.json';contract='contract.json';oracle='episodes.json'}[$Mode]
if (-not $artifact) { $artifact='integrity.json' }
if ($code -ne 0 -or !(Test-Path "$out\$artifact") -or (Select-String -Path "$out\kit.log" -Pattern 'Windows fatal exception|Traceback \(most recent call last\)')) { throw "Run failed: $Name" }


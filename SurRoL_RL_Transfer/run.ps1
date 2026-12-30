param([string]$Mode='smoke')
$ErrorActionPreference='Stop'
if(Get-Process kit -ErrorAction SilentlyContinue){throw 'Kit already running'}
[string[]]$ids=if($Mode -eq 'full'){@('71254','71255','71256')}else{@('88000')}
$root=$PSScriptRoot
$kit='F:\W2Isaac\sim'
$env:SURROL_LOCAL_KIT="$root\environments\configs\local\physics_only.kit"
$env:SURROL_SOURCE_USD="$root\psm.usdc"
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Push-Location $kit
$ErrorActionPreference="Continue"
try { & "$kit\python.bat" "$root\server.py" @ids *> "$root\kit-$(Get-Date -Format yyyyMMddHHmmss).log" } finally {Pop-Location}
if($LASTEXITCODE -ne 0){throw 'Kit error'}


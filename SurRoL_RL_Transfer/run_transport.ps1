param([string]$Mode='smoke')
$ErrorActionPreference='Stop'
if(Get-Process kit -ErrorAction SilentlyContinue){throw 'Kit already running'}
[string[]]$ids=switch($Mode){
 'smoke' {@('88001','88002')}
 'fixed' {@('72411','72412','72413')}
 'random' {@('73501','73502','73503')}
 default {throw 'invalid mode'}
}
$root=$PSScriptRoot
$kit='F:\W2Isaac\sim'
$env:SURROL_LOCAL_KIT="$root\environments\configs\local\physics_only.kit"
$env:SURROL_SOURCE_USD="$root\psm.usdc"
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Push-Location $kit
$ErrorActionPreference="Continue"
try { & "$kit\python.bat" "$root\pick_transport.py" @ids *> "$root\pick-kit-$(Get-Date -Format yyyyMMddHHmmss).log" } finally {Pop-Location}
if($LASTEXITCODE -ne 0){throw 'Kit error'}



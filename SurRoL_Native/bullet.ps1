param([switch]$Smoke)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$lin='/home/zwh/work/SurRoL-SR-VPPV/SurRoL_Native'
$py='/home/zwh/miniconda3/envs/SurRoL/bin/python'
foreach($task in 'random','fixed','reach'){
 $first=@{random=73501;fixed=72411;reach=71254}[$task]
 $seeds=$first..($first+2)
 $flags=@()
 if($Smoke){$seeds=@(@{random=88002;fixed=88001;reach=88003}[$task]);$flags=@('--smoke')}
 foreach($s in $seeds){
  wsl.exe -d Ubuntu --cd $lin --exec env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 $py -u train.py B $task $s @flags *>> "B_${task}_$s.log"
  if($LASTEXITCODE -ne 0){throw "Bullet $task $s failed"}
 }
}

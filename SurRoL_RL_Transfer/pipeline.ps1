$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$lin='/home/zwh/work/SurRoL-SR-VPPV/SurRoL_RL_Transfer'
$py='/home/zwh/miniconda3/envs/SurRoL/bin/python'
function Confirm-PickRun([int[]]$Seeds) {
 foreach($file in 'pick_audit.py','dual_her_check.py'){
  wsl.exe -d Ubuntu --cd $lin --exec env OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 $py $file @Seeds
  if($LASTEXITCODE -ne 0){throw "$file failure"}
 }
}
Start-Transcript -Path "$PSScriptRoot/pipeline.log" -Append
try{
 Confirm-PickRun @(88001,88002)
 & "$PSScriptRoot/run_pick.ps1" fixed
 Confirm-PickRun @(72411,72412,72413)
 & "$PSScriptRoot/run_pick.ps1" random
 Confirm-PickRun @(73501,73502,73503)
}finally{Stop-Transcript}

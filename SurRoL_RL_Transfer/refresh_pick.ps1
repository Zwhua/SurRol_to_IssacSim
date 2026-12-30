$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$lin='/home/zwh/work/SurRoL-SR-VPPV/SurRoL_RL_Transfer'
$py='/home/zwh/miniconda3/envs/SurRoL/bin/python'
$dest='\\wsl.localhost\Ubuntu\home\zwh\work\SurRoL-SR-VPPV\SurRoL_RL_Transfer'
foreach($file in 'pick_summary.py','pick_models.py','pick_reset.py','pick_approach.py','pick_sensitivity.py'){
 wsl.exe -d Ubuntu --cd $lin --exec env OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 $py $file
 if($LASTEXITCODE -ne 0){throw $file}
}
Copy-Item "$dest\reports\pick_*.csv" reports -Force
python pick_plot.py
if($LASTEXITCODE -ne 0){throw 'plot failed'}
Copy-Item reports\pick_*.png "$dest\reports" -Force
Get-Date



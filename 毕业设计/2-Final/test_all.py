"""Run each test group in a new process against the same frozen plan."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from verify_train import read


def run(key):
    output=Path(f'evaluation/test_{key}.json')
    if output.exists():
        assert read(output)['trials']==100
        return
    with Path(f'logs/test_{key}.log').open('a') as f:
        subprocess.run([sys.executable,'-u','test_final.py',key],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Completed',key,flush=True)


if __name__=='__main__':
    members=read('evaluation/test_plan.json')['members']
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run,members))

"""Run each sealed-test policy in its own process, keeping completed results."""
import concurrent.futures
from pathlib import Path
import subprocess
import sys

from evaluate_final import CONFIG, read


def run(job):
    name, policy, member = job
    output = Path(f'evaluation/test_{name}.json')
    if output.exists():
        data=read(output)
        assert data['trials']==100 and data['policy']==policy and data['training_seed']==member
        return
    command = [sys.executable,'-u','evaluate_final.py','test',policy,str(output)]
    if member is not None:
        command += ['--member',str(member)]
    with Path(f'logs/test_{name}.log').open('a') as stream:
        subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)


def main():
    cfg=read(CONFIG)
    assert Path('evaluation/test_layout_gate.json').is_file()
    jobs=[('random','random',None),('oracle','oracle',None)]
    jobs += [(f'{policy}_{member}',policy,member)
             for member in cfg['train_seeds'] for policy in ('untrained','trained')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,jobs))


if __name__=='__main__':
    main()

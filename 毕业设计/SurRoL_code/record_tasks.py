"""Record the ten paper tasks, or one selected task, with the built-in controller."""
import argparse
from pathlib import Path
import subprocess
import sys

from evaluate_stability import ROOT, TASKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=[task[1] for task in TASKS])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    recorder = Path(__file__).with_name('record_task.py').resolve()
    failures = []
    for index, (name, env, kind, steps) in enumerate(TASKS, 1):
        if args.env and env != args.env:
            continue
        output = args.output_dir.resolve() / f'{index:02d}_{name}.mp4'
        command = [sys.executable, str(recorder), '--env', env, '--seed', str(args.seed),
                   '--steps', str(steps), '--output', str(output)]
        if kind == 'track':
            command.append('--tracking')
        if subprocess.run(command, cwd=ROOT).returncode:
            failures.append(env)
    if failures:
        print('未生成新视频的任务：' + ', '.join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())

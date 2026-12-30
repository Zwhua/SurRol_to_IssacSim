"""Run the frozen 1B evaluator with the HER checkpoint and validation split."""

import argparse
import json
from pathlib import Path

from common import dump
from evaluate import rollout
import infer
from render_label import overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    cfg = json.loads(Path('EXPERIMENT_CONFIG.json').read_text())
    seeds = cfg['validation_seeds']
    if args.seed is not None:
        assert args.seed in seeds
        seeds = [args.seed]
    assert not args.video or len(seeds) == 1
    if args.video:
        def her_overlay(rgb, label, seed, step, error_mm, success):
            return overlay(rgb, 'HER', seed, step, error_mm, success)
        infer.overlay = her_overlay
    result = rollout(cfg, seeds, 'trained', args.model, args.video)
    dump(args.output, result)
    print({k:v for k,v in result.items() if k!='rows'}, flush=True)


if __name__ == '__main__':
    main()

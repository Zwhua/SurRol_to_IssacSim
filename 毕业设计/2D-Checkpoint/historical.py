"""Re-run one historical checkpoint with its own stored normalization."""
import argparse
from pathlib import Path
import os

from common import digest, dump, np
from evaluate_pick import rollout
from verify_train import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('point', type=int, choices=(15000, 20000))
    args = parser.parse_args()
    point = args.point
    old = Path('../2-Final')
    config = read(old / 'configs/protocol.json')
    model = old / f'checkpoints/seed_72413/step_{point:06d}.pt'
    reference = read(old / f'evaluation/seed_72413_{point:06d}.json')
    output = Path(f'evaluation/historical_{point}.json')
    assert not output.exists()
    assert digest(model) == reference['checkpoint_sha256']
    observed = rollout(config, 'trained', config['validation_seeds'], model)
    assert observed['checkpoint_sha256'] == reference['checkpoint_sha256']
    matches = 0
    for actual, archived in zip(observed['rows'], reference['rows']):
        assert actual['seed'] == archived['seed'] and actual['layout'] == archived['layout']
        np.testing.assert_array_equal([r['action'] for r in actual['trace']],
                                      [r['action'] for r in archived['trace']])
        matches += int(actual == archived)
    assert observed['trials'] == matches == 30
    dump(output, dict(**observed, independently_replayed=True, process_id=os.getpid(),
                      exact_archived_rollouts=matches))
    print(point, observed['stage_counts'], 'identical rollouts:', matches)


if __name__ == '__main__':
    main()

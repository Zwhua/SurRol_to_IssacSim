"""Freeze validation-only checkpoint choices before any formal test rollout."""
from pathlib import Path

from common import digest, dump, initialize
from instrument import Episodes, layout
from verify_train import CONFIG, checkpoint_info, demo, read, verify


def validation_key(point, result):
    return (-result['stage_counts']['stable'], -result['final_native'],
            result['median_final_mm'], point)


def main():
    config = read(CONFIG)
    prior = read('../2-Final/configs/protocol.json')
    changed = {'stage', 'train_seeds', 'validation_seeds', 'test_seeds'}
    assert all(config[k] == v for k, v in prior.items() if k not in changed)
    assert len(set(config['train_seeds'])) == 3 and not set(prior['train_seeds']) & set(config['train_seeds'])
    assert len(config['test_seeds']) == 100 and not set(config['test_seeds']) & set(config['validation_seeds'])
    training, members, pairs = {}, {}, {}
    old_weights = {read('../2C-NeedlePick-Demo/logs/ddpgbc/summary.json')['initial_weights_sha256']}
    old_weights.update(item['initial_weights_sha256'] for item in
                       read('../2-Final/evaluation/training_verified.json').values())
    demonstrations = demo()
    for seed in config['train_seeds']:
        training[str(seed)], initial, last = verify(seed, config, demonstrations)
        assert initial['weights_sha256'] not in old_weights
        old_weights.add(initial['weights_sha256'])
        validation = training[str(seed)]['validation']
        ranking = sorted(map(int, validation), key=lambda point: validation_key(point, validation[str(point)]))
        best = ranking[0]
        folder = Path(f'checkpoints/seed_{seed}')
        chosen, _ = checkpoint_info(folder / f'step_{best:06d}.pt', best, seed)
        assert chosen['sha256'] == validation[str(best)]['checkpoint_sha256']
        last_key = f'last_{seed}'
        best_key = last_key if best == last['step'] else f'best_{seed}'
        members[last_key] = dict(policy='trained', **last)
        if best_key != last_key:
            members[best_key] = dict(policy='trained', **chosen)
        pairs[str(seed)] = dict(A=last_key, B=best_key, selected_step=best, ranking=ranking)
        print('Training verified:', seed, 'ranking:', ranking, flush=True)
    plan = Path('evaluation/test_plan.json')
    assert not plan.exists() and not any(Path('evaluation').glob('test_last_*.json'))
    dump(Path('evaluation/training_verified.json'), training)
    dump(plan, dict(locked_config_sha256=digest(CONFIG), members=members, pairs=pairs,
                    model_rule=config['selection_rule']))
    initialize(config['train_seeds'][0], config['torch_threads'])
    manager = Episodes()
    try:
        observed = {}
        for seed in config['test_seeds']:
            env, obs = manager.start(seed)
            observed[str(seed)] = layout(env, obs)
    finally:
        manager.close()
    signatures = {item['signature'] for item in observed.values()}
    assert all(set(run['signatures']) == signatures for run in training.values())
    dump(Path('evaluation/test_layouts.json'),
         dict(plan_sha256=digest(plan), layouts=observed, actual_distinct_layouts=len(signatures),
              physical_layout_overlap_with_training=len(signatures)))
    print('Formal test layouts checked:', len(signatures), flush=True)


if __name__ == '__main__':
    main()

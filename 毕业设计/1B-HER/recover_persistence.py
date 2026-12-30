"""Recover the missing archive using real saved trajectories and frozen sampler seeds."""

from pathlib import Path
from types import SimpleNamespace
import json

from common import DDPG, digest, dimensions, dump, gym, initialize, np, reset, torch
from her_replay import AuditedSampler, repository_buffer, to_episode, weights_digest


def checkpoints(folder, step):
    return torch.load(str(folder/f'step_{step:06d}.pt'),map_location='cpu',weights_only=True)


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def main():
    path = Path('EXPERIMENT_CONFIG.json')
    cfg = json.loads(path.read_text())
    seed, = cfg['train_seeds']
    target = Path('logs') / f'seed_{seed}'
    checkpoint_dir = Path('checkpoints') / target.name
    assert not (target / 'summary.json').exists()
    episodes = read_rows(target / 'episodes.jsonl')
    updates = read_rows(target / 'updates.jsonl')
    step_limit = cfg['diagnostic_steps']
    assert len(episodes) == step_limit // 50 and len(updates) == episodes[-1]['updates']
    with np.load(target/'online_replay.npz',allow_pickle=False) as archive:
        observed = {key:archive[key] for key in archive.files}
    assert len(observed['r']) == step_limit
    initialize(seed,cfg['torch_threads'])
    env = gym.make(cfg['env'])
    normalization, optimization, normalizer_log = [], [], []
    normalizer_checks = []
    position = 0
    try:
        dims = dimensions(env,reset(env,seed))
        her_cfg = cfg['experiment_her']
        sampler = AuditedSampler(env,her_cfg,seed+her_cfg['sampler_seed_offset'])
        buffer = repository_buffer(dims,cfg,sampler)
        agent = DDPG(dict(dims,act_rand_sampler=env.action_space.sample),sampler,SimpleNamespace(**cfg['agent']))
        start = checkpoints(checkpoint_dir,0)
        assert weights_digest(agent.state_dict())==weights_digest(start['model'])
        for episode in episodes:
            end = episode['step']
            batch = to_episode(observed,end-50,end)
            buffer.store_episode(batch)
            agent.update_normalizer(batch)
            normalizer_log.append(dict(episode=episode['episode'],step=end,**sampler.last))
            draw = sampler.records.pop()
            draw[:,0] = episode['episode']-1
            normalization.append(draw)
            while position < len(updates) and updates[position]['step'] == end:
                buffer.sample()
                recorded = updates[position]
                assert all(recorded[key]==value for key,value in sampler.last.items()), position
                assert recorded['bacth_reward']==(sampler.last['relabeled_reward_zero']+sampler.last['unrelabeled_reward_zero'])/cfg['batch_size']-1
                optimization.append(sampler.records.pop())
                position += 1
            if end % cfg['checkpoint_interval']==0:
                model = checkpoints(checkpoint_dir,end)
                assert model['optimizer_updates']==position==episode['updates']
                for key,norm in (('observation',agent.o_norm),('goal',agent.g_norm)):
                    for stat in ('mean','std'):
                        np.testing.assert_array_equal(getattr(norm,stat),model['normalizers'][key][stat].numpy())
                normalizer_checks.append(end)
        assert position == len(updates) and len(normalization) == len(episodes)
        assert model['environment_steps'] == step_limit and normalizer_checks[-1] == step_limit
    finally:
        env.close()
    changes = {group:sum(int(torch.count_nonzero(end!=start['model'][name]))
                         for name,end in model['model'].items() if name.startswith(group+'.'))
               for group in ('actor','critic')}
    assert all(changes.values())
    np.savez_compressed(target/'her_draws.npz',normalization=np.stack(normalization),
                        optimizer=np.stack(optimization),columns=['episode_index','action_index',
                        'future_state_index_or_minus_one','training_reward','original_goal_reward'])
    dump(target/'normalizer_draws.json',normalizer_log)
    last = episodes[-1]
    approximate_wall = (target/'validation_020000.log').stat().st_mtime - (target/'task.json').stat().st_mtime
    dump(target/'persistence_recovery.json',dict(
        cause='Inherited OnlineReplay.save saved the raw NPZ, then tried to stack the unused pure-DDPG index list.',
        original_diagnostic_exit_code=1, used_existing_checkpoints=True, reused_raw_trajectories=True,
        optimizer_steps_reexecuted=0, environment_steps_reexecuted=0,
        reconstructed_optimizer_batches=position,reconstructed_normalizer_batches=len(normalization),
        per_batch_logged_counts_equal=True,checkpoint_normalizers_equal_at_steps=normalizer_checks,
        training_seconds_source='original episode log',
        wall_seconds_source='mtime difference between final validation log and task manifest'))
    dump(target/'summary.json',dict(seed=seed,protocol_sha256=digest(path),environment_steps=step_limit,
        actor_updates=position,critic_updates=position,
        first_success_reward_step=last['first_success_reward_step'],success_transitions=last['buffer_success_count'],
        parameter_changes=changes,initial_weights_sha256=weights_digest(start['model']),
        warmup_identical_steps=cfg['warmup_steps'],training_seconds=last['training_seconds'],
        wall_seconds=approximate_wall,wall_seconds_estimated=True,
        training_steps_per_second=step_limit/last['training_seconds'],peak_rss_mib=last['peak_rss_mib']))
    print(f'Recovered {position:,} HER optimizer batches; original per-batch counts and four normalizers agree.')


if __name__ == '__main__':
    main()

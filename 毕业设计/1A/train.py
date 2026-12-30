"""Measure a bounded, online-only short run using the repository DDPG agent."""
from collections import Counter
from pathlib import Path
from time import perf_counter, process_time
import json
import os
import platform
import resource
import sys

import pkg_resources

from common import (PROJECT, RL, STAGE, bullet, digest, dimensions, dump,
                    environment_facts, forbid_oracle, gym, initialize, make_agent,
                    np, parameter_vector, reset, save_checkpoint, torch)


class OnlineReplay:
    """Uniform replay of recorded transitions, retaining rewards and goals verbatim."""

    def __init__(self, capacity, dims, batch_size, seed):
        self.data = {name: np.empty((capacity, width)) for name, width in [
            ('obs', dims['obs']), ('obs_next', dims['obs']), ('g', dims['goal']),
            ('ag', dims['goal']), ('ag_next', dims['goal']), ('actions', dims['act']),
            ('r', 1), ('dones', 1), ('native_success', 1), ('time_limit', 1),
            ('episode_seed', 1), ('episode_step', 1), ('actor_with_noise', 1),
            ('actor_raw', dims['act']), ('exploration_delta', dims['act']),
        ]}
        self.size = 0
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)
        self.samples = []

    def add(self, obs, action, reward, nxt, success, done, truncated, seed, step, raw):
        values = {'obs': obs['observation'], 'obs_next': nxt['observation'],
                  'g': obs['desired_goal'], 'ag': obs['achieved_goal'], 'ag_next': nxt['achieved_goal'],
                  'actions': action, 'r': reward, 'dones': done, 'native_success': success,
                  'time_limit': truncated, 'episode_seed': seed, 'episode_step': step,
                  'actor_with_noise': raw is not None,
                  'actor_raw': action if raw is None else raw,
                  'exploration_delta': 0 if raw is None else action - raw}
        for name, val in values.items():
            assert np.isfinite(val).all(), name
            self.data[name][self.size] = val
        self.size += 1

    def sample(self):
        assert self.size >= self.batch_size
        indices = self.rng.randint(self.size, size=self.batch_size)
        self.samples.append(indices)
        return {key: self.data[key][indices].copy()
                for key in ('obs', 'obs_next', 'g', 'actions', 'r', 'dones')}

    def save(self, out):
        np.savez_compressed(str(out / 'online_replay.npz'),
                            **{key: data[:self.size] for key, data in self.data.items()})
        np.save(str(out / 'sample_indices.npy'), np.stack(self.samples))


def validate_first_loss(agent, replay):
    """Read the real forward outputs while the original update runs."""
    outputs = {key: [] for key in ('actor', 'critic', 'critic_target')}
    handles = [getattr(agent, key).register_forward_hook(
        lambda module, args, output, name=key: outputs[name].append(output.detach().clone()))
        for key in outputs]
    try:
        result = agent.update(replay, demo_buffer=None)
    finally:
        for h in handles:
            h.remove()
    q, actor_q = outputs['critic']
    act, = outputs['actor']
    target_q, = outputs['critic_target']
    reward = torch.as_tensor(replay.data['r'][replay.samples[-1]], dtype=torch.float32)
    target = (agent.reward_scale * reward + agent.discount * target_q).clamp(
        -1 / (1 - agent.discount), 0)
    expected = {'critic_loss': (q - target).square().mean().item(),
                'actor_loss': (-actor_q.mean() + act.square().mean()).item()}
    observed = {key: result[key] for key in expected}
    np.testing.assert_allclose(list(observed.values()), list(expected.values()), rtol=1e-6, atol=1e-8)
    return result, {'expected': expected, 'observed': observed,
                    'uses_sampled_native_rewards': True, 'batch_size': replay.batch_size}


def record_environment(out, env, dims):
    sources = [STAGE / x for x in ('common.py', 'train.py', 'infer.py', 'verify.py', 'run.sh')]
    sources += [RL / x for x in ('agents/ddpg.py', 'agents/base.py', 'components/normalizer.py',
                                'modules/policies.py', 'modules/critics.py', 'modules/subnetworks.py',
                                'modules/distributions.py', 'utils/general_utils.py', 'configs/agent/ddpg.yaml')]
    sources += list((PROJECT / 'surrol').rglob('*.py'))
    assets = PROJECT / 'surrol/assets'
    for name in ('psm', 'ecm', 'needle', 'tray', 'plane'):
        sources += [p for p in (assets / name).rglob('*') if p.is_file()]
    sources.append(assets / 'texture/wood.jpg')
    dump(out / 'manifest.json', {
        'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'packages': {name: pkg_resources.get_distribution(name).version for name in
                     ('gym', 'pybullet', 'torch', 'numpy', 'imageio', 'typing_extensions')},
        'torch_location': str(Path(torch.__file__).resolve()),
        'pybullet_api': bullet.getAPIVersion(), 'logical_cpu_count': os.cpu_count(),
        'cpu_affinity_count': len(os.sched_getaffinity(0)), 'torch_threads': torch.get_num_threads(),
        'config_sha256': digest(out / 'config.json'), 'task': environment_facts(env, dims),
        'source_and_asset_sha256': {str(p.relative_to(STAGE.parent)): digest(p) for p in sorted(sources)},
    })


def main(out):
    config = json.loads((out / 'config.json').read_text())
    seed = config['train_seed']
    initialize(seed, config['torch_threads'])
    env = gym.make(config['env'])
    try:
        forbid_oracle(env)
        assert bullet.getConnectionInfo()['connectionMethod'] == bullet.DIRECT
        env.action_space.seed(seed + 1)
        probe = reset(env, seed)
        dims = dimensions(env, probe)
        horizon = env.spec.max_episode_steps
        agent = make_agent(env, config, dims)
        replay = OnlineReplay(horizon * config['episodes'], dims, config['batch_size'], seed + 2)
        record_environment(out, env, dims)
        initial = {key: parameter_vector(getattr(agent, key)) for key in ('actor', 'critic')}
        save_checkpoint(out / 'initial.pt', agent, config, dims, probe, updates=0, steps=0)
        episode_rows, update_rows = [], []
        step_seconds, reset_seconds, update_seconds = 0.0, 0.0, 0.0
        loss_audit = None
        t0, cpu0 = perf_counter(), process_time()
        for episode in range(config['episodes']):
            start_index = replay.size
            ep_seed = seed + 100 + episode
            start = perf_counter()
            obs = reset(env, ep_seed)
            reset_seconds += perf_counter() - start
            warmup = episode < config['random_warmup_episodes']
            for step in range(1, horizon + 1):
                raw = None if warmup else agent.get_action(obs, noise=False)
                action = env.action_space.sample() if warmup else agent.get_action(obs, noise=True)
                start = perf_counter()
                nxt, reward, done, info = env.step(action.copy())
                step_seconds += perf_counter() - start
                success = bool(info['is_success'])
                truncated = bool(info.get('TimeLimit.truncated', False))
                assert float(reward) == int(success) - 1
                np.testing.assert_array_equal(nxt['desired_goal'], obs['desired_goal'])
                replay.add(obs, action, float(reward), nxt, success, done, truncated, ep_seed, step, raw)
                obs = nxt
                if done:
                    break
            assert step == horizon and done and truncated
            slots = slice(start_index, replay.size)
            observations, goals = agent._preproc_og(replay.data['obs'][slots], replay.data['g'][slots])
            agent.o_norm.update(observations)
            agent.g_norm.update(goals)
            agent.o_norm.recompute_stats()
            agent.g_norm.recompute_stats()
            update_start = len(update_rows)
            if not warmup:
                for _ in range(config['updates_per_episode']):
                    start = perf_counter()
                    if loss_audit is None:
                        metrics, loss_audit = validate_first_loss(agent, replay)
                        dump(out / 'first_update_loss_check.json', loss_audit)
                    else:
                        metrics = agent.update(replay, demo_buffer=None)
                    update_seconds += perf_counter() - start
                    assert all(np.isfinite(v) for v in metrics.values()), metrics
                    assert all(torch.isfinite(p).all().item() for p in agent.parameters())
                    update_rows.append(dict(metrics, update=len(update_rows) + 1,
                                            buffer_size=replay.size, episode=episode + 1))
            row = {'episode': episode + 1, 'seed': ep_seed, 'steps': step,
                   'action_source': 'random_warmup' if warmup else 'actor_with_gaussian_noise',
                   'return': float(replay.data['r'][slots].sum()),
                   'ever_native_success': bool(replay.data['native_success'][slots].any()),
                   'final_native_success': success, 'updates': len(update_rows) - update_start}
            episode_rows.append(row)
            print(json.dumps(row), flush=True)
        wall, cpu = perf_counter() - t0, process_time() - cpu0
        changes = {}
        for key, before in initial.items():
            delta = parameter_vector(getattr(agent, key)) - before
            changes[key] = {'l2': float(delta.norm()), 'max': float(delta.abs().max()),
                            'changed_parameters': int(torch.count_nonzero(delta))}
            assert changes[key]['changed_parameters'] > 0
        replay.save(out)
        save_checkpoint(out / 'trained.pt', agent, config, dims, probe, len(update_rows), replay.size)
        dump(out / 'train_episodes.json', episode_rows)
        dump(out / 'updates.json', update_rows)
        dump(out / 'training_summary.json', {
            'pid': os.getpid(), 'episodes': len(episode_rows), 'environment_steps': replay.size,
            'optimizer_update_pairs': len(update_rows), 'parameter_changes': changes,
            'action_counts': {key: sum(r['steps'] for r in episode_rows if r['action_source'] == key)
                              for key in Counter(r['action_source'] for r in episode_rows)},
            'rewritten_goals': 0, 'demonstration_transitions': 0, 'oracle_blocked': True,
            'timing': {'wall_seconds': wall, 'cpu_seconds': cpu, 'step_call_seconds': step_seconds,
                       'reset_seconds': reset_seconds, 'update_seconds': update_seconds,
                       'step_calls_per_second': replay.size / step_seconds,
                       'updates_per_second': len(update_rows) / update_seconds,
                       'end_to_end_steps_per_second': replay.size / wall,
                       'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024},
        })
    finally:
        env.close()


if __name__ == '__main__':
    main(Path(sys.argv[1]))

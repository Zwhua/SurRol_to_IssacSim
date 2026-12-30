"""Check HER on real episodes in a process separate from the training run."""

import json
from pathlib import Path

from common import bullet, digest, dimensions, dump, forbid_oracle, gym, initialize, np, reset
from evaluate import layout
from her_replay import AuditedSampler, repository_buffer, to_episode
from train import OnlineReplay


def main():
    conf = Path('EXPERIMENT_CONFIG.json')
    cfg = json.loads(conf.read_text())
    folder = Path('logs/preflight')
    folder.mkdir()
    seed, = cfg['train_seeds']
    initialize(seed, cfg['torch_threads'])
    env = gym.make(cfg['env'])
    try:
        assert bullet.getConnectionInfo()['connectionMethod'] == bullet.DIRECT
        forbid_oracle(env)
        env.action_space.seed(seed + 1)
        horizon = env.spec.max_episode_steps
        dims = dimensions(env, reset(env, seed))
        assert horizon == 50
        replay = OnlineReplay(cfg['preflight_episodes'] * horizon, dims, cfg['batch_size'], seed)
        sampler = AuditedSampler(env, cfg['experiment_her'], seed + 2)
        buffer = repository_buffer(dims, cfg, sampler)
        layouts = []
        for episode in range(cfg['preflight_episodes']):
            episode_seed = seed * 10000 + episode
            obs = reset(env, episode_seed)
            layouts.append(layout(env, obs))
            for step in range(1, horizon + 1):
                action = env.action_space.sample()
                nxt, reward, done, info = env.step(action.copy())
                hit = bool(info['is_success'])
                timeout = bool(info.get('TimeLimit.truncated'))
                assert done == timeout == (step == horizon) and reward == int(hit) - 1
                replay.add(obs, action, reward, nxt, hit, done, timeout, episode_seed, step, None)
                obs = nxt
            buffer.store_episode(to_episode(replay.data, episode*horizon, replay.size))
        snapshots = {k:v[:buffer.current_size].copy() for k,v in buffer.buffers.items()}
        audits = []
        for _ in range(32):
            state_before = np.random.get_state()
            batch = buffer.sample()
            state_after = np.random.get_state()
            assert np.array_equal(state_before[1],state_after[1])
            assert state_before[2:] == state_after[2:]
            draws = sampler.records[-1]
            index = draws[:,0]*horizon + draws[:,1]
            np.testing.assert_array_equal(replay.data['r'][index,0], draws[:,4])
            np.testing.assert_array_equal(replay.data['obs_next'][index], batch['obs_next'])
            np.testing.assert_array_equal(replay.data['dones'][index], batch['dones'])
            audits.append(sampler.last.copy())
        assert all(np.array_equal(snapshot,buffer.buffers[k][:buffer.current_size]) for k,snapshot in snapshots.items())
        assert sum(r['relabeled_reward_zero'] for r in audits)>0
        data = {k:v[:replay.size] for k,v in replay.data.items()}
        np.savez_compressed(folder/'online_replay.npz', **data)
        np.save(folder/'her_draws.npy', np.stack(sampler.records))
        dump(folder/'audit.json',dict(passed=True,protocol_sha256=digest(conf),layouts=layouts,
             real_interaction_steps=replay.size,native_success=int(data['native_success'].sum()),batches=len(audits),
             **{k:sum(row[k] for row in audits) for k in audits[0]}))
    finally:
        env.close()


if __name__ == '__main__':
    main()

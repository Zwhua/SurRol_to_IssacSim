"""Run the repository sampler unchanged and audit the exact transitions it draws."""

from hashlib import sha256

from common import np
from modules.replay_buffer import HerReplayBuffer, get_buffer_sampler
from utils.general_utils import AttrDict


class AuditedSampler:
    def __init__(self, env, cfg, seed):
        self.sampler = get_buffer_sampler(env, AttrDict(
            type=cfg['type'], strategy=cfg['strategy'], k=cfg['k']))
        self.rng = np.random.RandomState(seed)
        self.audit_rng = np.random.RandomState()
        self.records = []
        self.last = None

    def sample_her_transitions(self, episodes, batch_size):
        # The repository uses global np.random. Isolate its stream from the environment.
        original_state = np.random.get_state()
        state = self.rng.get_state()
        np.random.set_state(state)
        try:
            batch = self.sampler.sample_her_transitions(episodes, batch_size)
            self.rng.set_state(np.random.get_state())
        finally:
            np.random.set_state(original_state)

        horizon = episodes['actions'].shape[1]
        self.audit_rng.set_state(state)
        episode = self.audit_rng.randint(0, len(episodes['actions']), batch_size)
        step = self.audit_rng.randint(horizon, size=batch_size)
        relabeled = self.audit_rng.uniform(size=batch_size) < self.sampler.future_p
        offset = (self.audit_rng.uniform(size=batch_size) * (horizon - step)).astype(int)
        future = step + 1 + offset
        assert np.all((future > step) & (future <= horizon))
        for key in episodes.keys() - {'g'}:
            assert np.array_equal(batch[key], episodes[key][episode, step]), key
        goals = episodes['g'][episode, step].copy()
        goals[relabeled] = episodes['ag'][episode[relabeled], future[relabeled]]
        assert np.array_equal(batch['g'], goals)
        reward = self.sampler.reward_func(batch['ag_next'], goals, None)
        original_reward = self.sampler.reward_func(
            batch['ag_next'], episodes['g'][episode, step], None)
        assert np.array_equal(batch['r'][:, 0], reward)
        assert np.array_equal(reward[~relabeled], original_reward[~relabeled])
        self.last = dict(batch_size=batch_size, relabeled=int(relabeled.sum()),
                         relabeled_reward_zero=int(np.count_nonzero(relabeled & (reward == 0))),
                         original_target_zero=int(np.count_nonzero(original_reward == 0)),
                         unrelabeled_reward_zero=int(np.count_nonzero(~relabeled & (reward == 0))))
        future[~relabeled] = -1
        self.records.append(np.column_stack((episode, step, future, reward, original_reward)).astype(np.int16))
        return batch


def repository_buffer(dims, cfg, sampler):
    return HerReplayBuffer(
        env_params=dict(dims, achieved_goal=dims['goal'], max_timesteps=50),
        buffer_size=cfg['experiment_her']['buffer_capacity'],
        batch_size=cfg['batch_size'], sampler=sampler)


def to_episode(data, start, stop):
    return AttrDict(
        obs=np.concatenate((data['obs'][start:start+1], data['obs_next'][start:stop]))[None],
        ag=np.concatenate((data['ag'][start:start+1], data['ag_next'][start:stop]))[None],
        g=data['g'][None, start:stop], actions=data['actions'][None, start:stop],
        dones=data['dones'][None, start:stop])


def weights_digest(model):
    digest = sha256()
    for key, tensor in sorted(model.items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

"""Local adapter for the existing SurRoL task and DDPG class."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import inspect
import json
import random
import sys

import gym
import numpy as np
import pybullet as bullet
import torch

STAGE = Path(__file__).resolve().parent
PROJECT = STAGE.parent / 'SurRoL_code/Benchmark/state_based'
RL = PROJECT / 'rl'
sys.path[:0] = [str(RL), str(PROJECT)]
import surrol.gym  # noqa: E402, F401  — task registration
from agents.ddpg import DDPG  # noqa: E402


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def digest(path):
    with path.open('rb') as stream:
        hasher = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def parameter_vector(module):
    return torch.cat([p.detach().cpu().flatten() for p in module.parameters()])


def initialize(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def reset(env, seed):
    # The registered NeedleReach uses global NumPy for needle XY and yaw.
    np.random.seed(seed)
    env.seed(seed)
    return env.reset()


def forbid_oracle(env):
    def fail(*args, **kwargs):
        raise RuntimeError('Oracle must not be called in training or model inference')

    env.unwrapped.get_oracle_action = fail


def dimensions(env, obs):
    return {'obs': int(obs['observation'].size), 'goal': int(obs['desired_goal'].size),
            'act': int(env.action_space.shape[0]), 'max_action': float(env.action_space.high[0])}


def make_agent(env, cfg, dims):
    assert Path(inspect.getfile(DDPG)).resolve() == RL / 'agents/ddpg.py'
    agent = DDPG(dict(dims, act_rand_sampler=env.action_space.sample),
                 sampler=None, agent_cfg=SimpleNamespace(**cfg['agent']))
    assert agent.sampler is None
    return agent


def save_checkpoint(path, agent, config, dims, probe, updates, steps):
    torch.save({
        'algorithm': 'SurRoL DDPG', 'config_json': json.dumps(config),
        'dimensions_json': json.dumps(dims),
        'model': agent.state_dict(),
        'normalizers': {key: {'mean': torch.tensor(norm.mean), 'std': torch.tensor(norm.std)}
                        for key, norm in [('observation', agent.o_norm), ('goal', agent.g_norm)]},
        'probe': {key: torch.tensor(value) for key, value in probe.items()},
        'probe_action': torch.tensor(agent.get_action(probe, noise=False)),
        'optimizer_updates': updates, 'environment_steps': steps,
    }, str(path))


def environment_facts(env, dims):
    u = env.unwrapped
    return {'id': env.spec.id, 'entry_point': env.spec.entry_point,
            'class': type(u).__module__ + '.' + type(u).__name__, 'dimensions': dims,
            'action_low': env.action_space.low.tolist(), 'action_high': env.action_space.high.tolist(),
            'max_episode_steps': env.spec.max_episode_steps,
            'episode_end': 'Gym TimeLimit. Native success does not terminate the episode.',
            'distance_threshold_bullet_units': float(u.distance_threshold),
            'distance_threshold_unscaled_m': float(u.distance_threshold / u.SCALING),
            'control_interval_s': float(u._duration),
            'physics_dt_s': float(bullet.getPhysicsEngineParameters()['fixedTimeStep']),
            'scale': float(u.SCALING), 'jaw_blocked': bool(u.block_gripper),
            'yaw_forced_zero_in_task': True, 'native_reward': '0 on success, -1 otherwise'}

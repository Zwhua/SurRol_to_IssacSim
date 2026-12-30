"""Replay the recorded actions from the first successful training episode."""
import json
from pathlib import Path

import imageio.v2 as imageio

from common import dump, forbid_oracle, gym, initialize, np, reset
from evaluate import layout
from record import overlay


def main():
    cfg = json.loads(Path('configs/protocol.json').read_text())
    folder = Path('logs') / f'seed_{cfg["train_seeds"][0]}'
    summary = json.loads((folder / 'summary.json').read_text())
    first_hit = summary['first_success_reward_step']
    if first_hit is None:
        return

    indices = slice((first_hit - 1) // 50 * 50, (first_hit - 1) // 50 * 50 + 50)
    with np.load(folder / 'online_replay.npz', allow_pickle=False) as replay:
        episode = {key: replay[key][indices] for key in ('episode_seed', 'actions', 'ag_next', 'g', 'r', 'native_success')}
    seed = int(episode['episode_seed'][0, 0])
    initialize(seed, cfg['torch_threads'])
    env = gym.make(cfg['env'], render_mode='rgb_array')
    try:
        forbid_oracle(env)
        obs = reset(env, seed)
        initial = layout(env, obs)
        scale = 1000 / env.unwrapped.SCALING
        errors = []
        with imageio.get_writer('videos/training_first_hit_replay.mp4', fps=cfg['video_fps'], codec='libx264') as video:
            start_error = float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) * scale)
            video.append_data(overlay(env.render('rgb_array'), 'replay', seed, 0, start_error, False))
            for index, action in enumerate(episode['actions']):
                obs, reward, done, info = env.step(action.copy())
                success = bool(info['is_success'])
                np.testing.assert_allclose(obs['achieved_goal'], episode['ag_next'][index], rtol=0, atol=1e-7)
                np.testing.assert_array_equal(obs['desired_goal'], episode['g'][index])
                assert reward == episode['r'][index, 0] and success == bool(episode['native_success'][index, 0])
                error = float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) * scale)
                errors.append(error)
                video.append_data(overlay(env.render('rgb_array'), 'replay', seed, index + 1, error, success))
        assert done and len(errors) == 50
        dump(Path('evaluation/video_training_first_hit.json'), dict(
            seed=seed, initial=initial, first_training_hit=first_hit,
            success_steps=(np.flatnonzero(episode['native_success']) + 1).tolist(), errors_mm=errors))
    finally:
        env.close()


if __name__ == '__main__':
    main()

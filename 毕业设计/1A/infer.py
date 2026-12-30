"""Load a saved checkpoint in a fresh process and record deterministic inference."""
from pathlib import Path
import json
import os
import sys

import imageio.v2 as imageio
from PIL import Image, ImageDraw

from common import (digest, dimensions, dump, forbid_oracle, gym, initialize,
                    make_agent, np, reset, torch)


def overlay(rgb, label, seed, step, error_mm, success):
    im = Image.fromarray(rgb).convert('RGB')
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, im.width, 39), fill=(20, 28, 42))
    draw.text((8, 6), f'1A | {label.upper()} DDPG ACTOR | NeedleReachRL-v0', fill='white')
    draw.text((8, 21), f'seed {seed}   step {step:02d}   error {error_mm:6.2f} mm   native success: {int(success)}',
              fill=(214, 236, 249))
    return np.asarray(im)


def main(out, label):
    assert label in ('initial', 'trained')
    ckpt_path = out / (label + '.pt')
    checkpoint = torch.load(str(ckpt_path), map_location='cpu', weights_only=True)
    cfg = json.loads((out / 'config.json').read_text())
    assert json.loads(checkpoint['config_json']) == cfg and checkpoint['algorithm'] == 'SurRoL DDPG'
    initialize(cfg['inference_seeds'][0], cfg['torch_threads'])
    env = gym.make(cfg['env'], render_mode='rgb_array')
    try:
        forbid_oracle(env)
        probe_obs = reset(env, cfg['inference_seeds'][0])
        dims = dimensions(env, probe_obs)
        assert dims == json.loads(checkpoint['dimensions_json'])
        agent = make_agent(env, cfg, dims)
        agent.load_state_dict(checkpoint['model'], strict=True)
        for key, norm in [('observation', agent.o_norm), ('goal', agent.g_norm)]:
            state = checkpoint['normalizers'][key]
            norm.mean, norm.std = state['mean'].numpy().copy(), state['std'].numpy().copy()
        agent.eval().requires_grad_(False)
        probe = {name: tensor.numpy() for name, tensor in checkpoint['probe'].items()}
        action_error = float(np.max(np.abs(agent.get_action(probe, noise=False) - checkpoint['probe_action'].numpy())))
        assert action_error <= 1e-7
        snapshots = {name: tensor.detach().cpu().clone() for name, tensor in agent.state_dict().items()}
        norms = [(n.mean.copy(), n.std.copy()) for n in (agent.o_norm, agent.g_norm)]
        rows = []
        with torch.no_grad():
            for i, seed in enumerate(cfg['inference_seeds']):
                obs = reset(env, seed)
                trace = []
                scale = 1000.0 / env.unwrapped.SCALING
                init_goal = obs['desired_goal'].tolist()
                init_achieved = obs['achieved_goal'].tolist()
                initial_distance_mm = float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) * scale)
                writer = imageio.get_writer(str(out / (label + '.mp4')), fps=cfg['video_fps'], codec='libx264') if i == 0 else None
                try:
                    if writer:
                        writer.append_data(overlay(env.render('rgb_array'), label, seed, 0, initial_distance_mm,
                                                   initial_distance_mm < env.unwrapped.DISTANCE_THRESHOLD * 1000))
                    for step in range(1, env.spec.max_episode_steps + 1):
                        action = agent.get_action(obs, noise=False)
                        obs, reward, done, info = env.step(action.copy())
                        err = float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) * scale)
                        success = bool(info['is_success'])
                        trace.append({'step': step, 'action': action.tolist(), 'observation': obs['observation'].tolist(),
                                      'achieved_goal': obs['achieved_goal'].tolist(), 'desired_goal': obs['desired_goal'].tolist(),
                                      'error_mm': err, 'reward': float(reward), 'native_success': success, 'done': bool(done)})
                        if writer:
                            writer.append_data(overlay(env.render('rgb_array'), label, seed, step, err, success))
                        if done:
                            break
                    assert done and step == env.spec.max_episode_steps
                finally:
                    if writer:
                        writer.close()
                dump(out / f'{label}_trace_{seed}.json', trace)
                rows.append({'seed': seed, 'steps': step, 'initial_goal': init_goal,
                             'initial_achieved_goal': init_achieved, 'initial_error_mm': initial_distance_mm,
                             'final_error_mm': trace[-1]['error_mm'], 'minimum_error_mm': min(x['error_mm'] for x in trace),
                             'ever_native_success': any(x['native_success'] for x in trace),
                             'final_native_success': trace[-1]['native_success'],
                             'return': sum(x['reward'] for x in trace)})
                print(json.dumps(rows[-1]), flush=True)
        assert all(torch.equal(tensor, snapshots[name]) for name, tensor in agent.state_dict().items())
        for norm, (mean, std) in zip((agent.o_norm, agent.g_norm), norms):
            np.testing.assert_array_equal(norm.mean, mean)
            np.testing.assert_array_equal(norm.std, std)
        dump(out / (label + '_inference.json'), {
            'pid': os.getpid(), 'model_sha256': digest(ckpt_path), 'label': label,
            'gradient_updates': 0, 'exploration_noise': False, 'oracle_blocked': True,
            'state_unchanged_after_inference': True, 'probe_action_max_error': action_error,
            'video_seed': cfg['inference_seeds'][0], 'episodes': rows,
        })
    finally:
        env.close()


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])

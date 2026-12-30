"""Cross-check saved evidence for phase 1A."""
from pathlib import Path
import json
import subprocess
import sys

from common import STAGE, digest, dump, np, torch


def main(out):
    def read(name):
        return json.loads((out / (name + '.json')).read_text())

    cfg, train, manifest = read('config'), read('training_summary'), read('manifest')
    assert digest(out / 'config.json') == manifest['config_sha256']
    assert all(digest(STAGE.parent / k) == value for k, value in manifest['source_and_asset_sha256'].items())
    horizon = manifest['task']['max_episode_steps']
    total = cfg['episodes'] * horizon
    warmup = cfg['random_warmup_episodes'] * horizon
    update_count = (cfg['episodes'] - cfg['random_warmup_episodes']) * cfg['updates_per_episode']
    updates = read('updates')
    assert len(updates) == train['optimizer_update_pairs'] == update_count
    assert train['rewritten_goals'] == train['demonstration_transitions'] == 0 and train['oracle_blocked']
    assert all(np.isfinite([row['actor_loss'], row['critic_loss']]).all() for row in updates)
    sample_indices = np.load(str(out / 'sample_indices.npy'), allow_pickle=False)
    assert sample_indices.shape == (update_count, cfg['batch_size']) and sample_indices.min() >= 0
    assert all(indices.max() < row['buffer_size'] for indices, row in zip(sample_indices, updates))
    loss = read('first_update_loss_check')
    assert loss['uses_sampled_native_rewards']
    for name in ('actor_loss', 'critic_loss'):
        np.testing.assert_allclose(loss['observed'][name], loss['expected'][name], rtol=1e-6, atol=1e-8)
    with np.load(str(out / 'online_replay.npz'), allow_pickle=False) as r:
        assert train['environment_steps'] == len(r['r']) == total
        assert all(np.isfinite(r[key]).all() for key in r.files)
        np.testing.assert_array_equal(r['r'], r['native_success'] - 1)
        assert r['actor_with_noise'][:warmup].sum() == 0 and r['actor_with_noise'][warmup:].sum() == total - warmup
        np.testing.assert_allclose(r['actions'][warmup:], r['actor_raw'][warmup:] + r['exploration_delta'][warmup:])
        noise_count = int(np.any(r['exploration_delta'][warmup:] != 0, axis=1).sum())
        assert noise_count > 0 and np.max(np.abs(r['actions'])) <= 1
        assert np.array_equal(r['dones'].astype(bool), r['time_limit'].astype(bool))
        assert np.where(r['dones'][:, 0])[0].tolist() == list(range(horizon - 1, total, horizon))
        common_episode = (r['dones'][:-1, 0] == 0)
        np.testing.assert_array_equal(r['obs_next'][:-1][common_episode], r['obs'][1:][common_episode])
        np.testing.assert_array_equal(r['g'][:-1][common_episode], r['g'][1:][common_episode])
        assert not set(r['episode_seed'][:, 0]) & set(cfg['inference_seeds'])
    initial = torch.load(str(out / 'initial.pt'), map_location='cpu', weights_only=True)
    trained = torch.load(str(out / 'trained.pt'), map_location='cpu', weights_only=True)
    assert initial['optimizer_updates'] == initial['environment_steps'] == 0
    assert trained['optimizer_updates'] == update_count and trained['environment_steps'] == total
    for prefix in ('actor', 'critic'):
        params = [k for k in initial['model'] if k.startswith(prefix + '.')]
        assert params and any(not torch.equal(initial['model'][k], trained['model'][k]) for k in params)
    summaries = {label: read(label + '_inference') for label in ('initial', 'trained')}
    assert len({train['pid']} | {result['pid'] for result in summaries.values()}) == 3
    video_info = {}
    for label, info in summaries.items():
        assert info['model_sha256'] == digest(out / (label + '.pt'))
        assert info['gradient_updates'] == 0 and info['state_unchanged_after_inference']
        assert not info['exploration_noise'] and info['oracle_blocked'] and info['probe_action_max_error'] <= 1e-7
        assert [r['seed'] for r in info['episodes']] == cfg['inference_seeds']
        for row in info['episodes']:
            trace = read('{}_trace_{}'.format(label, row['seed']))
            assert len(trace) == horizon and trace[-1]['done']
        ffprobe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                          '-show_entries', 'stream=codec_name,nb_frames,width,height,duration',
                                          '-of', 'json', str(out / (label + '.mp4'))])
        video, = json.loads(ffprobe)['streams']
        assert video['codec_name'] == 'h264' and int(video['nb_frames']) == horizon + 1
        video_info[label] = video
    for a, b in zip(summaries['initial']['episodes'], summaries['trained']['episodes']):
        for key in ('initial_goal', 'initial_achieved_goal'):
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-12)
    result = {'stage': '1A', 'engineering_checks_passed': True, 'environment_steps': total,
              'optimizer_update_pairs': update_count, 'nonzero_exploration_steps': noise_count,
              'inference_episodes_per_model': len(cfg['inference_seeds']), 'video': video_info,
              'source_files_and_assets_verified': len(manifest['source_and_asset_sha256']),
              'scope': 'Training/inference engineering check. Stage 1B learning-performance gate has not been run.'}
    dump(out / 'verification.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))

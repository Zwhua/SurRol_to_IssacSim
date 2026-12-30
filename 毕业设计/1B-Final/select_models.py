"""Freeze model selection from validation comparisons before test layouts are opened."""
from pathlib import Path
import json

from common import digest, torch
from her_replay import weights_digest
from evaluate_final import CONFIG, read

STEPS=(5000,10000,15000,20000)


def exclusive_json(path, data):
    with Path(path).open('x') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def selection_order(step, result):
    return (-result['final_success'],-result['hold_last5'],result['median_final_mm'],step)


def checkpoint_info(path, expected_step):
    ckpt=torch.load(str(path),map_location='cpu',weights_only=True)
    assert ckpt['environment_steps']==expected_step
    assert all(torch.isfinite(t).all().item() for t in ckpt['model'].values())
    normals={}
    for key, pairs in ckpt['normalizers'].items():
        assert all(torch.isfinite(t).all().item() for t in pairs.values())
        assert (pairs['std']>0).all().item()
        normals[key]={k:v.tolist() for k,v in pairs.items()}
    return dict(path=str(path),sha256=digest(path),weights_sha256=weights_digest(ckpt['model']),
                step=expected_step,normalizers=normals)


def main():
    cfg=read(CONFIG)
    reference=read('../1B/evaluation/baseline_untrained.json')
    layouts=[row['layout']['signature'] for row in reference['rows']]
    models={}
    for seed in cfg['train_seeds']:
        name=f'seed_{seed}'
        logs=Path('logs')/name
        folder=Path('checkpoints')/name
        summary=read(logs/'summary.json')
        assert summary['seed']==seed and summary['protocol_sha256']==digest(CONFIG)
        assert summary['environment_steps']==cfg['train_budget']
        assert summary['actor_updates']==summary['critic_updates']==15200
        assert all(summary['parameter_changes'].values())
        results={}
        for step in STEPS:
            result=read(f'evaluation/{name}_step_{step:06d}.json')
            assert [row['seed'] for row in result['rows']]==cfg['validation_seeds']
            assert [row['layout']['signature'] for row in result['rows']]==layouts
            ckpt=folder/f'step_{step:06d}.pt'
            assert result['checkpoint_sha256']==digest(ckpt)
            results[step]={k:result[k] for k in ('trials','final_success','hold_last5','median_final_mm')}
        best=min(results,key=lambda step:selection_order(step,results[step]))
        models[str(seed)]=dict(initial=checkpoint_info(folder/'step_000000.pt',0),
                               selected=checkpoint_info(folder/f'step_{best:06d}.pt',best),
                               validation=results)
    initial_hashes={m['initial']['weights_sha256'] for m in models.values()}
    assert len(initial_hashes)==len(cfg['train_seeds'])
    assert read('../1B-HER/logs/seed_71251/initial_weight_check.json')['her_sha256'] not in initial_hashes
    exclusive_json('evaluation/selection.json',dict(protocol_sha256=digest(CONFIG),selection_rule=cfg['acceptance']['model_order'],models=models))
    print('Frozen validation-only checkpoints:',{seed:m['selected']['step'] for seed,m in models.items()})


if __name__=='__main__':
    main()

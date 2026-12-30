"""Open held-out reset seeds only after validation model selection is frozen."""
from hashlib import sha256
import json
from pathlib import Path

from common import digest, gym, initialize, np, reset
from evaluate_final import CONFIG, layout, read
from select_models import exclusive_json


def state_signature(scene):
    inputs={key:np.round(scene[key],8).tolist() for key in ('observation','achieved_goal','desired_goal')}
    return sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()


def main():
    cfg=read(CONFIG)
    selection=Path('evaluation/selection.json')
    assert read(selection)['protocol_sha256']==digest(CONFIG)
    seen=set()
    seen_states=set()
    training_seeds=set()
    def add_training(path):
        with Path(path).open() as stream:
            for line in stream:
                row=json.loads(line)
                scene=row['initial']
                seen.add(scene['signature'])
                seen_states.add(state_signature(scene))
                training_seeds.add(row['seed'])
    for seed in cfg['train_seeds']:
        add_training(f'logs/seed_{seed}/episodes.jsonl')
    formal_count=len(seen)
    formal_state_count=len(seen_states)
    add_training('../1B/logs/seed_71251/episodes.jsonl')
    add_training('../1B-HER/logs/seed_71251/episodes.jsonl')
    validation=read('../1B/evaluation/baseline_untrained.json')
    for row in validation['rows']:
        scene=row['layout']
        seen.add(scene['signature'])
        seen_states.add(state_signature(scene))
    assert not set(cfg['test_seeds']) & (training_seeds | set(cfg['validation_seeds']))
    layouts={}
    initialize(0,cfg['torch_threads'])
    env=gym.make(cfg['env'])
    try:
        for seed in cfg['test_seeds']:
            scene=layout(env,reset(env,seed))
            signature=scene['signature']
            state=state_signature(scene)
            assert signature not in seen and state not in seen_states
            seen.add(signature)
            seen_states.add(state)
            layouts[str(seed)]={**scene,'state_signature':state}
    finally:
        env.close()
    assert len(layouts)==100
    exclusive_json('evaluation/test_layout_gate.json',dict(
        selection_sha256=digest(selection),formal_training_unique_layouts=formal_count,
        formal_training_unique_state_vectors=formal_state_count,validation_layouts=30,
        test_unique_layouts=len(layouts),test_training_validation_overlap=0,layouts=layouts))
    print('100 unseen reset layouts checked; policy testing can begin.')


if __name__=='__main__':
    main()

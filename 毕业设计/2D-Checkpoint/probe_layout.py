"""Probe existing task sources without changing the repository registry."""
from importlib.util import find_spec
from pathlib import Path

from common import dimensions, dump, gym, initialize, make_agent, np, reset
from instrument import STAGES, episode_summary, layout, sample
from verify_train import CONFIG, read


def main():
    config = read(CONFIG)
    initialize(660001, config['torch_threads'])
    standard = 'NeedlePick-v0'
    registered = gym.spec(standard).entry_point
    try:
        env = gym.make(standard)
    except ImportError as error:
        standard_result = dict(entry_point=registered, runnable=False, error=str(error), error_type=type(error).__name__)
    else:
        env.close()
        standard_result = dict(entry_point=registered, runnable=True)
    variant = 'NeedlePickRandomSourceProbe-v0'
    source = 'surrol.tasks.needle_pick_RL:NeedlePickRL'
    gym.register(id=variant, entry_point=source, max_episode_steps=50)
    seeds = list(range(660001, 660009)) + [660001]
    rows = []
    for seed in seeds:
        with_environment = gym.make(variant)
        try:
            env = with_environment
            observation = reset(env, seed)
            assert env.unwrapped._activated == -1 and env.unwrapped._contact_constraint is None
            init = layout(env, observation)
            dims = dimensions(env, observation)
            actor = make_agent(env, config, dims).eval().requires_grad_(False)
            actor_action = actor.get_action(observation, noise=False)
            assert actor_action.shape == env.action_space.shape and np.isfinite(actor_action).all()
            trace, achieved, prior = [], [], None
            for step in range(1, 51):
                action = env.get_oracle_action(observation)
                observation, reward, done, info = env.step(action.copy())
                assert done == (step == 50)
                native = bool(info['is_success'])
                assert reward == int(native) - 1
                data = sample(env, observation, action, step, float(reward), native, prior)
                prior = data['constraint']
                trace.append(data)
                achieved.append(observation['achieved_goal'])
            goals = np.asarray(achieved)
            recomputed = env.unwrapped.compute_reward(goals[1:], goals[:-1], None)
            expected = (np.linalg.norm(goals[1:] - goals[:-1], axis=1) < .025).astype(np.float32) - 1.
            np.testing.assert_array_equal(recomputed, expected)
            rows.append(dict(seed=seed, layout=init, trace=trace, **episode_summary(trace)))
        finally:
            with_environment.close()
    assert rows[0] == rows[-1]
    distinct = rows[:-1]
    replace = {
        'entry_point': source,
        'fixed_registered_entry_point': gym.spec('NeedlePickRL-v0').entry_point,
        'registered_for_this_process_only': variant,
        'dvrk_installed': find_spec('dvrk') is not None,
        'standard': standard_result,
        'dimensions': dims,
        'unique_layouts': len({row['layout']['signature'] for row in distinct}),
        'seed_repeat_exact': rows[0] == rows[-1],
        'episodes': len(distinct),
        'stage_counts': {k:sum(row['stages'][k] for row in distinct) for k in STAGES},
        'final_native': sum(row['final_native'] for row in distinct),
        'vectorized_reward_matches': True,
        'actor_interface_works': True,
        'rows': rows,
    }
    dump(Path('evaluation/random_layout_probe.json'), replace)
    print({k:v for k,v in replace.items() if k!='rows'}, flush=True)


if __name__ == '__main__':
    main()

import json
from pathlib import Path
import sys
from physics_only import open_app


def checks(out):
    import numpy as np
    from needle_reach import NeedleReach
    env = NeedleReach()
    try:
        traces = []
        for magnitude in (4.0, 1.0):
            obs, _ = env.reset(seed=78122)
            assert env.action_space.shape == (5,)
            assert env.observation_space.contains(obs)
            trace = [np.concatenate(list(obs.values()))]
            for step in range(50):
                action = np.array([magnitude, -magnitude, 0, magnitude, magnitude])
                obs, reward, terminated, truncated, info = env.step(action)
                assert env.observation_space.contains(obs)
                assert not terminated and truncated == (step == 49)
                assert reward == int(info["is_success"]) - 1
                trace.append(np.concatenate(list(obs.values())))
            for key, value in obs.items():
                np.testing.assert_array_equal(info["terminal_observation"][key], value)
            try:
                env.step(action)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Accepted step after horizon")
            traces.append(trace)
        error = np.max(np.abs(np.array(traces[0]) - np.array(traces[1])), axis=0)
        achieved = np.array([[0.0249, 0, 0], [0.025, 0, 0], [0.0251, 0, 0]])
        rewards = env.compute_reward(achieved, np.zeros((3, 3)))
        np.testing.assert_array_equal(rewards, [0, -1, -1])
        (out/"contract.json").write_text(json.dumps(dict(boundary_rewards=rewards.tolist(),
            repeat_max_per_channel=error.tolist(), physics_steps=env.physical_steps, seed=78122), indent=2))
        if np.max(error) > 0.001:
            raise AssertionError("Repeated seed or clipped action diverged")
    finally:
        env.close()


if __name__ == "__main__":
    app = open_app()
    try:
        checks(Path(sys.argv[1]))
    finally:
        app.close()


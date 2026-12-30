"""Runtime C1 action, fixed-layout reset, and terminal contracts."""
import json
from pathlib import Path
import sys

from needle_pick import NeedlePick, np, open_app


def run(out):
    env=NeedlePick(lambda event:None)
    try:
        traces=[]
        resets=[]
        for seed, scale in ((801,4.0),(802,1.0),(801,1.0)):
            obs,reset=env.reset(seed=seed)
            resets.append(reset)
            rows=[np.concatenate(list(obs.values()))]
            for step in range(50):
                a=np.array([scale,-scale,scale,scale,scale])
                obs,r,term,trunc,info=env.step(a)
                assert env.observation_space.contains(obs)
                assert not term and trunc==(step==49)
                rows.append(np.concatenate(list(obs.values())))
            assert all(np.array_equal(obs[k],info["terminal_observation"][k]) for k in obs)
            try:
                env.step(a)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Accepted step after truncation")
            traces.append(np.array(rows))
        clipping_error=float(np.abs(traces[0]-traces[2]).max())
        seed_error=float(np.abs(traces[1][0]-traces[2][0]).max())
        (out/"contract.json").write_text(json.dumps(dict(clipping_max_abs_error=clipping_error,
            different_seed_initial_error=seed_error,resets=resets,physical_steps=env.total_physical_steps),indent=2))
        assert clipping_error<1e-4 and seed_error<1e-4
    finally:
        env.close()


if __name__=="__main__":
    out=Path(sys.argv[1])
    del sys.argv[1:]
    app=open_app()
    try:
        run(out)
    finally:
        app.close()


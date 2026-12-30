"""Replay a real Isaac control prefix for each one-action intervention."""
import json
from pathlib import Path
import sys
import time

from dataset import PROTOCOL, ROOT, vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lp2"))
from evaluate_lp2 import NeedlePick, actor_at, available_mib, np, open_app


def snapshot(env):
    eef = env.eef_pose()
    needle = env.needle.get_transforms()[0]
    joint = env.stage.GetPrimAtPath("/World/LP1NeedleGrasp")
    joint_fields = {}
    if joint.IsValid():
        for name in ("physics:jointEnabled", "physics:localPos0", "physics:localPos1",
                     "physics:localRot0", "physics:localRot1"):
            joint_fields[name] = str(joint.GetAttribute(name).Get())
    state = dict(q=env.robot.get_dof_positions()[0].tolist(), qd=env.robot.get_dof_velocities()[0].tolist(),
                 q_target=env.q_target[0].tolist(), jaws=list(env.jaws), eef_position=eef[:3].tolist(),
                 eef_rotation=eef[3:].tolist(), needle_position=needle[:3].tolist(),
                 needle_rotation=needle[3:].tolist(), needle_velocity=env.needle.get_velocities()[0].tolist(),
                 contacts=[bool(x) for x in env.touches()], grasp=bool(env.grasp.exists),
                 constraint=joint_fields, pairs=[list(pair) for pair in sorted(env.pairs)],
                 impulses=[list(np.ravel(env.pairs[pair])) for pair in sorted(env.pairs)])
    if hasattr(env.robot, "get_link_velocities"):
        state["link_velocity"] = env.robot.get_link_velocities()[0, env.eef].tolist()
    return state


def disparity(reference, actual):
    deltas = {}
    limits = PROTOCOL["replay_tolerance"]
    for field in limits:
        if field not in actual or field not in reference:
            deltas[field] = None
            continue
        first, second = np.asarray(reference[field]), np.asarray(actual[field])
        diff = max(abs(first - second))
        if field.endswith("rotation"):
            diff = 2 * np.arccos(np.clip(abs(np.dot(first, second) /
                           (np.linalg.norm(first) * np.linalg.norm(second))), 0, 1))
        deltas[field] = float(diff)
    deltas["q_target"] = float(max(abs(np.subtract(reference["q_target"], actual["q_target"]))))
    for field in ("contacts", "grasp", "pairs"):
        deltas[field] = reference[field] == actual[field]
    # Compare joint existence/enable state and compare attachment anchors numerically below.
    c0, c1 = reference["constraint"], actual["constraint"]
    deltas["constraint"] = c0.keys() == c1.keys() and c0.get("physics:jointEnabled") == c1.get("physics:jointEnabled")
    for field in c0.keys() & c1.keys():
        if field == "physics:jointEnabled":
            continue
        def numbers(value):
            import re
            return [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", value)]
        a, b = numbers(c0[field]), numbers(c1[field])
        deltas["constraint"] &= (len(a) == len(b) and
            (not a or max(abs(np.subtract(a,b))) <= (0.002 if "Rot" in field else 0.0001)))
    imp0, imp1 = reference["impulses"], actual["impulses"]
    deltas["impulse_l1"] = (float(sum(abs(sum(a) - sum(b)) for a,b in zip(imp0,imp1)))
                            if deltas["pairs"] else None)
    reliable = all(deltas[k] is not None and deltas[k] <= v for k, v in limits.items())
    reliable &= all(deltas[k] for k in ("contacts", "grasp", "pairs", "constraint"))
    reliable &= deltas["q_target"] <= limits["q"]
    return deltas, bool(reliable)


def replay(env, seed, prefix, prelude):
    obs, reset = env.reset(seed=seed)
    for action in prelude:
        obs, _, _, _, _ = env.step(action)
    env.episode_step = 0
    reset["prelude_actions"] = prelude
    info = {}
    for action in prefix:
        obs, _, _, _, info = env.step(action)
    return obs, reset, info


def actual_phase(info):
    if info.get("stable"):
        return "hold"
    if info.get("grasp_constraint_exists"):
        return "transport"
    if info.get("approach") or info.get("aligned"):
        return "close"
    return "approach"


def run(out, mode):
    t0 = actor_at(ROOT/"runs/lp1/frozen-policies/ddpgbc_72411.npz")
    t2 = actor_at(ROOT/"runs/lp2/ddpgbc-t2.npz")
    start = time.perf_counter()
    low = 0
    branches = count = 0
    def write(f,row):
        f.write(json.dumps(row, default=lambda v:v.tolist(), allow_nan=False) + "\n")

    with (out/"resources.jsonl").open("x", buffering=1) as resources, (
            out/"branches.jsonl").open("x", buffering=1) as data, (
            out/"steps.jsonl").open("x", buffering=1) as traces:
        env = NeedlePick(lambda row: None)
        completed_physics=0
        def fresh_stage():
            nonlocal env, completed_physics
            if mode=="paired-fresh":
                completed_physics+=env.total_physical_steps
                env.close()
                env=NeedlePick(lambda row: None)
        def boundary(label):
            nonlocal low
            mem = available_mib()
            write(resources, dict(label=label, free_mib=mem, warning=mem<1536,
                                  elapsed_s=time.perf_counter()-start, physical_steps=completed_physics+env.total_physical_steps))
            low = low+1 if mem<1024 else 0
            if low>=2:
                raise MemoryError("Two consecutive episode boundaries below one GiB")
        try:
            if mode == "development":
                for seed in PROTOCOL["new_data_seeds"]:
                    boundary(seed)
                    obs, reset = env.reset(seed=seed)
                    rng = np.random.RandomState(seed)
                    perturb = np.r_[rng.uniform(-1,1,4)*np.array([.24,.24,.13,.1]), .5]
                    for _ in range(2):
                        obs, _, _, _, _ = env.step(perturb)
                    env.episode_step = 0
                    reset["prelude_actions"] = [perturb.tolist()]*2
                    write(traces, dict(seed=seed,step=0, observation=obs, reset=reset))
                    for step in range(1,51):
                        action = t0(obs)
                        obs,r,term,trunc,info = env.step(action)
                        write(traces, dict(seed=seed,step=step,observation=obs,action=action,
                                           reward=r,terminated=term,truncated=trunc,**info))
                    count += 1
            else:
                planned = PROTOCOL[{"paired-fresh":"fresh_prefixes","paired-clean":"clean_prefixes"}.get(mode,"anchor_prefixes")]
                for phase, lengths in planned.items():
                    for length in lengths:
                        index = count+{"paired-clean":100,"paired-fresh":200}.get(mode,0)
                        seed = PROTOCOL["anchor_seed_base"]+index
                        boundary(f"{seed}-prefix")
                        rng = np.random.RandomState(seed)
                        shift = np.r_[rng.uniform(-1,1,4)*PROTOCOL["anchor_prelude_scale"],.5]
                        prelude = [] if mode in ("paired-clean","paired-fresh") else [shift.tolist()]*2
                        fresh_stage()
                        obs, _, _ = replay(env, seed, [], prelude)
                        prefix = []
                        for _ in range(length):
                            action = t0(obs)
                            prefix.append(action)
                            obs, _, _, _, _ = env.step(action)
                        reference = snapshot(env)
                        branch_records = []
                        for key in ("T0", "T0-repeat", "Oracle", "T2", "perturb"):
                            boundary(f"{seed}-{key}")
                            fresh_stage()
                            obs, reset, info = replay(env, seed, prefix, prelude)
                            current = snapshot(env)
                            label = actual_phase(info)
                            deltas, reliable = disparity(reference, current)
                            sample = dict(anchor=index, layout=("fixed" if mode in ("paired-clean","paired-fresh") else str(seed)), phase=phase, actual_phase=label, branch=key,
                                          seed=seed, prefix=prefix, reset=reset, state=current, error=deltas,
                                          reliable=reliable and phase==label,
                                          x=vector({k:v.tolist() for k,v in obs.items()}))
                            if key=="Oracle":
                                oracle_index = {"approach":0,"close":2,"transport":3,"hold":3}[label]
                                env.waypoints[:oracle_index] = [None]*oracle_index
                                action = env.oracle(obs)
                            elif key=="T2":
                                action = t2(obs)
                            elif key=="perturb":
                                offset = np.array([.10,-.10,.08,.08,.12])*(-1 if count%2 else 1)
                                action = np.clip(t0(obs)+offset,-1,1)
                            else:
                                action = t0(obs)
                            sample["action"] = action
                            rewards, stable = [], []
                            for transition in range(length,50):
                                if transition>length:
                                    action = t0(obs)
                                obs,r,term,trunc,info = env.step(action)
                                assert not term and trunc==(transition==49)
                                rewards.append(r)
                                stable.append(info["stable"])
                                write(traces, dict(anchor=index,branch=key,step=transition+1,
                                      action=action,observation=obs,reward=r,**info))
                            sample.update(mc=sum(.99**i*r for i,r in enumerate(rewards)), full=all(stable[-5:]),
                                final_mm=float(200*np.linalg.norm(obs["achieved_goal"]-obs["desired_goal"])))
                            branch_records.append(sample)
                            write(data,sample)
                            branches += 1
                        count += 1
            summary = dict(anchors_or_episodes=count, branches=branches,
                           physical_steps=completed_physics+env.total_physical_steps, elapsed_s=time.perf_counter()-start)
            (out/"summary.json").write_text(json.dumps(summary, indent=2))
        finally:
            env.close()


if __name__=="__main__":
    path, mode = sys.argv[1:]
    del sys.argv[1:]
    app = open_app()
    try:
        run(Path(path),mode)
    finally:
        app.close()

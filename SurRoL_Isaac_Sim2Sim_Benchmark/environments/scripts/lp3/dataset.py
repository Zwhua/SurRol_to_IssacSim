"""Build finite-horizon return labels from complete logged Isaac episodes."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/lp3"
PROTOCOL = json.loads((ROOT / "configs/lp3/protocol.json").read_text())
SOURCES = [
    ("runs/lp1/pick-history-01/steps.jsonl", "T0", "ddpgbc_72411"),
    ("runs/lp2/t0-perturbed-01/steps.jsonl", "T0", None),
    ("runs/lp3/t0-development/steps.jsonl", "T0", None),
    ("runs/lp1/pick-demo-01/steps.jsonl", "Oracle", None),
    ("runs/lp2/eval-t1-01/steps.jsonl", "T1", None),
    ("runs/lp2/eval-ddpgbc-t2-01/steps.jsonl", "T2", None),
    ("runs/lp2/eval-ddpgbc-scratch-01/steps.jsonl", "scratch", None),
    ("runs/lp2/eval-c4-hold-01/steps.jsonl", "C4-hold", None),
]


def signature(values, digits=5):
    if isinstance(values, (list, tuple)):
        values = [signature(v, digits) for v in values]
    elif isinstance(values, float):
        return round(values, digits) or 0.
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def vector(observation):
    return observation["observation"] + observation["desired_goal"]


def phases(state, prior):
    if state.get("stable"):
        return "hold"
    if state.get("needle_lifted"):
        return "transport"
    if state.get("grasp_constraint_exists"):
        return "grasp"
    if (state.get("closed") and state.get("approach")) or all(state.get("contacts", [False, False])):
        return "close"
    if state.get("aligned"):
        return "align"
    return "approach"


def collect():
    manifest, transitions, skipped = [], [], []
    trajectory_splits = {}
    for name, policy, selector in SOURCES:
        path = ROOT / name
        if not path.exists():
            skipped.append(dict(source=name, reason="missing"))
            continue
        episodes = defaultdict(list)
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if selector is None or row.get("policy") == selector:
                    episodes[row["seed"]].append(row)
        for seed, rows in episodes.items():
            if [r["step"] for r in rows] != list(range(51)) or not rows[-1].get("truncated"):
                skipped.append(dict(source=name, seed=seed, reason="incomplete_or_missing_truncation"))
                continue
            first = vector(rows[0]["observation"])
            prelude = rows[0].get("reset", {}).get("prelude_actions", [])
            # All deterministic fixed resets share one group, even across policies.
            layout = signature([first, prelude], 4) if prelude else "fixed"
            effective_policy = "T0" if policy == "T0" and not prelude else policy
            held = seed in PROTOCOL["validation_perturb_seeds"] or (
                "t0-development" in name and seed >= PROTOCOL["new_data_seeds"][-3])
            split = ("validation" if held else "train") if effective_policy == "T0" else "reference"
            traj = signature([[vector(r["observation"]), r.get("action"), r.get("reward")] for r in rows], 4)
            if traj in trajectory_splits and trajectory_splits[traj] != split and split != "reference":
                raise ValueError("Trajectory shared between train and validation")
            if split != "reference":
                trajectory_splits[traj] = split
            full = all(row.get("stable", False) for row in rows[-5:])
            episode = dict(source=name, policy=policy, seed=seed, layout=layout,
                           trajectory=traj, split=split, full=full, prelude=prelude)
            episode_rows = []
            value = 0.
            for t in range(49, -1, -1):
                state, result = rows[t:t+2]
                reward = result["reward"]
                value = reward + PROTOCOL["discount"] * value
                assert reward in (-1, 0) and -(1 - .99**(50 - t)) / .01 - 1e-9 <= value <= 0
                prior = rows[max(0,t-1)]
                flags = dict(approach=state.get("approach",False), aligned=state.get("aligned",False),
                    jaw_switch=("closed" in prior and "closed" in state and prior["closed"]!=state["closed"]),
                    both_fingers=all(state.get("contacts",[False,False])),
                    grasp_established=state.get("grasp_constraint_exists",False) and not prior.get("grasp_constraint_exists",False),
                    lifted=state.get("needle_lifted",False),
                    needle_drop=prior.get("needle_lifted",False) and not state.get("needle_lifted",False),
                    constraint_lost=prior.get("grasp_constraint_exists",False) and not state.get("grasp_constraint_exists",False),
                    wrong_close=state.get("closed",False) and not state.get("approach",False) and not state.get("grasp_constraint_exists",False),
                    failed_approach=(not full and not state.get("approach",False) and not state.get("grasp_constraint_exists",False)))
                episode_rows.append(dict(flags=flags,seed=seed, source=name, policy=policy, layout=layout, trajectory=traj,
                    split=split, full=full, t=t, phase=phases(state, rows[max(0,t-1)]),
                    x=vector(state["observation"]), action=result["action"], reward=reward,
                    next_x=vector(result["observation"]), mc=value, grasp=state.get("grasp_constraint_exists", False)))
            manifest.append(episode)
            transitions.extend(reversed(episode_rows))
    train = {row["layout"] for row in manifest if row["split"] == "train"}
    validation = {row["layout"] for row in manifest if row["split"] == "validation"}
    assert train.isdisjoint(validation)
    return manifest, transitions, skipped


def run():
    manifest, transitions, skipped = collect()
    data = OUT / "value-transitions.jsonl"
    with data.open("w") as stream:
        for row in transitions:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    stages = defaultdict(list)
    for row in transitions:
        stages[(row["split"], row["phase"])].append(row)
    coverage = [dict(split=split, phase=phase, n=len(rows), layouts=len({r["layout"] for r in rows}),
                     signatures=len({r["trajectory"] for r in rows}), min_mc=min(r["mc"] for r in rows),
                     max_mc=max(r["mc"] for r in rows)) for (split,phase),rows in sorted(stages.items())]
    event_rows = defaultdict(list)
    for row in transitions:
        for event, present in row["flags"].items():
            if present:
                event_rows[(row["split"],event)].append(row)
    events = [dict(split=split,event=event,n=len(rows),layouts=len({r["layout"] for r in rows}),
                   signatures=len({r["trajectory"] for r in rows})) for (split,event),rows in sorted(event_rows.items())]
    (OUT / "value-manifest.json").write_text(json.dumps(dict(discount=.99, horizon=50, episodes=manifest,
        skipped=skipped, coverage=coverage, events=events, counts=dict(Counter(r["split"] for r in transitions))), indent=2))
    print(json.dumps(dict(counts=Counter(r["split"] for r in transitions), skipped=skipped)))


if __name__ == "__main__":
    run()

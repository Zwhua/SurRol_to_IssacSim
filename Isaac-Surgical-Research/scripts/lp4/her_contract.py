"""Check the original repository HER sampler with actual 50-step Isaac trajectories."""
import ast
import json

from analyze import raw, run as refresh_gate
from layouts import OUT, ROOT, np

# The source sampler is NumPy-only. Isolate that class from replay_buffer's
# unrelated Dataset import so the audit starts neither Torch nor a learner.
source=ROOT.parent/"SurRoL_code/Benchmark/state_based/rl/modules/replay_buffer.py"
parsed=ast.parse(source.read_text())
node=next(n for n in parsed.body if isinstance(n,ast.ClassDef) and n.name=="HERSampler")
scope={"np":np}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),"exec"),scope)
Sampler=scope["HERSampler"]

def compute_reward(ag,g,info=None):
    return (np.linalg.norm(ag-g,axis=-1)<.025).astype(np.float32)-1.

steps=raw(OUT/"pilot/steps.jsonl")
groups={}
for r in steps:
    groups.setdefault(r["key"],[]).append(r)
trajectories=[case for case in groups.values() if len(case)==51 and case[-1]["truncated"]]
assert trajectories
episodes={
    "obs":np.asarray([[r["observation"]["observation"] for r in seq] for seq in trajectories],dtype=np.float32),
    "ag":np.asarray([[r["observation"]["achieved_goal"] for r in seq] for seq in trajectories],dtype=np.float32),
    "g":np.asarray([[r["observation"]["desired_goal"] for r in seq[:-1]] for seq in trajectories],dtype=np.float32),
    "actions":np.asarray([[r["action"] for r in seq[1:]] for seq in trajectories],dtype=np.float32),
    "dones":np.asarray([[[i==49] for i in range(50)] for _ in trajectories]),
}
ag,goals=episodes["ag"][:,1:],episodes["g"]
episodes["obs_next"]=episodes["obs"][:,1:]
episodes["ag_next"]=ag
for r,reward in zip([r for ep in trajectories for r in ep[1:]],compute_reward(ag,goals).flatten()):
    assert r["reward"]==reward
batch_size=128
seed=728991
sampler=Sampler("future",4,compute_reward)
np.random.seed(seed)
batch=sampler.sample_her_transitions(episodes,batch_size)
rng=np.random.RandomState(seed)
ep=rng.randint(0,len(trajectories),size=batch_size)
step=rng.randint(50,size=batch_size)
mask=rng.uniform(size=batch_size)<sampler.future_p
future=step+1+(rng.uniform(size=batch_size)*(50-step)).astype(int)
assert np.all((future>step)&(future<=50))
goal=episodes["g"][ep,step].copy()
goal[mask]=episodes["ag"][ep[mask],future[mask]]
assert np.array_equal(batch["g"],goal)
assert np.array_equal(batch["obs"],episodes["obs"][ep,step])
original=compute_reward(episodes["ag_next"][ep,step],episodes["g"][ep,step])
reward=compute_reward(episodes["ag_next"][ep,step],goal)
assert np.array_equal(reward,batch["r"][:,0])
future[~mask]=-1
(OUT/"her-contract.json").write_text(json.dumps(dict(episodes=len(trajectories),same_episode_future=True,
    original_rewards_match=True,batch_size=batch_size,relabeled=int(mask.sum()),
    relabeled_reward_zero=int((mask&(reward==0)).sum()),
    implementation="Original NumPy HERSampler class from replay_buffer.py executed without unrelated Torch import",
    sample_columns=["episode","step","future","relabeled_reward","original_reward"],
    samples=np.column_stack((ep,step,future,reward,original)).astype(int).tolist()),indent=2))
refresh_gate()

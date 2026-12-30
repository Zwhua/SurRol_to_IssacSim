"""Compare the historical CPU actor with an independent float32 implementation."""
from hashlib import sha256
import json
from pathlib import Path

from learner import DDPG, HIST, ROOT, SimpleNamespace, np, torch

hist = HIST / "1B-Final"
selected = json.loads((hist/"evaluation/selection.json").read_text())["models"]["71254"]["selected"]
checkpoint = hist/selected["path"]
with checkpoint.open("rb") as handle:
    assert sha256(handle.read()).hexdigest() == selected["sha256"]
state = torch.load(checkpoint, map_location="cpu", weights_only=True)
dims = json.loads(state["dimensions_json"])
cfg = json.loads(state["config_json"])["agent"]
agent = DDPG(dict(dims, act_rand_sampler=None),None,SimpleNamespace(**cfg)).eval()
agent.load_state_dict(state["model"])
columns = (("observation", agent.o_norm), ("goal", agent.g_norm))
for key, norm in columns:
    norm.mean = state["normalizers"][key]["mean"].numpy().copy()
    norm.std = state["normalizers"][key]["std"].numpy().copy()
vectors = json.loads((hist/"evaluation/seed_71254_step_005000.json").read_text())["rows"]
errors = []
for trial in vectors:
    obs = {k: np.asarray(trial["layout"][k]) for k in ("observation","desired_goal")}
    raw = [obs["observation"], obs["desired_goal"]]
    normalized = np.concatenate([np.clip((v.astype(np.float32)-norm.mean.astype(np.float32)) /
        norm.std.astype(np.float32), -cfg["norm_clip"], cfg["norm_clip"]) for v, (_, norm) in zip(raw, columns)])
    independent = normalized
    for index in (0, 2, 4, 6):
        prefix = "actor.trunk.mlp." + str(index)
        independent = state["model"][prefix+".weight"].numpy() @ independent + state["model"][prefix+".bias"].numpy()
        if index != 6:
            independent = np.maximum(independent, 0)
    expected = agent.get_action(obs)
    normalized_original = agent._preproc_inputs(*raw).numpy()[0]
    historical = np.asarray(trial["trace"][0]["action"])
    errors.append(dict(seed=trial["seed"], normalizer=float(np.max(abs(normalized-normalized_original))),
                       action=float(np.max(abs(expected-np.tanh(independent)))),
                       archived_action=float(np.max(abs(expected-historical)))))
result = {k:max(e[k] for e in errors) for k in ("normalizer","action","archived_action")}
out = ROOT/"runs/local/historical-numerics"
out.mkdir(exist_ok=True)
(out/"numerics.json").write_text(json.dumps(dict(checkpoint_sha256=selected["sha256"],
    max_abs_error=result, vectors=errors),indent=2))
assert max(result.values()) <= 1e-5, result



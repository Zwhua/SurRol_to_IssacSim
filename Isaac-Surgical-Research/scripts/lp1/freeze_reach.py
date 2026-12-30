"""Freeze the previous research outputs without staging unrelated worktree files."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

root = Path(__file__).resolve().parents[2]
out = root / "runs/lp1"
names = ("configs/local", "scripts/local", "reports/local", "figures/local", "videos/local",
         "runs/local/rl-extended-01", "runs/local/rl-eval-5000",
         "runs/local/reach-contract-01", "runs/local/reach-dev-02",
         "runs/local/source-control-05", "runs/local/20261202-win-urdf-r2",
         "runs/local/20261202-win-physics-only-r4", "runs/local/lp1-reach-regression")
files = []
for name in names:
    files.extend(p for p in (root / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
with tarfile.open(out / "reach-baseline.tar.gz", "x:gz") as archive:
    for path in sorted(files):
        archive.add(path, arcname=str(path.relative_to(root)))
digests = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(out / "reach-sha256.json").write_text(json.dumps(digests, indent=2))
sys.path.insert(0, str(root.parent / "1A/.deps"))
import torch
checkpoint = root / "runs/local/rl-extended-01/step_005000.pt"
state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
normalizers = {key: {stat: {"sha256": hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest(),
                             "dtype": str(tensor.dtype), "shape": list(tensor.shape)}
                     for stat, tensor in values.items()}
               for key, values in state["normalizers"].items()}
actor = {key: hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
         for key, value in state["model"].items() if key.startswith("actor.")}
(out / "reach-model-sha256.json").write_text(json.dumps(dict(checkpoint=digests[str(checkpoint.relative_to(root))],
                                         tensors=actor, normalizers=normalizers), indent=2))
with tarfile.open(out / "reach-baseline.tar.gz", "r:gz") as archive:
    for entry in archive:
        assert hashlib.sha256(archive.extractfile(entry).read()).hexdigest() == digests[entry.name]


"""Snapshot historical files without importing project code or following directory links."""

import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[3]
if not all((root / name).is_dir() for name in ["Graduation-Thesis", "SurRoL_code"]):
    raise SystemExit("Historical repository not present at expected path")
out = Path(sys.argv[1])
metadata, hashes = {}, {}
for path, dirs, files in os.walk(root):
    dirs[:] = sorted(
        d
        for d in dirs
        if d
        not in {
            ".git",
            ".agents",
            ".codex",
            ".aws",
            ".deps",
            "__pycache__",
            "Isaac-Surgical-Research",
        }
    )
    for name in sorted(files):
        p = Path(path) / name
        key = p.relative_to(root).as_posix()
        s = p.lstat()
        metadata[key] = [s.st_size, s.st_mtime_ns]
        if p.is_symlink() or not p.is_file():
            continue
        if (
            p.suffix.lower() in {".pt", ".pth", ".ckpt", ".pkl"}
            or any(
                x in name.lower() for x in ("normaliz", "acceptance", "audit", "验收")
            )
            or key.startswith("Graduation-Thesis/audits/baselines/")
            or key
            in {
                "Graduation-Thesis/build/main.pdf",
                "4-Graduation-Research-Summary/ARTIFACT_INVENTORY.csv",
            }
        ):
            with p.open("rb") as f:
                hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
for label, data in [("metadata", metadata), ("sha256", hashes)]:
    (out.parent / (out.name + "-" + label + ".json")).write_text(
        json.dumps(data, sort_keys=True, ensure_ascii=False, indent=1)
    )

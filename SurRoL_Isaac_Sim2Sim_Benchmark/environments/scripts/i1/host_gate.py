import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path


def output(*cmd):
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=30, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def collect():
    ram = (
        int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
        * 1024
    )
    rows = output(
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ).splitlines()
    gpus = [r.split(", ") for r in rows]
    vk = output(sys.executable, str(Path(__file__).with_name("vulkan_probe.py")))
    disk = shutil.disk_usage(Path(__file__).resolve()).free
    os_info = platform.freedesktop_os_release()
    reasons = []
    if "microsoft" in platform.release().lower():
        reasons.append("WSL")
    if (
        platform.machine() != "x86_64"
        or os_info.get("ID") != "ubuntu"
        or os_info.get("VERSION_ID") not in ("22.04", "24.04")
    ):
        reasons.append("OS / architecture")
    if ram < 32_000_000_000:
        reasons.append("RAM")
    if disk < 50_000_000_000:
        reasons.append("disk")
    if not any("RTX" in g[0] and int(g[1]) >= 16000 and g[0] in vk for g in gpus):
        reasons.append("same RTX with sufficient VRAM and Vulkan")
    if tuple(map(int, platform.libc_ver()[1].split(".")[:2])) < (2, 35):
        reasons.append("glibc")
    return dict(
        kernel=platform.release(),
        os=os_info["PRETTY_NAME"],
        machine=platform.machine(),
        cpus=os.cpu_count(),
        ram_bytes=ram,
        disk_free_bytes=disk,
        gpu_columns=["name", "total_MiB", "free_MiB", "driver"],
        gpus=gpus,
        vulkan=vk,
        glibc=platform.libc_ver(),
        automated_gate="BLOCKED" if reasons else "ELIGIBLE_FOR_REVIEW",
        reasons=reasons,
    )


if __name__ == "__main__":
    with (Path(sys.argv[1]) / "host.json").open("x") as f:
        json.dump(collect(), f, indent=2)

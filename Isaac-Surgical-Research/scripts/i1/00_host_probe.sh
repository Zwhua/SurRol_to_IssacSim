#!/usr/bin/env bash
set -u
out=${1:?provide an empty run directory}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
set -C
exec > "$out/hardware_probe.log" 2>&1
probe() { echo "+ $*"; "$@"; echo "exit=$?"; }
probe date -Is
probe cat /etc/os-release
probe uname -mr
probe lscpu
probe free -h
probe df -hT -x tmpfs
probe ldd --version
probe nvidia-smi
probe nvidia-smi -L
probe nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
probe nvcc --version
probe vulkaninfo --summary
probe python3 "$here/vulkan_probe.py"
probe python3 -V
probe /usr/bin/python3 -V
probe uv --version
probe id
probe docker version
probe docker info --format '{{json .Runtimes}}'
probe nvidia-container-cli --version
probe ls -ld /dev/dxg /dev/dri /dev/nvidia0 /var/run/docker.sock
probe python3 -c 'import ctypes as c; lib=c.CDLL("libcuda.so.1"); n=c.c_int(); v=c.c_int(); print("cuInit",lib.cuInit(0),"count_rc",lib.cuDeviceGetCount(c.byref(n)),"count",n.value,"version_rc",lib.cuDriverGetVersion(c.byref(v)),"driver_api",v.value)'
probe python3 "$here/host_gate.py" "$out"

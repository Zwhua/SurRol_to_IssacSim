"""Summarize real local run artifacts and generate static plots."""
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/local"
FIGURES = ROOT / "figures/local"
FIGURES.mkdir(parents=True, exist_ok=True)
REPORTS = ROOT / "reports/local"


def read(run, name):
    return json.loads((RUNS / run / name).read_text(encoding="utf-8-sig"))


def complete(run):
    path = RUNS / run / "exit.txt"
    return path.exists() and path.read_text().strip() == "0"


def rows(run, file):
    return [json.loads(line) for line in (RUNS / run / file).read_text().splitlines()]


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


dev = read("reach-dev-02", "episodes.json")
comparison = [(p, [r for r in dev if r["policy"] == p.lower()], "reach-dev-02") for p in ("Random", "Oracle")]
for label, run in (("Actor init", "rl-eval-before"), ("Actor 1k", "rl-eval-after"),
                   ("Actor 5k", "rl-eval-5000"), ("Actor 20k", "rl-eval-20000"),
                   ("Frozen Bullet actor", "rl-eval-historical")):
    if complete(run):
        comparison.append((label, read(run, "episodes.json"), run))

fig, ax = plt.subplots(figsize=(9, 4))
for i, metric in enumerate(("ever", "final", "hold5")):
    rates = [100 * statistics.mean(r[metric] for r in episodes) for _, episodes, _ in comparison]
    ax.bar([x + (i-1)*0.25 for x in range(len(rates))], rates, width=0.23, label=metric)
ax.set(ylim=(0, 105), ylabel="Success (%)", xticks=range(len(comparison)),
       xticklabels=[label for label, _, _ in comparison], title="NeedleReach | fixed development seeds")
ax.legend()
ax.grid(axis="y", alpha=0.2)
save(fig, "policy_success.png")

runs = [r for r in ("rl-sprint-01", "rl-extended-01", "rl-extended-20k") if complete(r)]
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
resource_fig, resource_axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
table = []
for run in runs:
    updates = rows(run, "updates.jsonl")
    for ax, name in zip(axes, ("actor_loss", "critic_loss")):
        ax.plot([r["step"] for r in updates], [r[name] for r in updates], label=run, alpha=0.65)
        ax.set_ylabel(name.replace("_", " ").capitalize())
    episodes = read(run, "episodes.json")
    axes[2].plot([e["step"] for e in episodes], [e["episode_return"] for e in episodes], label=run)
    with (RUNS / run / "resources.csv").open() as stream:
        resource_rows = list(csv.DictReader(stream))
    for ax, key, label in zip(resource_axes, ("gpu_used_MiB", "host_free_MiB"), ("GPU used (MiB)", "Host RAM free (MiB)")):
        ax.plot([float(r["elapsed_s"]) for r in resource_rows], [float(r[key]) for r in resource_rows], label=run)
        ax.set_ylabel(label)
    data = read(run, "integrity.json")
    table.append((run, data, max(float(r["gpu_used_MiB"]) for r in resource_rows),
                  min(float(r["host_free_MiB"]) for r in resource_rows), int(resource_rows[-1]["physics_steps"])))
axes[2].set(xlabel="Environment steps", ylabel="Episode return")
resource_axes[1].set_xlabel("Elapsed time (s)")
for ax in (*axes, *resource_axes):
    ax.grid(alpha=0.2)
    ax.legend()
fig.tight_layout()
resource_fig.tight_layout()
save(fig, "training_curves.png")
save(resource_fig, "resources.png")

train_lines = ["# 训练与独立策略评估", "", "| 运行 | 环境步 | 更新 | 用时 | 环境步/s |",
               "|---|---:|---:|---:|---:|"]
for run, r, _, _, _ in table:
    train_lines.append(f"| [{run}](../../runs/local/{run}/integrity.json) | {r['env_steps']} | {r['updates']} | {r['elapsed_s']:.2f} s | {r['env_steps']/r['elapsed_s']:.2f} |")
train_lines += ["", "| 策略 | Ever | Final | Hold5 | 平均末距 | 平均回报 |",
                "|---|---:|---:|---:|---:|---:|"]
for label, episodes, run in comparison:
    n = len(episodes)
    rates = " | ".join(f"{sum(r[key] for r in episodes)}/{n}" for key in ("ever","final","hold5"))
    train_lines.append(f"| [{label}](../../runs/local/{run}/episodes.json) | {rates} | {statistics.mean(r['final_mm'] for r in episodes):.2f} mm | {statistics.mean(r['episode_return'] for r in episodes):.2f} |")
train_lines += ["", "各策略的评估使用相同的 10 个开发种子。Actor 在独立进程加载，关闭噪声和梯度更新。结果来自单个训练种子。",
                "", "[训练曲线](../../figures/local/training_curves.png) · [成功率](../../figures/local/policy_success.png)"]
(REPORTS/"TRAINING_RESULTS.md").write_text("\n".join(train_lines)+"\n")

resources = ["# 资源实测", "", "| 运行 | 总物理步（含 reset） | GPU 峰值采样 | 最低可用系统内存 |",
             "|---|---:|---:|---:|"]
for run, _, gpu, ram, steps in table:
    resources.append(f"| [{run}](../../runs/local/{run}/resources.csv) | {steps} | {gpu:.0f} MiB | {ram:.0f} MiB |")
resources += ["", "GPU 值为整卡、系统内存为整机，约每 50 个控制步采样两次。实际瞬时峰值与 CUDA 分配器峰值未测到。",
              "CPU PhysX 空场景循环约 4,301 物理步/s，启动约 1.35 s，900 个已记录物理步和 3 次重置通过。",
              "", "[资源曲线](../../figures/local/resources.png)"]
(REPORTS/"RESOURCE_BENCHMARK.md").write_text("\n".join(resources)+"\n")


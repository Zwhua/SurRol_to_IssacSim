"""Multi-seed oracle evaluation with real physics after sequence completion.

Use the SurRoL Python environment. Workers own independent Bullet connections;
no task controller, reward, success threshold, or grasp constraint is patched.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[2]
TASKS = [
    ("手术针到达", "NeedleReachRL-v0", "reach", 100),
    ("纱布取回", "GauzeRetrieveRL-v0", "grasp", 180),
    ("手术针抓取", "NeedlePickRL-v0", "grasp", 180),
    ("穿桩转移", "PegTransferRL-v0", "place", 180),
    ("拾取与放置", "PickAndPlaceRL-v0", "place", 220),
    ("形状匹配板", "MatchBoardRL-v0", "place", 200),
    ("面板匹配任务", "MatchBoardPanelRL-v0", "place", 240),
    ("双臂手术针交接", "NeedleRegraspRL-v0", "grasp", 180),
    ("双臂穿桩转移", "BiPegTransferRL-v0", "place", 240),
    ("双臂插桩板", "BiPegBoardRL-v0", "place", 240),
    ("内窥镜目标到达", "ECMReach-v0", "reach", 100),
    ("内窥镜姿态校正", "MisOrient-v0", "reach", 120),
    ("内窥镜静态目标跟踪", "StaticTrack-v0", "reach", 120),
    ("内窥镜动态目标跟踪", "ActiveTrack-v0", "track", 200),
    ("新版拾取与放置", "PickAndPlaceNewRL-v0", "place", 220),
    ("手术针穿环_旧版", "surrol.tasks.needle_the_rings_org:NeedleRings", "grasp", 240),
    ("环轨转移_旧版", "surrol.tasks.ring_rail_cu:RingRailCU", "place", 200),
    ("单臂插桩板_旧版", "surrol.tasks.peg_board_org:PegBoard", "place", 220),
]


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(path)


def oracle(env, obs):
    import numpy as np
    result = env.get_oracle_action(obs)
    return np.asarray(result[0] if isinstance(result, tuple) else result).copy()


def sequence_done(env):
    if hasattr(env, "_waypoints_done"):
        return bool(all(env._waypoints_done))
    if hasattr(env, "_waypoints"):
        return bool(all(w is None for w in env._waypoints))
    return None


def goal_success(env, obs):
    return bool(env._is_success(obs["achieved_goal"], obs["desired_goal"]))


def object_constraints(env, bullet):
    robot_ids = {getattr(env, name).body for name in ("psm1", "psm2")
                 if getattr(env, name, None) is not None}
    object_ids = {getattr(env, name) for name in ("obj_id", "obj_id_2")
                  if getattr(env, name, None) is not None}
    constraints = []
    for index in range(bullet.getNumConstraints()):
        cid = bullet.getConstraintUniqueId(index)
        data = bullet.getConstraintInfo(cid)
        if ((data[0] in robot_ids and data[2] in object_ids) or
                (data[2] in robot_ids and data[0] in object_ids)):
            constraints.append(cid)
    return constraints


def passive_hold(env, bullet, seconds, object_task):
    """Retain motor commands, run actual physics, and never invoke oracle."""
    import numpy as np
    timestep = bullet.getPhysicsEngineParameters()["fixedTimeStep"]
    steps = int(math.ceil(seconds / timestep))
    sample_every = max(1, int(round(0.1 / timestep)))
    checks, positions, speeds = [], [], []
    for index in range(1, steps + 1):
        bullet.stepSimulation()
        if index % sample_every == 0 or index == steps:
            obs = env._get_obs()
            checks.append(goal_success(env, obs))
            positions.append(np.asarray(obs["achieved_goal"]).tolist())
            if object_task:
                object_ids = [getattr(env, name) for name in ("obj_id", "obj_id_2")
                              if getattr(env, name, None) is not None]
                speeds.append(max(float(np.linalg.norm(bullet.getBaseVelocity(body)[0]) / env.SCALING)
                                  for body in object_ids))
    tail = np.asarray(positions[-5:])
    # ECM goals may be angle/image coordinates. Only metric 3D positions use
    # this displacement criterion; all tasks retain their native goal checks.
    displacement = None
    if tail.shape[1] % 3 == 0:
        # PickAndPlace has two object positions concatenated as a six-vector.
        # Check every 3D landmark separately rather than treating it as scalar
        # coordinates or silently rejecting all multi-object goals.
        landmarks = tail.reshape((len(tail), -1, 3))
        displacement = float(np.max(np.linalg.norm(landmarks - landmarks[-1], axis=2)) / env.SCALING)
    stable = all(checks[-10:])
    if object_task:
        stable = stable and displacement is not None and displacement <= 0.001
        stable = stable and max(speeds[-5:]) <= 0.01
    return {"stable": bool(stable), "goal_fraction": float(np.mean(checks)),
            "final_goal": bool(checks[-1]), "last_half_second_displacement_m": displacement,
            "final_speed_m_s": speeds[-1] if speeds else None,
            "physics_steps": steps, "final_position": positions[-1]}


def trial(task, seed, seconds):
    import numpy as np
    import pybullet as bullet
    import gym
    import surrol.gym  # noqa: F401
    name, source, kind, budget = task
    random.seed(seed)
    np.random.seed(seed)
    env = None
    result = {"task": name, "source": source, "kind": kind, "seed": seed,
              "budget": budget, "status": "ok", "first_success_step": None,
              "sequence_complete": False, "full_success": False,
              "hold_success": False, "released": None,
              "release_stable": False if kind in ("grasp", "place") else None,
              "native_release_task": kind == "place"}
    started = time.time()
    try:
        # ActiveTrack explicitly passes seed=None (OS entropy) to Trajectory.
        # Seed only that trajectory in this evaluator so trials can be replayed.
        if source == "ActiveTrack-v0":
            module = importlib.import_module("surrol.tasks.ecm_active_track")
            original = importlib.import_module("surrol.utils.utils").Trajectory
            def seeded_trajectory(limits, *args, **kwargs):
                if kwargs.get("seed") is None:
                    kwargs["seed"] = seed
                return original(limits, *args, **kwargs)
            module.Trajectory = seeded_trajectory
        if ":" in source:
            module, cls = source.split(":")
            task_class = getattr(importlib.import_module(module), cls)
            if "rand_id" in task_class.__dict__:
                task_class.rand_id = random.Random(seed).randint(3, 4)
            env = task_class(render_mode="rgb_array")
        else:
            env = gym.make(source, render_mode="rgb_array").unwrapped
        env.seed(seed)
        # All task sampling in this tree uses NumPy's global generator.
        np.random.seed(seed)
        random.seed(seed)
        obs = env.reset()
        result["initial_observation"] = (obs["observation"] if isinstance(obs, dict) else obs).tolist()
        if isinstance(obs, dict):
            result["initial_achieved_goal"] = obs["achieved_goal"].tolist()
            result["desired_goal"] = obs["desired_goal"].tolist()
        if hasattr(env, "object"):
            result["object_type"] = str(env.object)
        if kind == "track":
            rewards, visibility = [], []
            extra_steps = int(math.ceil(seconds / env._duration))
            for index in range(budget + extra_steps):
                obs, reward, done, info = env.step(oracle(env, obs))
                rewards.append(float(reward))
                visibility.append(float(obs[-4]))
                if done:
                    result["early_termination_step"] = index + 1
                    break
            base = len(rewards) >= budget
            # An out-of-view episode can terminate before step 150. Report
            # its available tail rather than serializing a NaN empty mean;
            # the full-run requirement still marks that episode as failed.
            score = float(np.mean(rewards[max(0, min(len(rewards), budget) - 50):budget])) if rewards else 0.0
            view = float(np.mean(visibility[:budget]))
            result["tracking_score"] = score
            result["in_view_rate"] = view
            result["sequence_complete"] = base
            result["full_success"] = base and score >= 0.7 and view >= 0.9
            result["hold_success"] = bool(result["full_success"] and
                len(rewards) == budget + extra_steps and
                np.mean(rewards[budget:]) >= 0.7 and np.mean(visibility[budget:]) >= 0.9)
            result["steps_run"] = len(rewards)
            return result
        action = None
        for index in range(1, budget + 1):
            action = oracle(env, obs)
            obs, _, _, info = env.step(action)
            success = bool(info["is_success"])
            if success and result["first_success_step"] is None:
                result["first_success_step"] = index
            finished = sequence_done(env)
            if (finished is None and success) or finished:
                result["sequence_complete"] = True
                break
        result["steps_run"] = index
        result["remaining_waypoints"] = (sum(not x for x in env._waypoints_done)
            if hasattr(env, "_waypoints_done") else
            sum(x is not None for x in env._waypoints) if hasattr(env, "_waypoints") else None)
        result["success_at_sequence_end"] = goal_success(env, obs)
        if not result["sequence_complete"]:
            return result
        # The final waypoint's action has actually been applied above. Keep its
        # gripper command; do not call the exhausted oracle (which may reclose).
        hold = passive_hold(env, bullet, seconds, kind in ("grasp", "place"))
        result["hold"] = hold
        result["full_success"] = bool(result["sequence_complete"] and
            (result["success_at_sequence_end"] or hold["final_goal"]))
        result["hold_success"] = bool(result["full_success"] and hold["stable"])
        if kind in ("grasp", "place"):
            result["constraints_before_release"] = object_constraints(env, bullet)
            release_action = np.zeros_like(action)
            release_action[4::5] = 0.5
            # Apply an ordinary open-jaw action; do not directly delete grasp
            # constraints or reposition the object to manufacture a release.
            obs, _, _, _ = env.step(release_action)
            remaining = object_constraints(env, bullet)
            result["constraints_after_release"] = remaining
            result["released"] = not remaining
            after = passive_hold(env, bullet, seconds, True)
            result["after_release"] = after
            result["release_stable"] = bool(result["full_success"] and not remaining and after["stable"])
        return result
    except Exception:
        result["status"] = "error"
        result["error"] = traceback.format_exc()
        return result
    finally:
        result["wall_seconds"] = round(time.time() - started, 3)
        if env is not None:
            env.close()


def summarize(output):
    rows = []
    for path in sorted(output.glob("任务结果/*.json")):
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    fields = ["task", "source", "kind", "seed", "status", "first_success_step",
              "sequence_complete", "full_success", "hold_success", "native_release_task",
              "released", "release_stable", "steps_run", "remaining_waypoints", "wall_seconds"]
    with (output / "逐次结果.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for name, source, kind, budget in TASKS:
        group = [r for r in rows if r["task"] == name]
        if not group:
            continue
        item = {"task": name, "source": source, "trials": len(group), "kind": kind,
                "errors": sum(r["status"] != "ok" for r in group)}
        for key in ("first_success_step", "sequence_complete", "full_success", "hold_success", "release_stable"):
            relevant = [r for r in group if r[key] is not None]
            if not relevant and key == "first_success_step" and kind != "track":
                relevant = group
            if not relevant and key == "release_stable" and kind in ("grasp", "place"):
                relevant = group
            if not relevant:
                item[key] = None
                continue
            count = sum(r[key] is not None if key == "first_success_step" else bool(r[key]) for r in group)
            rate = count / len(group)
            z, n = 1.96, len(group)
            center = (rate + z*z/(2*n)) / (1 + z*z/n)
            half = z*math.sqrt(rate*(1-rate)/n + z*z/(4*n*n)) / (1+z*z/n)
            item[key] = {"count": count, "rate": rate,
                         "wilson95": [max(0, center-half), min(1, center+half)]}
        # None for all first-success steps means 0, except dense tracking.
        if kind != "track" and item["first_success_step"] is None:
            item["first_success_step"] = {"count": 0, "rate": 0.0}
        summary.append(item)
    write_json(output / "统计结果.json", summary)
    lines = ["# 多随机种子完整执行与稳定性实验", "",
             "每项任务种子 0–19；使用现有 oracle 和原始成功阈值。失败与异常均计入分母。",
             "完整执行要求全部 waypoint 执行完，并在序列结束或随后 2 秒末仍达到目标。",
             "保持阶段继续真实物理步进 2 秒，不调用 oracle、不复制静止视频帧。",
             "保持成功要求最后 1 秒的全部采样均满足原始目标；物体最后 0.5 秒位移≤1毫米，速度≤1厘米/秒（换算为未缩放单位）。",
             "释放使用普通张爪动作，检查机器人与目标间固定约束已解除，再物理步进 2 秒并用相同标准判断。",
             "抓取/交接的释放列是额外压力测试，原任务应保留夹持；放置类的释放列才用于评价交付后的稳定性。",
             "动态跟踪完整运行 200 步，末50步平均奖励≥0.7且全程在视野率≥90%；随后再执行20个控制步（含轨迹回调物理步进，实际约2.83秒）并满足相同标准。",
             "动态轨迹中原 seed=None 被评估器指定为试验种子，保证可重放。没有修改控制器、目标阈值或物理参数。",
             "原视频目录的控制器修复仍保留，本报告衡量当前代码；不是论文训练策略成功率。", "",
             "|任务|样本|首次达标|序列执行完|完整执行成功|保持成功|释放后稳定|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for item in summary:
        def cell(key):
            value = item[key]
            return "不适用" if value is None else "{}/{} ({:.0%})".format(value["count"], item["trials"], value["rate"])
        lines.append("|{}|{}|{}|{}|{}|{}|{}|".format(item["task"], item["trials"],
            *[cell(key) for key in ("first_success_step", "sequence_complete", "full_success", "hold_success", "release_stable")]))
    lines += ["", "JSON 中附 Wilson 95% 置信区间；20个种子只能给出初步估计。",
              "到达、姿态校正、静态跟踪的保持阶段固定关节目标；动态跟踪继续使用控制器。",
              "原始成功多数只检查位置，不保证正确朝向、无碰撞或插入质量。",
              "详细初始状态、各阶段位移、速度、约束和异常见 `任务结果/`。"]
    (output / "实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=WORKSPACE / "SurRoL_output_video" / "多随机种子稳定性实验")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--task", type=int)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "任务结果").mkdir(exist_ok=True)
    if args.summarize_only:
        summarize(args.output)
        return
    if args.task is not None:
        task = TASKS[args.task]
        rows = []
        for seed in range(args.seeds):
            result = trial(task, seed, args.seconds)
            rows.append(result)
            write_json(args.output / "任务结果" / (task[0] + ".json"), rows)
            print("PROGRESS {} seed={} full={} hold={} release={} status={}".format(
                task[0], seed, result["full_success"], result["hold_success"], result["release_stable"], result["status"]), flush=True)
        return
    sources = [Path(__file__).resolve()] + list((ROOT / "surrol").rglob("*.py"))
    write_json(args.output / "运行配置.json", {"seeds": list(range(args.seeds)), "hold_seconds": args.seconds,
        "python": sys.version, "tasks": TASKS, "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    def run_task(index):
        log = args.output / "任务结果" / (TASKS[index][0] + ".log")
        with log.open("w", encoding="utf-8") as handle:
            return subprocess.call([sys.executable, str(Path(__file__).resolve()), "--task", str(index),
                "--seeds", str(args.seeds), "--seconds", str(args.seconds), "--output", str(args.output)],
                cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_task, index): index for index in range(len(TASKS))}
        for future in concurrent.futures.as_completed(futures):
            print("TASK_DONE", TASKS[futures[future]][0], "exit=", future.result(), flush=True)
            summarize(args.output)
    summary = summarize(args.output)
    if len(summary) != len(TASKS) or any(s["trials"] != args.seeds for s in summary):
        raise RuntimeError("Incomplete worker results; inspect task logs")


if __name__ == "__main__":
    main()

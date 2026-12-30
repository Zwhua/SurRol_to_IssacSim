"""Record one SurRoL oracle task and only keep videos that complete."""

import argparse
import importlib
import json
import os
import random
import shutil
import sys
from pathlib import Path

import gym
import imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "SurRoL_code/Benchmark/state_based"))
import surrol.gym  # noqa: F401 - registers the SurRoL environments


def parse_args():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--env")
    source.add_argument("--entry", help="Unregistered task as module:Class")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--tracking", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)

    ffmpeg_exe = os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    if ffmpeg_exe:
        os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_exe

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    partial = output + ".partial.mp4"
    if os.path.exists(partial):
        os.unlink(partial)

    env = None
    writer = None
    rewards = []
    in_view = []
    success_step = None
    try:
        if args.env:
            env = gym.make(args.env, render_mode="rgb_array")
            task_name = args.env
        else:
            module_name, class_name = args.entry.split(":", 1)
            task_class = getattr(importlib.import_module(module_name), class_name)
            env = task_class(render_mode="rgb_array")
            task_name = args.entry
        env.seed(args.seed)
        obs = env.reset()
        writer = imageio.get_writer(partial, fps=args.fps, codec="libx264")
        writer.append_data(env.render("rgb_array"))

        for step_index in range(1, args.steps + 1):
            oracle_result = env.get_oracle_action(obs)
            action = oracle_result[0] if isinstance(oracle_result, tuple) else oracle_result
            obs, reward, _, info = env.step(np.asarray(action))
            frame = env.render("rgb_array")
            writer.append_data(frame)
            rewards.append(float(reward))

            if isinstance(obs, np.ndarray) and obs.size >= 4:
                in_view.append(float(obs[-4]))

            if float(info.get("is_success", 0.0)) > 0:
                success_step = step_index
                for _ in range(12):
                    writer.append_data(frame)
                break

        tracking_score = None
        if args.tracking and rewards:
            tail = rewards[-min(50, len(rewards)):]
            tracking_score = float(np.mean(tail))
            in_view_rate = float(np.mean(in_view)) if in_view else 0.0
            completed = np.isfinite(tracking_score) and tracking_score >= 0.7 and in_view_rate >= 0.9
        else:
            in_view_rate = None
            completed = success_step is not None

        writer.close()
        writer = None
        if completed:
            os.replace(partial, output)
        elif os.path.exists(partial):
            os.unlink(partial)

        result = {
            "env": task_name,
            "completed": bool(completed),
            "success_step": success_step,
            "steps_run": len(rewards),
            "tracking_score": tracking_score,
            "in_view_rate": in_view_rate,
            "output": output if completed else None,
        }
        print("RESULT_JSON=" + json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0 if completed else 2
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()


if __name__ == "__main__":
    sys.exit(main())

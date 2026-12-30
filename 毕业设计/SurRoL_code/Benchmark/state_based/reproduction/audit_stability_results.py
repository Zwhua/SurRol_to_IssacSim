"""Validate complete trial artifacts and produce readable aggregate tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from evaluate_stability import ROOT, TASKS, WORKSPACE, summarize, write_json


def audit(output, seeds):
    summary = summarize(output)
    assert len(summary) == len(TASKS), "Missing task files"
    audit_rows = []
    for task in TASKS:
        name, _, kind, _ = task
        path = output / "任务结果" / (name + ".json")
        rows = json.loads(path.read_text(encoding="utf-8"))
        assert [r["seed"] for r in rows] == list(range(seeds)), name
        for row in rows:
            if row["full_success"]:
                assert row["sequence_complete"], (name, row["seed"])
            if row["hold_success"]:
                assert row["full_success"], (name, row["seed"])
            for key in ("hold", "after_release"):
                if key in row:
                    assert row[key]["physics_steps"] == 480, (name, row["seed"], key)
                    if kind in ("grasp", "place"):
                        assert row[key]["last_half_second_displacement_m"] is not None
                        if row[key]["stable"]:
                            assert row[key]["last_half_second_displacement_m"] <= 0.001
                            assert row[key]["final_speed_m_s"] <= 0.01
            if row["release_stable"]:
                assert row["released"] and not row["constraints_after_release"]
                assert row["after_release"]["stable"] and row["full_success"]
        signatures = {json.dumps([r.get("initial_observation"), r.get("desired_goal")], sort_keys=True)
                      for r in rows if r["status"] == "ok"}
        audit_rows.append({"task": name, "trials": len(rows), "unique_initial_states": len(signatures),
            "full_failure_seeds": [r["seed"] for r in rows if not r["full_success"]],
            "hold_failure_seeds": [r["seed"] for r in rows if not r["hold_success"]],
            "release_failure_seeds": [r["seed"] for r in rows if not r["release_stable"]]
                if kind in ("grasp", "place") else None,
            "errors": [{"seed": r["seed"], "error": r.get("error")} for r in rows if r["status"] != "ok"],
            "failure_counts": {
                "动作序列未完成": sum(r["status"] == "ok" and not r["sequence_complete"] for r in rows),
                "序列完成但目标未达标": sum(r["sequence_complete"] and not r["full_success"] for r in rows),
                "完整执行成功但保持不稳定": sum(r["full_success"] and not r["hold_success"] for r in rows),
                "张爪后仍存在抓取约束": sum(r["released"] is False for r in rows),
                "释放后末位置偏离原目标": sum(not r["after_release"]["final_goal"] for r in rows if "after_release" in r),
                "释放后目标满足但未通过全窗口稳定检查": sum(r["after_release"]["final_goal"] and not r["after_release"]["stable"] for r in rows if "after_release" in r)}})
    write_json(output / "完整性校验.json", {"passed": True, "total_trials": seeds * len(TASKS),
        "seeds_per_task": seeds, "tasks": audit_rows})
    variation = {row["task"]: row["unique_initial_states"] for row in audit_rows}
    for item in summary:
        item["unique_initial_observation_goal_pairs"] = variation[item["task"]]
        item["random_layout_warning"] = ("初始观测与目标仅1种，结果不能解释为随机位置泛化能力；置信区间仅为名义试验区间。"
            if variation[item["task"]] == 1 else None)
    write_json(output / "统计结果.json", summary)

    headers = ["任务", "样本数", "首次达标次数", "动作序列完成次数", "完整执行成功次数", "完整执行成功率",
               "保持稳定次数", "保持稳定率", "释放后稳定次数", "释放后稳定率", "释放属于原任务", "异常数", "不同初始观测目标组合数"]
    with (output / "任务汇总.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for item in summary:
            def count(key):
                return item[key]["count"] if item[key] is not None else "不适用"
            def rate(key):
                return "{:.0%}".format(item[key]["rate"]) if item[key] is not None else "不适用"
            writer.writerow([item["task"], item["trials"], count("first_success_step"),
                count("sequence_complete"), count("full_success"), rate("full_success"),
                count("hold_success"), rate("hold_success"), count("release_stable"), rate("release_stable"),
                "是" if item["kind"] == "place" else "额外压力测试" if item["kind"] == "grasp" else "不适用", item["errors"],
                variation[item["task"]]])

    report = output / "实验报告.md"
    text = report.read_text(encoding="utf-8")
    text += "\n## 结果审计\n\n"
    text += "全部 {} 项任务均完成种子 0–{}，共 {} 次试验。\n".format(len(TASKS), seeds-1, len(TASKS)*seeds)
    text += "失败保留在分母；没有因失败而替换种子。动作序列耗尽前即便首次达标也继续执行。\n"
    text += "抓取类松爪后掉落不属于原抓取任务失败；放置类必须参考释放后稳定列。\n"
    text += "被动保持阶段直接步进 Bullet，保留已建立的抓取辅助约束；其局限详见复现说明。\n"
    text += "拾取放置、面板匹配存在六维位置目标，指标核对后已按每个三维位置分组重新完整运行20个种子；汇总采用复测结果。\n"
    text += "修正前的首次运行日志已单独标记，最终逐次JSON为统计依据。\n"
    text += "手术针抓取源码固定了针的位置、角度与目标，20次成功是固定场景重复验证，不能证明随机位置鲁棒性。\n"
    text += "针穿环旧版、单臂插桩板旧版也只有一种初始观测/目标组合；它们及其他组合数较少任务的名义置信区间不代表对新场景的泛化置信区间。\n"
    text += "组合数只根据保存的初始观测和目标计算，不等同于完整物理场景或控制器内部随机量的种数。\n"
    text += "\n|任务|不同初始观测/目标组合数|完整执行失败种子|\n|---|---:|---|\n"
    for row in audit_rows:
        text += "|{}|{}|{}|\n".format(row["task"], row["unique_initial_states"],
            ", ".join(map(str, row["full_failure_seeds"])) or "无")
    text += "\n## 失败阶段统计\n\n以下分类不是互斥类别；同一次试验可能在保持和释放两个阶段都失败。\n\n"
    text += "|任务|序列未完成|序列完成但目标失败|保持不稳定|释放约束未解除|释放后末位置离开目标|\n|---|---:|---:|---:|---:|---:|\n"
    for row in audit_rows:
        counts = row["failure_counts"]
        text += "|{}|{}|{}|{}|{}|{}|\n".format(row["task"], *[counts[key] for key in (
            "动作序列未完成", "序列完成但目标未达标", "完整执行成功但保持不稳定",
            "张爪后仍存在抓取约束", "释放后末位置偏离原目标")])
    report.write_text(text, encoding="utf-8")
    config_path = output / "运行配置.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    key = "reproduction/evaluate_stability.py"
    config.setdefault("evaluator_sha256_before_multilandmark_correction", config["source_sha256"][key])
    config["source_sha256"][key] = hashlib.sha256((ROOT / key).read_bytes()).hexdigest()
    config["measurement_correction"] = "六维目标按三维点分组，拾取与放置、面板匹配已完整复测20个种子；控制器未修改。"
    config["final_audit_passed"] = True
    write_json(config_path, config)
    for item in summary:
        print(item["task"], "full=", item["full_success"], "hold=", item["hold_success"], "release=", item["release_stable"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=WORKSPACE / "SurRoL_output_video" / "多随机种子稳定性实验")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    audit(args.output, args.seeds)

# 固定版抓取约束

闭爪命令开始检查上一物理帧双指接触同一针。激活后在 48 个子步完成时检查 marker 抬升。严格大于 5 mm 才以实测 EEF 与针 link 位姿生成固定关节局部坐标。保持检查采用至少一指的当前接触。张爪在步进前释放，双指失触在控制步尾释放。重置移除约束并重新挂接没有约束的场景。

3 次物理试验在帧 781、抬升约 5.69–5.73 mm 时添加 USD fixed joint。PhysX 活动约束计数在帧 782 从 0 变为 1。张爪在帧 973 完成释放操作，下一帧计数返回 0。单指保持与双指失触测试各 3 次。持针 reset 清理测试 3 次。5 mm 理论等号由逻辑边界测试覆盖，实测只使用实际位移。

此工程验证使用 PhysX 默认无穷 break force 和 torque。Bullet 的 maxForce=20 为不同求解参数，力上限尚待标定。抓取前后的针位姿来自物理求解，初始化位姿写入仅用于 reset。

[原生求解统计](../../runs/lp1/constraint-native-01/trajectory.jsonl) · [建立及释放](../../runs/lp1/constraint-native-01/grasp_events.jsonl) · [单指和失触](../../runs/lp1/constraint-loss-01/trajectory.jsonl) · [持针复位](../../runs/lp1/constraint-reset-01/grasp_events.jsonl)


连续抓取、张爪释放、同场景再次抓取三次均再次建立原生固定关节。第二次抓取从针物理沉降后的实测姿态开始，期间没有重置针。记录见 [同场景再抓取](../../runs/lp1/constraint-regrasp-01/grasp_events.jsonl)。

# 多布局扩展可行性

本轮固定任务采用注册的 NeedlePickRL-v0。它指向 needle_pick_RL_2:NeedlePickRL。当前生效的装载条件固定了针在工作区中央和偏航 0.1π。针位置、偏航的随机采样块保留为注释。目标函数先构造含随机 XY 的数组，随后用固定目标覆盖。接口没有用于指定布局或打开随机化的配置开关。改变种子只能验证这里的实际初始化是否相同。

仓库另有未被该注册入口使用的 needle_pick_RL.py，类 NeedlePickRL 的源码含针 XY 均匀扰动、偏航随机化和目标 XY 扰动。它是可审查的后续复现入口，需在独立实验中核查其基类、动作、真实夹持条件及依赖，然后先验证多布局 Oracle 的实际成功和布局签名，再按独立训练／验证／测试布局分割。本轮仅核查源码和入口，从未运行该变体。

注册的 NeedlePick-v0 指向 needle_pick:NeedlePick。2C 实测该入口因缺少 dvrk 无法启动，且源码的 FullDof 类与当前任务不同。已有针和目标随机代码可作为后续路线参考。不同入口的结果应各自报告，物理和奖励比较需先单独核查。固定布局的正式成绩只适用于本轮任务与示范。

[当前任务](../SurRoL_code/Benchmark/state_based/surrol/tasks/needle_pick_RL_2.py) · [随机化变体源码](../SurRoL_code/Benchmark/state_based/surrol/tasks/needle_pick_RL.py) · [2C 标准入口实测](../2C-NeedlePick-Demo/evaluation/standard_needlepick.json)

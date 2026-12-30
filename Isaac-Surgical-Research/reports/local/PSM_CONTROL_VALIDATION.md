# PSM 控制验证

ORBIT 参考资产的 8 个驱动轴完成双向命令和重复复位，夹爪通过张合测试。原版 SurRoL URDF 导入产生 17 个 USD joint、17 个刚体和 4 个碰撞 prim。原版 PSM 的 PhysX articulation 可读取 12 个活动关节，其中 4 个为随动轴。

由参考资产驱动力起步时，原版插入关节滑到上限，末端误差约 84 mm。采用 acceleration drive 及独立增益后，重新以源 URDF 限位核对，基准与 XYZ 六个 ±5 mm 目标的误差为 0.342–0.353 mm。EEF、TIP 和 RCM 与根据实测关节位置从原始 URDF 重建的位姿比较，通过 1 mm 和 1° 容差。该验证覆盖七个工作点。源资产三处无质量固定连杆触发 PhysX 惯量近似警告，接触等效仍待验证。

[ORBIT 结果](../../runs/local/20261202-win-psm/psm_summary.json) · [原版关节映射](../../runs/local/source-control-04/joint_mapping.csv) · [原版实测](../../runs/local/source-control-04/source_control.json) · [修正前结果](../../runs/local/source-control-02/source_control.json)


原版 PSM 通过四次交替开闭命令，最大跟踪误差为 0.0119 rad。开爪命令为每指 0.35 rad，闭爪目标为 0 rad。[原版夹爪结果](../../runs/local/source-control-05/source_jaws.json)

# 未完成项

标准 Vulkan 体验在 RTX 场景初始化发生访问冲突。使用正确的 `/app/vulkan=false` 参数后，D3D12 能启动并开始场景步进，测试仍卡住且缺少正常结束证据。已结束本次启动的停滞进程。图像、PSM 和策略视频交付需要独立稳定的渲染路径。CPU PhysX 的训练路径可运行。

原版 PSM 导入有两处视觉 prim 引用警告，三处零质量固定链接使用 PhysX 近似惯量。需要可视化和抓取接触测试确认影响。D3D12 卡住与内存相关性未确证。 
[RTX 日志](../../runs/local/20261202-win-smoke-r2/kit.log) · [D3D12 日志](../../runs/local/render-d3d12/kit.log) · [URDF 导入](../../runs/local/20261202-win-urdf-r2/kit.log)


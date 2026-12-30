# 原生渲染独立诊断

复用 W2 Windows 安装。历史 Vulkan 访问冲突、此前 D3D12 World 步进停滞仍在原始记录内。本次用 D3D12、320×240、单设备及 4 线程，在独立进程中尝试 Replicator 最小场景。退出证据为 TIMEOUT。原生渲染有效帧状态为 BLOCKED。

[stdout](../../runs/lp1/render-native-01/stdout.log) · [stderr](../../runs/lp1/render-native-01/stderr.log) · [GPU 采样](../../runs/lp1/render-native-01/gpu-samples.csv) · [Oracle 离线轨迹](../../videos/lp1/needle_pick_oracle.mp4) · [随机失败离线轨迹](../../videos/lp1/needle_pick_random.mp4)

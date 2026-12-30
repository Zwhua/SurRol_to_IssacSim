# I1 阻塞与解除条件

| 阻塞 | 已得证据 | 解除方式与复验 |
|---|---|---|
| G01、G02 执行主机 | 本机为 WSL2，6 GiB VRAM、7.6 GiB RAM，Vulkan 物理设备数为 0；当前无授权远端入口 | 提供已授权的原生 Linux RTX 工作站入口、用户可写工作目录和可用 GPU。建议 RTX 4090 或同级、至少 16 GB 显存和 32 GB 系统内存。以该实际用户复查同卡 NVML、Vulkan、驱动、磁盘和网络 |
| G09 材质闭包 | PSM 原始 USD 正确。独立 USD 解析器报告 OmniPBR.mdl 和 Stainless_Steel_Milled.mdl 未解析。后者实际 HTTP/HTTPS 可读，4 个纹理 GET 校验成功；MDL 引用了 NVIDIA core_definitions | 在固定 Kit 的 resolver、MDL 模块和渲染器内追踪两个材质、二级模块和四张纹理。若需本地映射，另建有来源与哈希的镜像/解析配置，保留原 USD 字节。须取得无缺项的依赖记录、无材质编译错误的日志和正确的机器人渲染 |
| G03、G05–G08、G10–G14、G16 | 无完整 Isaac 安装与执行记录 | G01 通过后在独立环境运行 C1→C2→C3→D；分别归档返回码、状态数据和图片。仅在全部必需项通过后开启 I2 |

现有网络可通过直连访问六个指定官方端点。当前主要依赖是主机和 Kit 运行时；新主机还要复测软件包和资产下载。[主机审计](I1_HOST_AUDIT.md) · [材质清单](../../runs/I1/20261130T111128-iCV9gz/material-dependencies.json) · [纹理 GET 指纹](../../runs/I1/20261130T111128-iCV9gz/material-textures.json)

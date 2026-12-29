# 来源、权限与分发范围

此仓沿用原项目的私有范围。原项目没有统一的根许可证，本次迁移不额外授予再分发许可。公开前需要分别核对项目代码、几何资产、缓存衍生物和媒体的授权。

| 内容 | 来源与处理 |
|---|---|
| [工单](catalog/data/)、[归档证据](evidence/source.json.gz)、[几何与裁判依赖](vendor/stage3/) | terrense 的 [RUA-FactoryBench MuJoCo](https://github.com/terrense/aubo-rua-mujoco-bench/tree/15fba868c0e4b7fa2c0e06efd31204012a0e62e4)，提交 15fba86。逐条规范化摘要与原清单核对。保留运行所需子集，未复制旧模型工作区。 |
| [AUBO URDF、STL](vendor/stage3/llm/sim/aubo/SOURCES.md) | AuboRobot/aubo_description 提交 47fa5e0，来源清单与 [package.xml](vendor/stage3/llm/sim/aubo/package.xml) 保留。上游声明 BSD，此处未找到单独的完整授权文本。Stage 3 使用碰撞网格，未打包整套 DAE/3DS。两套旧样板使用预处理的 links.npz 和 [外观来源摘要](handoff/rig_data/sources.json)。 |
| [100 份几何](vendor/stage3/benchmark/factory/assets/provenance.json)及[早期 11 份 OBJ](vendor/stage3/llm/sim/assets/provenance.json) | RoboTwin-OD 子集。源档案、变体、尺寸处理和摘要见两组来源文件，保留 [MIT 许可文件](vendor/stage3/benchmark/factory/assets/LICENSE.RoboTwin)。缩放、碰撞和质量均按对应协议解释。 |
| [交接旧裁判](handoff/process_mujoco.py)、[车间固定依赖](workshop/VENDOR.json) | [历史版本 3a0ea60](https://github.com/terrense/aubo-rua-mujoco-bench/tree/3a0ea6003c8d2487e0b31c519880aedf611036a4)。独立于新工单分母。 |
| [本仓实录](examples/)与[静置记录](evidence/resets/) | 本次使用本仓启动器、Isaac Sim 5.1.0 和 Isaac Lab 2.3.0 在本地生成。仅含仿真记录。 |

Isaac Sim、Isaac Lab、CUDA、驱动、模型权重均未随仓分发。使用者按各自许可安装。仓库不声称获得硬件厂商背书。

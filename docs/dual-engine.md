<div align="center">

# RUA-FactoryBench · MuJoCo × Isaac Sim

**同一个抓取动作，为什么只在一个引擎里失败？**

[逐局数据](paired-results/a01-engines.csv)　·　[实验协议](../configs/a01-oracle.json)　·　[物理判定](../benchmark/verifiers/a01.py)　·　[复现实验](REPRODUCE.md)　·　[返回项目主页](../README.md)

</div>

[![A01 同一组 30 个初态，首次运行与回归结果逐局对照](paired-results/a01-engines.svg)](paired-results/a01-engines.csv)

**图 1　A01 夹取与放置。** 每列对应一个初态，上下两组使用相同的 30 个初态。蓝绿色为通过，橙色叉号为失败。点击查看 120 条记录、代码版本和证据摘要。

## 同一列中的两台机器人

先在校准环境中生成一段夹爪与机械臂的驱动指令，再把相同指令分别送入 MuJoCo 和 Isaac Sim。两端各自计算接触与物体运动。物体轨迹不随指令回放。每局复位 140 步，执行 2,926 步，步长 2 ms。裁判从原生轨迹复核抬升、搬运、放置和停稳。

| 实验 | MuJoCo | Isaac Sim | 双端都通过 | 仅 MuJoCo | 仅 Isaac Sim | 双端都失败 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 首次诊断 | 25/30 | 24/30 | 23 | 2 | 1 | 4 |
| 同组修复回归 | 30/30 | 28/30 | 28 | 2 | 0 | 0 |

校准使用仿真真值。修改夹持偏移、倾斜工件的底部估计与指垫间隙后，重新运行相同的 30 个初态。样本已用于定位问题，回归数据仅说明这些工况的变化。

### 一次只有 2 毫秒的回触

回归中仍有两列不同。两个工件都已经离开工作台，却在下一步再次接触。判定沿用原来对连续抬升的要求。只对照最后一帧会遗漏这两个失败。

| Isaac Sim 初态 | 首次离台步 | 再接触步 | 失败阶段 |
| --- | ---: | ---: | --- |
| 1027 | 949 | 950 | 抬升 |
| 1029 | 951 | 952 | 抬升 |

## 去掉仿真真值后还剩下什么

固定俯视相机、桌面标定和关节回读。控制器从 RGB 中估计工件与目标位置，执行前检查范围和速度。模型组只允许选择一次抓放动作或拒绝。真值保留在裁判一侧。

| A01 开发集 1000–1002 | MuJoCo | Isaac Sim | 每端观察 |
| --- | ---: | ---: | --- |
| RGB 与固定控制器 | 3/3 | 3/3 | 单幅标定图与关节回读 |
| RGB 与本地 Qwen2.5-3B | 3/3 | 3/3 | 从相同观测提取的几何量与预检结果 |

模型组没有连续语言规划。三个开发初态不足以估计跨布局成功率。上述实验与 D01 传感器隔离赛道、旧 2,400 局工艺验证、外部排行榜分别报告。

## 第四个布局的首次配对

开发集之外，固定 A01 布局 4、初态 1040，两个后端各运行一次。策略只读取开发阶段相同的公开观测。启动前固定版本、工具表、预算与裁判。复判重新检查模型回执、控制轨迹、接触与停稳。

| 后端 | 模型选择 | 动作步数 | 终点平面误差 | 模型进程耗时 | 独立复判 |
| --- | --- | ---: | ---: | ---: | --- |
| MuJoCo | 抓放 | 2,926 | 1.30 mm | 358.53 s | 通过 |
| Isaac Sim | 抓放 | 2,926 | 0.63 mm | 321.45 s | 通过 |

这里仅有 **1 个配对初态**。模型进程耗时包括本地文件校验、加载与推理，仿真时钟在推理期间暂停。MuJoCo 一局离 360 秒预算仅余 1.47 秒。两次通过无法说明实时性能和跨布局成功率。

[首测登记与复判摘要](paired-results/a01-first-pair.json)　·　[首测代码](https://github.com/terrense/aubo-rua-mujoco-bench/tree/7eb2326f41b66e0e220537760cdb28f6326c18c4)　·　[复跑与计分](REPRODUCE.md#a01-配对首测和回归)

## 双臂交接的两份历史记录

[![MuJoCo 双臂交接的全景与夹爪特写](../benchmark_release/stage3/handover.jpg)](../benchmark_release/stage3/README.md)

**MuJoCo　·　[麦克风交接与原始工艺验证](../benchmark_release/stage3/README.md)**　通过双臂共持和先后放手的事件核对交接过程。

[![Isaac Sim 双臂交接历史录像，点击观看](../legacy/isaac-import/examples/handoff/frame.png)](../legacy/isaac-import/examples/handoff/wide.mp4)

**Isaac Sim　·　[观看 16.6 秒交接录像](../legacy/isaac-import/examples/handoff/wide.mp4)　·　[浏览 48 个工单](../legacy/isaac-import/qualification/README.md)**　两份交接记录来自各自历史版本，初态和计时口径不同。图 1 的配对统计只使用 A01 的同组实验。

---

[统一运行入口](../benchmark/__main__.py)　·　[版本锁](../RUA_CORE_LOCK.json)　·　[实验限制与下一步](DEVELOPMENT_STATE.md)　·　[来源及许可](MIGRATION_AUDIT.md)

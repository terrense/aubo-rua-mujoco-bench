# 双臂装配　碰到孔边以后，再压一次有用吗？

[回到主页](../README.md) · [全部 15 次运行](../benchmark_release/research/industrial/summary.json) · [场景与控制器](../benchmark/industrial/press.py) · [独立裁判](../benchmark/industrial/judge.py) · [原工位候选库](benchmark_references.md)

![工件空中交接、矩形销碰边、退回重新对准并落座。下方为同初态三条轨迹的深度和接触力](../benchmark_release/research/industrial/press.jpg)

**这个实验改变了交付的定义。** 右侧机器人必须接过左侧机器人递来的 T 形工件，把矩形销插进实际孔洞，再松爪。投影中心到达目标、按原轨迹放低夹爪、工件停在孔口都不足以通过。

## 设计参考与区别

此前 [NVIDIA 参考清单](benchmark_references.md) 讨论了定位治具，但原转运任务把物品平放在治具上再拿走。本次单独实现了配合装配。设计参考 [Isaac Lab 2.3.2 的 Factory 与 FORGE 插销任务](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/overview/environments.html#forge)。官方 FORGE 示例把末端力观测和过载惩罚加入插接任务。这里借鉴“接触可改变后续决策，过载要单独处罚”的实验问题，使用**本地 MuJoCo 3.3.7、双龙门机构、自建几何和接触裁判**。未使用 Isaac Sim、NVIDIA 训练权重或原任务分数。

这是新增的一个工艺、五种固定初态，每种执行三个控制脚本。实验单列在 `benchmark_release/research/industrial`，与 1.0 和 1.1 历史结果分开。未使用 RUA、在线 LLM 或训练后 VLA。没有把同一个物体重复执行十五次计成十五个任务。

## 同一现场的三个选择

插座沿 Y 轴偏移 0、−9、−6、+6、+9 mm。每个偏移下的初始状态、控制目标、物理证据逐步核对，确保三支到首次碰边时完全一致。无偏移的三支全程一致。各分支重新从相同初态运行，没有修改运动中的位姿。当前对照只改变接触后的处理。

| 脚本 | 发生早期碰边时的动作 | 0 mm | 四个错位初态 | 合计 |
|---|---|---:|---:|---:|
| `blind` | 保持向下，触及 12 N 试验中断阈值即终止 | 1/1 | 0/4 | 1/5 |
| `retry` | 撤回，等时停留，再按原位置试一次 | 1/1 | 0/4 | 1/5 |
| `guarded` | 撤回，读一次插座基准标记，对准后重试 | 1/1 | 4/4 | 5/5 |

以图中的 +6 mm 案例为例。三条轨迹都在 6.790 s 达到空中共持要求，7.196 s 完成接收臂独立夹持。11.454 s 销轴碰到孔边，当次法向接触载荷达 6.458 N，插入深度几乎为零。

- 继续下压的脚本在 11.586 s 过载终止，峰值 12.095 N。记录在 [blind_+06.npz](../benchmark_release/research/industrial/blind_+06.npz)。
- 原位重试的脚本在 13.202 s 又碰边，横向误差仍约 6 mm。记录在 [retry_+06.npz](../benchmark_release/research/industrial/retry_+06.npz)。
- 重新定位的脚本在 11.770 s 达到退出要求，11.924 s 读到 +6 mm。14.396 s 达到带夹持插入要求，15.334 s 完成放稳核验，终局深度约 28.003 mm。记录在 [guarded_+06.npz](../benchmark_release/research/industrial/guarded_+06.npz)。

三支共用早期轨迹，图中重合的曲线相互遮挡。上方三张图片来自成功分支，由存档执行器目标重新积分后渲染。图中总法向载荷包含插销碰边和横梁最终落座接触。

## 哪些量来自仿真

工件由 92 g 横梁和 21 g 矩形销构成一个自由刚体。销截面 24 × 18 mm，长 28 mm。插座由四块实心挡块围成 27 × 21 mm 通孔，每边名义间隙 1.5 mm。两套滑台各有 XYZ、偏航和双指执行器。指垫通过接触摩擦夹持，无焊接或中途位姿重置。

控制脚本已知取料架、交接点和标称孔位置。力反馈取自 `mj_contactForce` 的工件与插座各接触点法向力之和，属于模拟工装载荷信号，不能当作实测腕部六维力。早期探入段的 `retry` 和 `guarded` 在读数达到 1.8 N 时触发撤回。`guarded` 可以单独读取由插座几何生成的 1 mm 量化标记位置。本次固定偏移恰好都是整数毫米，读数没有噪声，未验证图像识别。1.8、10、12 N 是此仿真工装的实验参数，未经实机标定。

裁判从每 2 ms 样本读取指垫接触、源架和孔座支撑、位置误差、方向、速度、插入深度与载荷。它不读取策略名、运行事件注释或目标偏移标签。

1. 源架夹持、独立搬运、空中共持、接收侧独持分别连续达到 100、100、80、100 ms，过程中不得丢失所有权。
2. 碰边载荷达到 1.8 N 且深度不足 2 mm 时，要求接收臂保持双指夹持，将销端撤到孔面上方至少 8 mm 并连续离开插座 80 ms。
3. 持物插入深度至少 23 mm 并持续 100 ms，横纵误差各小于 1.5 mm、相对标称姿态角误差小于 1.5°。
4. 最终松爪，横梁在插座上承重，插入深度与 28 mm 相差小于 0.5 mm，低速稳定至少 500 ms。全程载荷超过 10 N、非许可接触或丢失夹持均会被拒绝。

## 本地复判和重跑

使用仓库根的 Python 3.11 环境。第一行只读复判，第二行重建 15 个世界并逐步施加归档动作，第三行用控制脚本新跑实验。重绘图片需要 OpenGL 和中文字体，可用 `RUA_FONT` 选择字体路径。

```sh
python -m benchmark.industrial --audit benchmark_release/research/industrial
python -m benchmark.industrial --audit benchmark_release/research/industrial --replay
python -m benchmark.industrial --out runs/press01 --render
python -m unittest discover -s tests -p test_industrial.py -v
```

每条 NPZ 均提供 `initial`、`ctrl[N,12]`、`report[N,19]` 和 `columns`，可禁用 pickle 直接读取。完整回放会核对公开和隐藏信号。单元测试另检查伪造持有关系、删除回撤过程、错误落座、过载及时间缺口。更换物理求解器后若有偏差，先对比第一个不同的状态。

此组结果只表明在指定偏移和理想化装配工装下，重新读位置这个动作有用。五个初态共享一个工件、一套抓姿和一条名义路线，不能据此推断未知物体泛化或模型成功率。

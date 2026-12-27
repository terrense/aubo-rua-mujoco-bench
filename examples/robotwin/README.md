# 双臂递送长方体包裹

这是 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 的任务扩展示例，依赖上游代码、双臂机器人、资产和规划器。已检查语法与模拟接口，尚未在 SAPIEN 中验证。不要直接用示例的终态分数报告空中交接成功率。

## 集成

1. 在独立的 RoboTwin 2.0 工作副本中先跑通原始 `handover_block`。建议原生 Linux 和 NVIDIA GPU。按 [官方说明](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) 安装资产和依赖。
2. 把包内的 `envs/handover_parcel.py` 和 `description/task_instruction/handover_parcel.json` 按原路径放入仓库。两个新文件都使用独立的任务名。检查原目录没有重名文件再复制。
3. 在 `env_cfg/task_config/_eval_step_limit.yml` 追加一行 `handover_parcel: 800`，先沿用原始任务的上限。语言模板不写死左右方向，默认生成英文指令。指令库的 seen 和 unseen 只隔离措辞。
4. 在仓库根目录调用 `bash collect_data.sh handover_parcel demo_clean 0`。第一次可先在独立配置中将采集量改小。第一个参数是任务名，第二个是采集配置名，第三个是 GPU 编号。原脚本会搜索可行种子并回放，不要把同一批布局用于训练和测试。

## 改动和局限

继承 `handover_block.play_once`，沿用先抓上段、后接下段的顺序，使用相同的接触帧编号。修改了包裹尺寸、方向、初始位置、目标垫和交接底心。交接点在标称点附近采样，不能保证每次都可达。两个程序化蓝垫顶点和长块底点的编号适用于这里的 `create_box`，换其他资产后要复核。桌面默认高约 0.74 m。长方体高度 0.20 m 时，标称交接底心高度约 0.90 m。

要布局可重复，先固定种子并记录两臂起始关节、物体落稳后的实际位姿、目标垫、交接位姿和版本。把规划失败、碰撞、滑脱、交接失败、放置失败的比例按方向和尺寸分别记录。两个方向都需实测。正式基准只冻结验证通过的布局，所有被测策略使用相同的布局清单。

## 空中交接如何判定

示例只检查最终红块直立、底面四角落在垫内、接触垫面、双夹爪张开。真实空中交接额外要求按时间顺序观察到递出臂独持离桌、两臂共持、接收臂独持且物体未落桌、接收臂稳放后双方脱离。应在专家和策略各自调用的每个物理步后记录接触，按物体标识和左右手指分别汇总。不要仅因夹爪闭合便判定抓取。测试单臂直达、桌面中转、滑落后重抓、未撤手等反例。阈值需按实际夹具和仿真步长标定。

## 换成其他资产

先检查对应模型的 `model_data*.json`，在局部坐标系中确认两个不干涉的抓取区、接近方向、放置功能点。可参考[物体标注教程](https://robotwin-platform.github.io/doc/usage/object-annotation.html)。如果编号、抓取策略或放置方向变化，应重写 `play_once`，并依据新几何体改写 `check_success`。不要将长方体的 0–7 号抓姿直接套用到任意网格。

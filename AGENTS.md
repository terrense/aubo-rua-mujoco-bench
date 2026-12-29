# RUA-FactoryBench 维护入口

以本文、docs/DEVELOPMENT_STATE.md、RUA_CORE_LOCK.json 和 MIGRATION_STATUS.json 为准。旧双机任务书、历史 README、PROJECT_CHARTER 和 legacy 下的 AGENTS 已由本次单机迁移取代，保留用于追溯。不要执行其中的旧发布指令。

* 本仓维护模拟、共同任务、原生适配、可信裁判与证据。外部 ros2-multimodal-robot-collab 是唯一 Core。只在 Core 改通用 contracts、ledger、System 1 和调度。禁止 vendor fallback、第二套协议或策略主循环。
* 统一入口 python -B -m benchmark 。MuJoCo 3.3.7 与 Isaac Sim 5.1 / Isaac Lab 2.3 各用独立 CPython 3.11。Kit 仅在有许可时运行，同 GPU 串行。测试先走 CPU。real_robot 始终不支持。
* 公共输出只来自明确的观测白名单。私有状态、初态向量、专家轨迹、判分器和回放文件仅限可信进程。外部策略须先验证隔离。物理回执、独立判分、历史资格、oracle、传感和完整 RUA 分开。旧配对依据 rfb-paired-v1，预算不同禁止合分。
* 按 m/rad/s，Core xyzw，旧 WXYZ 只在边界转换。持久化提交再派发。未确认停止、无回读、未重新观察均不得恢复，不重试未知执行。原生诊断每进程只执行一个动作批次。
* 保留失败、原始字节、许可和分母。禁止改写原始证据、公开私有资产、提交 runs/、密钥或绝对路径。FactoryBench 的后续开发统一在 terrense/aubo-rua-mujoco-bench，经测试和审查后通过 PR 合入 main。旧 Isaac 仓保持原状。发布以当次授权为准。
* 离线基线仅限固定 Qwen2.5-3B-Instruct CPU 进程，详见 benchmark/runner/local_cpu/qwen.lock.json。prompt 只含公开测量与运动预检，不可传递种子、工单编号、原生目录、原始轨迹、裁判或真值。模型输出只按 JSON 数据处理。固定进程的输入限制不能当作第三方代码的系统沙箱。

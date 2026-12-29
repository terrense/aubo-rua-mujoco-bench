# 迁移审计 · 2026-12-29

|仓库|原始本机状态|迁移前 GitHub main|
|---|---|---|
|terrense/aubo-rua-mujoco-bench|原有浅克隆 3a0ea60、15fba86，均干净且为祖先。用户确认旧电脑无未同步成果|bf92ee495e1fc8ef8c648b1c599b1abe1a0e1c67|
|terrense/rua-factorybench-isaac|main 同远端。另 c620e7d 历史检出干净。主检出 readiness.py 修改与 13 个未跟踪源文件|d9903ac6ac29cf801b576f66e721586263739600|
|terrense/ros2-multimodal-robot-collab|47f7fca 干净。ef0abc1 支线上有 30 项更动含 README、test_harness 两项 UU。原处未改|6195307d198f2455781178da6be126cc91b62c9c|

Core 的任务书基线 0e377cb 是新 main 的祖先。新增 9 个提交，采用新 main 的版本化观测和运动反馈契约。历史 llm/upstream/sources.json 是 1e33bea9cd762adf357afb35c35c5a4986427d38 的旧快照，仅供旧版本复查。

## 导入与回滚

迁移提交 92e017c86c2b9a49cab897de12b94bc0dd18bc4d，双亲依次为上表前两项 main。历史源不 squash，不抓冲突标签。git merge-base --is-ancestor d9903ac6ac29cf801b576f66e721586263739600 HEAD 退出 0。导入子树和原树同为 a075effa8df9a891b5e4e8c7c34f18881b251d5d。1661 个 Git 对象对应文件全部核对。5 个 HTML 在部分本机进程中读到 TSD 封装，以 git hash-object --no-filters 复核，Git 对象与源文件逐字节一致。所有新检出关闭 autocrlf，原仓 .gitattributes 与 SHA 原样保留。

本地交付的 Recovery/ 保存两份全 refs bundle、verify 记录对应的 SHA256、原始文件清单、分支标签、工作树审计和 Isaac 增量。两仓无子模块或 LFS 文件。独立恢复用 git clone <bundle> <空目录>，Isaac 如需恢复本地工作，在 d9903ac 上解开 isaac-delta.zip，再按 isaac-delta.json 核验（勿重复 apply patch）。增量仅云端传输、单独评审、预检及测试，未设为统一运行依赖。旧 RUA 冲突支线保留，禁止自动择边。远端 Issues、PR、Release、Wiki、Stars 未迁移，不归档或删除。

两个来源仓在迁移时均为公开仓库。仓库可见性不改变各项资产的许可范围。没有覆盖全部资产的统一再分发授权。保留 legacy/isaac-import/NOTICE.md、RoboTwin MIT、AUBO 来源与包声明，AUBO 单独许可文本未齐。Kit、CUDA、权重不分发。

## 验证口径

CPU 固定 requirements.txt，Kit 固定历史 requirements-gpu.txt 对应的独立环境。详见 MIGRATION_STATUS.json 和本机 Evidence/。catalog.audit 对 tasks、objects、cases 原始字节及 2400 个记录的六字段初态投影、类型、record_sha256、trajectory_sha256、资产、布局逐一复核。总计 8 族、48 工单、240 布局、100 物体，未据此产生正式配对分。

MuJoCo stage3.audit --require-replay 核查 2400 条归档和 240 个历史摘要。另实际 --verify --codes B01 D01 --seeds 1000 严格复跑 0/2。B01 仅轨迹哈希不同，D01 另有 7 个浮点字段，最大绝对差 2.73e-13。各自再积分两次结果本机可重复，原物理检查 2/2。保留严格失败，不重写历史。Isaac 旧录原判 48/48 与独立复判 39/1/8 分开。旧 Kit 两工位重置 250 步只验证初态。

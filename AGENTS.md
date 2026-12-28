# 维护入口

先读 [README](README.md)、[项目约定](PROJECT_CHARTER.md)、[验收协议](docs/protocol.md)和[日志](EXPERIMENT_LOG.md)。原仓固定在 15fba868c0e4b7fa2c0e06efd31204012a0e62e4。本仓只维护 Isaac Sim 路线。默认离线验证，勿启动外部模型或改动旧 MuJoCo 环境。

- 配对定义在 `catalog/`。第三阶段开发代码在 `factorybench/`。`vendor/stage3` 只作固定依赖，更新需同步来源、资产与审计。
- 先运行 `python -B -X utf8 tools/check.py`。涉及动力学、资产、证据或判据时加 `--full`。启动 Kit 用独立 GPU 解释器。先完成 NVIDIA 许可确认，再按使用者的会话许可启动。
- 每次运行创建新的 `runs/` 子目录。失败、成功分别保存，独立核对证据。不要通过改阈值、把工件附着到夹爪、变更故障分母或替换失败录像获得通过。
- 旧交接、车间样板不进入第三阶段分母。`catalog` 不存策略私有输入。不得把隐藏故障、物理真值、裁判文件和旧解算轨迹转交策略。
- 更新时先审查实测结果，明确变更版本和失败历史，再更新摘要、文档和浏览页。不要仅为通过校验重写 `evidence/sha256.json`。密钥、原始现场记录、虚拟环境、缓存和本机绝对路径不得入库。

第三阶段在线验收见 [逐项说明](docs/qualification.md) 和 [录像索引](qualification/README.md)。复现原批次使用对应工单与批次参数。新增实验写入独立目录，保留首轮及失败记录。发布前用 `python -B -m factorybench.qualify --replay --decode` 核验，禁止用重渲染替换物理结果。

# 复现和追加对照 · rfb-paired-v1

2026-12-28，Windows，本地分支 `codex/aubo-stage3-2400`，HEAD `15fba868c0e4b7fa2c0e06efd31204012a0e62e4`。首次 `git status --short` 空。最初执行时新增内容尚未提交。换机请从本页的发布命令重新导出当前契约，再按新摘要分组。所有命令在 D 盘实体仓执行。冻结版、旧台账、上游快照和另一端结果只读。新积分、纯重判、旧策略前缀分叉的含义见[实验记录](paired.md)。

**换机提示**　下列摘要指向原始本地交换区。新机器没有这些 READY 时，在初始化 Python、依赖目录和交换目录后，先按[新机器复现步骤](benchmark-scope.md)导出当前工作树的契约，用输出摘要设置环境变量。不同提交的包不混用。新实验和旧的配对报告分开保存。

## 干净终端

本机使用已有依赖目录。旧台账在本仓，数据盘仓和交换目录是两个不同目录。普通全新环境可按本仓 requirements 安装锁定版本并略过本机的三个库目录。Python 3.11.15，MuJoCo 3.3.7，NumPy 2.3.5，Pillow 12.0.0，imageio-ffmpeg 0.6.0。物理运行不需要 CUDA。

```powershell
Set-Location -LiteralPath 'D:/CodexBench/2026-12-26/new-chat/outputs/aubo-rua-mujoco-bench'
$py='D:\anaconda\envs\feng\python.exe'
$env:RFB_EXCHANGE='D:\RUA-FactoryBench-exchange'
$env:RFB_CONTRACT_SHA256='5b0eecad6ca7c41da72376f3ee3a93b1571c767d7e88b6368a87c948e10262f1'
$interval='9882ff36c2cd69cb61411381956b62539ada3106fca14dacd1af01a7033cbd3b'
$mu=Join-Path $env:RFB_EXCHANGE 'results\mujoco'
$contract=Join-Path $env:RFB_EXCHANGE "contracts\$env:RFB_CONTRACT_SHA256"
$env:TEMP=(New-Item -ItemType Directory -Force -Path runs).FullName
$env:TMP=$env:TEMP
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONPATH=(Get-Location).Path+';'+(Resolve-Path '../../work/prep_lib').Path+';'+(Resolve-Path '../../work/mj_lib').Path+';'+(Resolve-Path '../../work/vid_lib').Path
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $py -B tools/paired.py doctor
& $py -B tools/paired.py --contract $interval check-contract
& $py -B tools/paired.py check-contract
& $py -B "$contract\check.py"
```

最后一行只需要标准库。已经有两个 READY，必须锁定交互版或显式指定早期版。上游最小客户端是 `judge/public.py` 的 `serve()`。每一方本地先核对 manifest、SHA256SUMS、READY 和自测结果。不执行对方提供的任意脚本。仅当交换区无本端发布包且要重建时在同一源树执行下面两行。发布内容包含 git 源提交，换提交后按新摘要分层。

```powershell
& $py -B tools/paired.py export-contract --intervals-only
& $py -B tools/paired.py export-contract
```

## 原始回归和独立对照

```powershell
git status --short
git rev-parse HEAD
git branch --show-current
& $py -B -m benchmark.stage3.audit --require-replay
& $py -B -m benchmark.stage3.run --verify --codes B01 --seeds 1000 --jobs 1
& $py -B -m unittest discover -s tests -p 'test_shopfloor*.py'
& $py -B -m unittest discover -s tests -p 'test_paired*.py'
& $py -B -m unittest discover -s tests -p 'test_stage3*.py'
& $py -B -m benchmark.pairing.shared.interval_vectors
& $py -B -m benchmark.pairing.interval_run --pilot
& $py -B -m benchmark.pairing.interval_run --jobs 2
& $py -B -m benchmark.pairing.interval_run --regrade runs/intervals-e9a16ba71732
& $py -B -m benchmark.pairing.interval_publish runs/intervals-e9a16ba71732 --contract $interval
& $py -B -m benchmark.pairing.weights_history
& $py -B -m benchmark.pairing.legacy_score
& $py -B -m benchmark.pairing.legacy --jobs 2
& $py -B -m benchmark.pairing.geometry_probe --jobs 2
& $py -B -m benchmark.pairing.geometry_probe_review runs/geometry-7c575da8b949
& $py -B -m benchmark.pairing.blind
```

本机已有的原始目录可直接复判。若在其他路径重新积分，将复判或发布参数替换为命令打印的全新目录。生成盲测草案不会冻结正式测试集。原始真值专家 50 例验证使用 `stage3.run.execute(DEST, case, verify=True)`，等价的批处理命令如下。

```powershell
& $py -B -m benchmark.stage3.run --verify --codes B01 C04 D01 D06 H02 --seeds 1000 1001 1012 1013 1024 1025 1036 1037 1048 1049 --jobs 3
```

## 最小闭环

```powershell
& $py -B tools/paired.py run --track base --groups 1 --jobs 3
& $py -B tools/paired.py run --track weights --groups 1 --jobs 3
& $py -B tools/paired.py run --track belt --groups 1 --clocks 0 1 --modes open rule --jobs 1
$pilot=Join-Path $mu 'belt-20261228T020920Z-798a7bc5'
& $py -B tools/paired.py regrade $pilot
& $py -B -m benchmark.pairing.diagnose_belt $pilot
& $py -B -m benchmark.pairing.viewer $pilot "runs/trace-$([guid]::NewGuid()).html"
```

上面 `$pilot` 指向本机已封存的 12 回合。复跑时换成新输出的 run_id。每个步骤检查 `$LASTEXITCODE`。外部策略示例用快照中的 Decide 和 Finish 类型、公开规则与本地 JSONL 通信，不需密钥。该回合单列，不与内置基线相加。

```powershell
$adapter=(Resolve-Path benchmark/pairing/rua_policy.py).Path
& $py -B tools/paired.py run --track belt --groups 1 --clocks 0 --modes rule --budget 48 --jobs 1 --client $py -I -B -u $adapter
```

`--client` 以及其后的命令放在最后。自定义客户端首先接收 `{"hello":1}`，返回 `{"ready":true}`。每行 UTF-8 JSON，按 obs、history 和 mode 选择一个请求。向外返回一行，例如 `{"op":"act","skill":"inspect","args":{},"request_id":"a1","obs_seq":0}`。省略传输 ID 和 obs_seq 时由本地桥补齐。首帧模式首行输出 `{"schedule":[...]}`，包含 Finish。只有在信任外部程序且不带敏感参数时使用，本仓在命令行留存复现参数。策略哈希需另锁其依赖和模型权重才能用于正式模型评测。

## 扩展矩阵

```powershell
& $py -B tools/paired.py run --track base --groups 10 --jobs 5
& $py -B tools/paired.py run --track weights --groups 10 --jobs 5 --modes rule open masked
& $py -B tools/paired.py run --track belt --groups 10 --clocks 0 --modes open rule --budget 48 --jobs 5
& $py -B tools/paired.py run --track belt --groups 10 --clocks 1 --modes open rule --budget 48 --jobs 1
& $py -B -m benchmark.pairing.poll --repeats 2
& $py -B tools/paired.py run --track belt --groups 1 --clocks 0 1 --modes delegated default --budget 48 --jobs 1
foreach ($n in 32,64) {
    & $py -B tools/paired.py run --track belt --groups 1 --clocks 1 --modes rule delegated default --budget $n --jobs 1
}
& $py -B tools/paired.py run --track belt --groups 10 --clocks 1/8 1/4 --modes open rule --budget 48 --jobs 1
```

非零时钟独占交换根 `timing.lock` 的第 0 字节。若对端进程持有，等对端释放或先做只读整理。文件存在本身不意味着忙。禁止与录像或另一项负载实测并发。分开执行可在一个批次中断后只重开缺失批次。批次未完成时目录以点开头，没有 READY 的结果不参加合并。保留原有失败。每个封存批次包含全量随机顺序计划、逐例公开和私有数据以及 SHA256SUMS。历史前缀为注入等待，poll 为旧实时环，交互试验使用本地策略进程实际耗时。

## 只读复核和增量合并

```powershell
$ids=@(
    'base-20261228T020436Z-5d5cfe65'
    'weights-20261228T020606Z-732af48f'
    'belt-20261228T021012Z-ddeeaebb'
    'belt-20261228T021244Z-e76d55c7'
    'belt-20261228T022401Z-e62906e0'
    'belt-20261228T022143Z-97c8a221'
    'belt-20261228T022236Z-b6b31855'
    'belt-20261228T022317Z-3d174569'
)
$runs=@($ids | ForEach-Object { Join-Path $mu $_ })
& $py -B tools/paired.py regrade $runs[0]
& $py -B tools/paired.py aggregate @runs
& $py -B -m benchmark.pairing.validate_batch --jobs 4 @runs $pilot
& $py -B -m benchmark.pairing.reset_check --jobs 2 @runs
$out="runs/metrics-$([guid]::NewGuid())"
& $py -B -m benchmark.pairing.metrics --out $out @runs
& $py -B -m benchmark.pairing.policy_check --out "$out/client.json" @runs
& $py -B tools/paired.py compare $runs[0]
& $py -B -m benchmark.pairing.crosswalk --mu @runs
```

`validate_batch` 独立读逐步物理证据，并输出来源、判分和授权对照。`reset_check` 重建不同物理条件下的复位和旧档采样边界，未重跑全程。`policy_check` 只用客户端已接收的字段重新选动作，逐轮比较固定客户端输出。它只适用于内置客户端。早期两组 base、weights 从 Python 的 `-c` 调用相同 runner，原 run.json 的 command 只有 -c，等价 CLI 已由 configuration 还原至 client.json。

对方同步后，只选择**同摘要、无重复键**的正式批次。支持对方按不同 batch 切分。不要把同一策略和预算的小样与扩展批叠加。下列代码从可用 READY 中筛选交互版。若出现重复键，按对方批次登记明确选择正式目录，不自动去重。

```powershell
$peerRoot=Join-Path $env:RFB_EXCHANGE 'results\isaac'
$peers=@(Get-ChildItem -LiteralPath $peerRoot -Directory -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName 'READY') } |
    Where-Object { (Get-Content (Join-Path $_.FullName 'run.json') -Raw -Encoding UTF8 | ConvertFrom-Json).contract_sha256 -eq $env:RFB_CONTRACT_SHA256 } |
    ForEach-Object { $_.FullName })
if ($peers.Count) {
    & $py -B -m benchmark.pairing.crosswalk --mu @runs --isaac @peers
} else {
    & $py -B -m benchmark.pairing.crosswalk --mu @runs
}
```

输出新建在本仓 runs/crosswalk-*，包括 `report.json`、`rows.jsonl` 和 `differences.csv`。单批标准库入口为 `& $py -B "$contract\check.py" $runs[0] $peers[0]`，只比较包内原始键。正式比较使用上方 crosswalk，额外检查 prompt_hash 并报告几何、质量、关节与事件首差。不同权限、时钟、预算的结果分列，全外连接保留缺端行。版本冲突、同一主键重复、长度或摘要不匹配不得自动修补。完整性检查不等于证明采集者可信。对端仍需用相同判分器在自己的物理原始信号上复判。

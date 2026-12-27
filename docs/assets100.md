# 100 个载荷的来源和验证

每个上游类别选一个实例，包括 `018_microphone`。每件货物都有自己的凸碰撞网格、简化外形和协议质量。实验测量同一工装转运不同载荷时的表现。使用标准夹把时，**100 个类别不能等同于 100 种裸物抓取技能**。瓶类等近邻类别可能外形相似，按 ID 隔离的测试也无法保证几何家族完全隔离。

![100 个载荷的 MuJoCo 渲染图，按上游编号排序](../benchmark/factory/assets/overview.jpg)

图中展示简化外形，颜色按编号分配。未使用上游纹理。实际任务可选择只渲染碰撞外壳。图中编号沿用上游，缺号代表该类别未入选。

## 哪里可以核对

- [类别清单](../benchmark/factory/assets/catalog.json)列出上游目录名、实例编号、中文简称和协议质量。以 ID 为准。中文说明便于看图，不能当作上游标注。质量是为缩比工件指定的仿真参数，范围 25–95 g，未从实物测量。实际总质量还取决于载具。
- [来源及哈希](../benchmark/factory/assets/provenance.json)逐件列出 GLB 和元数据路径、各自的 SHA-256、几何数组摘要、AABB 三轴尺寸、近似凸体积、面数和工具版本。
- [RoboTwin-OD 文档](https://robotwin-platform.github.io/doc/objects/index.html)介绍了多种资产来源。这里仅选 `objects.zip` 中编号 001–120 下有刚体 `collision/baseN.glb` 的类别，从 111 个候选中手工筛选 100 个，各取文件编号最小的可用变体。未选编号为 022、055、063、064、066、068、075、086、105、108、114。没有引入额外 Objaverse 或可动关节资源包。该筛选面向转运，未按工业行业分布抽样。
- 上游为 RoboTwin Team 的 [RoboTwin 2.0 数据集](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)，数据卡标注 MIT。随附 [RoboTwin 项目版权与许可原文](../benchmark/factory/assets/LICENSE.RoboTwin)，来源为[项目 LICENSE](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE)。此记录仅说明来源和已有声明，没有逐件取得独立授权。再次分发时应保留上游归属并核对适用条款。

## 几何约定

```python
from benchmark.factory.assets import catalog, mesh, surface_mesh

row = next(x for x in catalog() if x["id"] == "018_microphone")
vertices, faces = mesh(row["id"])
visual_v, visual_f = surface_mesh(row["id"])
print(row["mass_kg"], vertices.shape, faces.shape)  # 0.062 (126, 3) (248, 3)
```

两个接口均返回独立可写的米制顶点数组和从零起算的三角面索引。麦克风包围盒约为 20.18 × 20.17 × 68.00 mm。所有载荷以原几何的轴对齐包围盒中心为原点，最长边统一为 68 mm，各轴比例保留。包围盒中心可能偏离质心。

1. 从上游碰撞 GLB 解析节点变换、合并重复顶点和移除退化三角形。配套 JSON 用于来源核对，不套用原场景的缩放或夹爪标签。
2. 从 162 个方向取支撑点并求凸包，得到 50–162 个顶点的碰撞代理。它适用于刚性载荷的外侧接触，无法表达杯腔、套环穿孔和细小凹槽。
3. 简化源表面至最多 1,400 个三角形，并校正三轴包围盒。若在同一刚体添加外观层，设 `mass="0" contype="0" conaffinity="0"` 避免重复计重和接触。表面层不保证封闭。
4. 每件输出一个压缩 NPZ。顶点为小端 float32，索引为小端 uint16。按 `collision_f`、`collision_v`、`surface_f`、`surface_v` 顺序串联 C 序原始字节，计算 `shape_sha256`，避免压缩器差异影响结果。

## 离线校验与重建

日常运行使用仓库自带的 100 份 NPZ（共 1,425,512 字节）。在仓库根目录可单独验证，不下载原始数据。

```powershell
python -B -m unittest discover -s tests -p test_assets100.py -v
```

本次在 Windows、Python 3.11.15、MuJoCo 3.3.7 下实测。100 份几何摘要和 100 组凸包顶点集合均互异。每件均独立编译为有自由关节的刚体，从 10 cm 高度释放，在默认重力下运行 500 步。100 件末帧均与地面接触，质量及主惯量正常，状态有限且无 MuJoCo 警告。这项检查仅证明几何可载入和接触稳定性初筛。可解性还需单独运行相应任务的参考执行器并通过判分。

首次准备时复用本地缓存，用分段请求补齐缺失的文件。所有 200 个源成员经固定 ZIP 索引的 CRC32 核对，解压后合计 51,621,548 字节。清单内的归档标识来自原始下载记录，未为本次分段下载重算整包哈希。重建会验证每个成员的 SHA-256，随后逐件核验衍生数组。已用这 200 个文件重新封装小型 ZIP，运行下述提取和构建程序，复得逐字节相同的来源清单。

仅在需要从原始数据复现时，才需将[固定版本 objects.zip](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/3dc3b798668feb99ac61cc9086d84cbcc3d79186/objects.zip)保存至 D 盘（约 3.74 GB）。提取器只写入所选文件。请使用新的输出路径，已有目录会被拒绝。下面的命令假设已经激活 D 盘的独立 Python 环境。

```powershell
$env:TEMP = "D:\RoboTwin"
$env:TMP = $env:TEMP
$env:OPENBLAS_NUM_THREADS = "1"
python -m pip install --no-cache-dir numpy==2.3.5 scipy==1.17.1 trimesh==4.7.4 fast-simplification==0.1.12
python -B -m benchmark.factory.assets.extract --archive D:\RoboTwin\objects.zip --out D:\RoboTwin\selected
python -B -m benchmark.factory.assets.build --source D:\RoboTwin\selected --out D:\RoboTwin\rebuilt
```

可选图谱使用 MuJoCo 和 Pillow 12.0.0。默认读 Windows 微软雅黑，其他平台可传入 `--font` 指定含中文的本地字体。渲染需要可用的 OpenGL 上下文，像素不参与任务判分。

```powershell
python -B -m benchmark.factory.assets.sheet --out D:\RoboTwin\overview.jpg
```

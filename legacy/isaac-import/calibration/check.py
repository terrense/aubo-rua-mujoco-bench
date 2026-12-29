"""Offline calibration packet builder and validator. stdlib only. No control I/O."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

# 值表每行是一个可解释的标量。矩阵、波形和身份字段保留在原始包。
FIELDS = {
    "G": "左基座X:mm 左基座Y:mm 左基座Z:mm 右基座X:mm 右基座Y:mm 右基座Z:mm B中心X:mm 台高:mm 台面沿X坡度:mrad 台面沿Y坡度:mrad 料车中心Y:mm",
    "A": "法兰横偏:mm 工具伸出:mm 指垫中心距:mm TCP位置误差:mm TCP角误差:deg 关节跟踪误差:rad 目标到运动延迟:ms",
    "J": "单指厚:mm 开口:mm 单指夹力:N 滑块速度:mm/s 空回:mm 指垫压陷:mm 触力零偏:N 力通道延迟:ms",
    "O": "质量:g 全长:mm 头部宽:mm 尾部宽:mm 轮廓偏差:mm 质心X:mm 质心Y:mm 质心Z:mm 质心处轴向惯量:kg*m^2",
    "F": "法向力:N 起滑切力:N 滑动切力:N 有效静摩擦比:1 有效动摩擦比:1 加载压陷:mm 卸载残余压陷:mm",
    "R": "静置滚角极差:deg 静置横移:mm 初速:mm/s 初始滚速:rad/s 净滚角:deg 滚停时间:s 滚停距离:mm 轴横向滑动:mm",
    "B": "接触前速度:mm/s 接触至脱爪:ms 压陷峰值:mm 法向峰值:N 20ms滑均峰值:N 同窗冲量:N*s 脱爪后净滚角:deg 脱爪后平移:mm",
    "H": "离台抬高:mm 左独持:ms 空中共持:ms 右独持:ms 终局连续稳定:ms X偏差:mm Y偏差:mm Z偏差:mm 总角差:deg 线速:mm/s 角速:rad/s",
    "M": "接收指最小载荷:N 接收滑块偏差:mm 递出指最小载荷:N 判定耗时:ms 误松开次数:count",
    "S": "滑移起点相对时间:ms 相对位移峰值:mm 最小指力:N 触发至停稳:ms 滑移前已报警次数:count 漏报次数:count 掉件次数:count",
    "T": "连续空载证据:ms 二次动作次数:count 未知回执后重发次数:count 二次动作后共持:ms",
    "L": "托盘起点X:mm 实际行程:mm 托盘稳态有符号速度:mm/s 停机请求至驱动撤销:ms 撤销后制动距离:mm 停稳盘心X:mm 载物相对滑移:mm",
    "P": "触发深度:mm 复位深度:mm 按压峰值力:N 触发至电信号:ms 电信号至驱动反馈:ms 重复触发次数:count",
    "D": "光学触发位置X:mm 光学触发至通知:ms 主动复核耗时:ms 通知丢失次数:count 主动漏检次数:count",
    "W": "整车最小停车余量:mm B中心X:mm 空盘回程速度:mm/s 归位偏差:mm 回程载物次数:count 归位后物体位移:mm",
    "C": "焦距fx:px 焦距fy:px 主点cx:px 主点cy:px 重投影误差:px 台面深度偏差:mm 深度空洞比例:% 配准误差:px 横向定位误差:mm 偏航误差:deg",
    "V": "照度:lx 曝光:ms 色温:K 灰卡亮度:DN 图像边缘扩展宽:px RGB到深度时差:ms 曝光至接收延迟:ms",
    "K": "同步残差:ms 时钟漂移:ppm 丢帧次数:count 观测到决策:ms 决策到回执:ms 命令到机械响应:ms",
}
METRICS = {key: dict(pair.split(":") for pair in row.split()) for key, row in FIELDS.items()}
HEAD = ("批次", "组", "用途", "场次", "来源", "对象及序号", "工位及条件", "仪器及校准记录",
        "主通道原生Hz", "独立次数", "时钟及同步方法", "负责人及日期", "原始包相对路径", "原始包SHA256")
VALUE = ("批次", "量", "单位", "数值", "标准不确定度", "统计及估计方法", "备注")
SPLITS = ("标定", "验证")
ORIGINS = ("实测", "既有实测日志", "离线回放", "纯仿真")
FILES = ("batches.csv", "values.csv")


def generate(folder, groups):
    folder.mkdir(parents=True, exist_ok=False)
    batches, values = [], []
    for g in groups:
        for kind, suffix in zip(SPLITS, ("fit", "hold")):
            uid = f"{g}_{suffix}"
            batches.append([uid, g, kind] + [""] * (len(HEAD)-3))
            for metric, unit in METRICS[g].items():
                values.append([uid, metric, unit, "", "", "", ""])
    for name, fields, rows in zip(FILES, (HEAD, VALUE), (batches, values)):
        with (folder / name).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def number(value):
    try:
        n = float(value)
        if math.isfinite(n):
            return n
    except ValueError:
        pass
    raise ValueError(f"非有限数值或缺测 {value!r}")


def read(folder, name, fields):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        if tuple(next(rows, ())) != fields:
            raise ValueError(f"{name} 表头不符")
        for n, row in enumerate(rows, 2):
            if len(row) != len(fields):
                raise ValueError(f"{name} 第 {n} 行列数不符")
            yield n, [x.strip() for x in row]


def validate(folder, groups, real=False):
    errors, batches, seen, pools, used, cache = [], {}, set(), set(), {}, {}
    folder = folder.resolve()
    for n, row in read(folder, FILES[0], HEAD):
        uid, g, split, session, source, _, _, _, rate, count, _, _, raw, pin = row
        try:
            missing = [k for k, v in zip(HEAD, row) if not v]
            if missing:
                raise ValueError("缺 " + "/".join(missing))
            if uid in batches or g not in groups or split not in SPLITS:
                raise ValueError("批次重复、组别或用途无效")
            if source not in ORIGINS or (real and source not in ORIGINS[:2]):
                raise ValueError("来源无效或没有实测证据")
            if number(rate) < 0 or (number(rate) == 0 and g not in ("G", "O")):
                raise ValueError("原生采样率无效")
            if not count.isdecimal() or int(count) < 1:
                raise ValueError("独立次数须为正整数")
            # Restrict raw files to local regular files inside this packet.
            relative = Path(raw)
            if relative.anchor or ".." in relative.parts or ":" in raw:
                raise ValueError("原始包须为目录内的相对路径")
            path = (folder / relative).resolve()
            if not path.is_relative_to(folder) or not path.is_file():
                raise ValueError("原始包越界或缺失")
            if path not in cache:
                cache[path] = digest(path)
            if cache[path] != pin.lower():
                raise ValueError("原始包 SHA256 不符")
            for key in (("场次", session.casefold()), ("原始包", pin.lower())):
                if used.get(key, split) != split:
                    raise ValueError(key[0] + "跨标定与验证复用")
                used[key] = split
            batches[uid] = g
            pools.add((g, split))
        except (ValueError, OSError) as exc:
            errors.append(f"batches.csv 第 {n} 行 {uid} · {exc}")
    for n, row in read(folder, FILES[1], VALUE):
        uid, metric, unit, value, uncertainty, method, _ = row
        try:
            if uid not in batches:
                raise ValueError("没有匹配的有效批次")
            if (uid, metric) in seen:
                raise ValueError("重复量")
            if METRICS[batches[uid]].get(metric) != unit:
                raise ValueError("未知量或单位不符")
            v, u = number(value), number(uncertainty)
            if not method or u < 0:
                raise ValueError("缺统计方法或标准不确定度为负")
            if unit == "count" and (v < 0 or not v.is_integer()):
                raise ValueError("事件数须为非负整数")
            if unit == "%" and not 0 <= v <= 100:
                raise ValueError("比例须在 0 至 100 之间")
            seen.add((uid, metric))
        except ValueError as exc:
            errors.append(f"values.csv 第 {n} 行 {uid}/{metric} · {exc}")
    for g in groups:
        for split in SPLITS:
            if (g, split) not in pools:
                errors.append(f"{g} 缺{split}批次")
    for uid, g in batches.items():
        lost = [k for k in METRICS[g] if (uid, k) not in seen]
        if lost:
            errors.append(uid + " 缺有效量 " + "/".join(lost))
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("init", "check"))
    p.add_argument("folder", type=Path)
    p.add_argument("--groups", default="".join(FIELDS), help="组号连写，默认全部")
    p.add_argument("--real-only", action="store_true", help="仅接受声明为实测或既有实测日志的批次")
    a = p.parse_args()
    groups = a.groups.upper()
    if not groups or len(set(groups)) != len(groups) or not set(groups) <= set(FIELDS):
        p.error("组号为空、重复或未知")
    try:
        if a.mode == "init":
            generate(a.folder, groups)
            print("已生成空表", a.folder, groups)
            return 0
        errors = validate(a.folder, groups, a.real_only)
    except (ValueError, OSError, csv.Error) as exc:
        p.error(str(exc))
    print(f"范围 {groups}，实测来源声明限制 {a.real_only}，问题 {len(errors)} 项")
    for err in errors[:20]:
        print(err)
    if errors:
        print("资料不完整。缺测请注明原因，切勿编造数值。")
        return 1
    print("仅校验表单与摘要一致性。未认证原始数据、设备安全或实机性能。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


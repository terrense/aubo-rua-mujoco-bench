"""JSON queries for the pinned MuJoCo Stage 3 inventory."""
import argparse
import csv
import json
import sys
import zlib

from . import audit, cases, objects, resolve, tasks


def layout_id(value):
    value = value.upper()
    if value.startswith("L"):
        value = value[1:]
    if value not in ("0", "1", "2", "3", "4"):
        raise argparse.ArgumentTypeError("布局须为 0–4 或 L0–L4")
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m catalog",
                                     description="RUA-FactoryBench 第三阶段开发集离线索引")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit", help="核对三张原表与初态投影")
    p.add_argument("--source", help="额外核对上游第三阶段目录和全部原始记录")
    p.add_argument("--git-index", action="store_true", help="对照 Git 暂存区的数据文件字节")
    p = sub.add_parser("resolve", help="解析单个完整初态，仅供场景构建")
    p.add_argument("task", type=str.upper)
    p.add_argument("layout", type=layout_id)
    p.add_argument("seed", type=int)
    p = sub.add_parser("list", help="筛选初态索引，默认列出全部 2400 条")
    p.add_argument("--task", type=str.upper)
    p.add_argument("--layout", type=layout_id)
    p.add_argument("--seed", type=int)
    p.add_argument("--asset")
    p = sub.add_parser("tasks", help="查询工单及布局")
    p.add_argument("--task", type=str.upper)
    p = sub.add_parser("objects", help="查询上游物体清单与直接举升见证")
    p.add_argument("--asset")
    a = vars(parser.parse_args(argv))
    fn = {"audit": audit, "resolve": resolve, "list": cases, "tasks": tasks,
          "objects": objects}[a.pop("command")]
    try:
        result = fn(**a)
    except (OSError, EOFError, zlib.error, csv.Error) as exc:
        parser.error(f"读取失败 ({type(exc).__name__})")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()

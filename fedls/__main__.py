from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import cast

from .cases import Case, cases


def select_cases(names: list[str] | None, indices: list[int] | None) -> tuple[Case, ...]:
    matrix = cases()
    if names is not None:
        by_name = {case.id: case for case in matrix}
        unknown = set(names) - by_name.keys()
        if unknown:
            raise ValueError(f"未知实验条件：{', '.join(sorted(unknown))}")
        return tuple(by_name[name] for name in dict.fromkeys(names))
    if indices is not None:
        if any(not 0 <= index < len(matrix) for index in indices):
            raise ValueError(f"实验编号须在 [0, {len(matrix) - 1}] 内")
        return tuple(matrix[index] for index in dict.fromkeys(indices))
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="复现 FedLS 训练与推理联合优化实验")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="准备并校验官方数据与客户端划分")
    prepare_parser.add_argument("--data", required=True, type=Path)
    commands.add_parser("list", help="列出正式实验的编号和参数")
    run_parser = commands.add_parser("run", help="执行或恢复实验条件")
    run_parser.add_argument("--data", required=True, type=Path)
    run_parser.add_argument("--output", required=True, type=Path)
    run_parser.add_argument("--checkpoint-dir", required=True, type=Path)
    filters = run_parser.add_mutually_exclusive_group()
    filters.add_argument("--case", action="append", help="条件标识，可重复指定")
    filters.add_argument("--case-index", type=int, action="append", help="从 0 开始编号，可重复指定")
    run_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run_parser.add_argument("--rounds", type=int, help="用于短跑验证的总轮数")
    run_parser.add_argument("--stop-after", type=int, help="到指定轮次保存后暂停")
    run_parser.add_argument("--checkpoint-interval", type=int, default=250)
    report_parser = commands.add_parser("report", help="验收正式矩阵并重绘图 3–7")
    report_parser.add_argument("--results", required=True, type=Path)
    report_parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.command == "prepare":
        from .data import prepare

        prepare(cast(Path, args.data))
    elif args.command == "list":
        print(json.dumps([case.as_record() | {"index": index} for index, case in enumerate(cases())], indent=2))
    elif args.command == "run":
        from .runner import configure_device, run_case

        device = configure_device(cast(str, args.device))
        selected = select_cases(cast(list[str] | None, args.case), cast(list[int] | None, args.case_index))
        rounds = cast(int | None, args.rounds)
        if rounds is not None and rounds < 1:
            parser.error("--rounds 至少为 1")
        for case in selected:
            run_case(
                case if rounds is None else replace(case, rounds=rounds),
                cast(Path, args.data),
                cast(Path, args.output),
                cast(Path, args.checkpoint_dir),
                device,
                checkpoint_interval=cast(int, args.checkpoint_interval),
                stop_after=cast(int | None, args.stop_after),
            )
    else:
        from .report import report

        report(cast(Path, args.results), cast(Path, args.output))


if __name__ == "__main__":
    main()

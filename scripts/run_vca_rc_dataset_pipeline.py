#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from build_rc_dataset import build_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量运行 VCA GOP16 特征提取，并与编码日志合并成最终训练数据集。"
    )
    parser.add_argument("--input-dir", required=True, help="序列输入目录，支持批量扫描。")
    parser.add_argument("--feature-dir", required=True, help="VCA 特征输出目录。")
    parser.add_argument("--log-dir", required=True, help="编码日志目录。")
    parser.add_argument("--output", required=True, help="最终数据集 CSV 输出路径。")
    parser.add_argument(
        "--vca-bin",
        default=r"E:\Git\VCA\build\source\apps\vca\Debug\vca.exe",
        help="vca 可执行文件路径。",
    )
    parser.add_argument(
        "--extensions",
        default=".y4m,.yuv",
        help="扫描的输入后缀，逗号分隔，默认 .y4m,.yuv。",
    )
    parser.add_argument("--intra-period", type=int, default=125, help="VCA GOP 长度，默认 125。")
    parser.add_argument("--pass", dest="pass_name", default="pass2", choices=["pass1", "pass2"])
    parser.add_argument("--threads", type=int, default=0, help="传给 VCA 的线程数，默认 0。")
    parser.add_argument("--frames", type=int, default=0, help="传给 VCA 的最大帧数，默认 0 表示全部。")
    parser.add_argument("--skip", type=int, default=0, help="传给 VCA 的起始跳帧数，默认 0。")
    parser.add_argument("--input-res", default="", help="raw yuv 时必填，格式 WxH。")
    parser.add_argument("--input-depth", default="", help="raw yuv 时必填，例如 8。")
    parser.add_argument("--input-csp", default="", help="raw yuv 时必填，例如 420。")
    parser.add_argument("--input-fps", default="", help="可选，传给 VCA。")
    parser.add_argument(
        "--skip-existing-features",
        action="store_true",
        help="如果特征文件已存在则跳过该序列的 VCA 提取。",
    )
    return parser.parse_args()


def discover_input_files(input_dir: Path, suffixes: set[str]) -> list[Path]:
    files = []
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        files.append(path)
    return files


def is_y4m(path: Path) -> bool:
    return path.suffix.lower() == ".y4m"


def build_vca_command(args: argparse.Namespace, input_path: Path, feature_dir: Path) -> list[str]:
    command = [
        str(Path(args.vca_bin)),
        "--input",
        str(input_path),
        "--gop16-feature-csv",
        str(feature_dir),
        "--intra-period",
        str(args.intra_period),
    ]

    if args.threads:
        command.extend(["--threads", str(args.threads)])
    if args.frames:
        command.extend(["--frames", str(args.frames)])
    if args.skip:
        command.extend(["--skip", str(args.skip)])
    if args.input_fps:
        command.extend(["--input-fps", str(args.input_fps)])

    if not is_y4m(input_path):
        if not args.input_res or not args.input_depth or not args.input_csp:
            raise ValueError(
                f"检测到 raw yuv 输入 {input_path.name}，但未完整提供 --input-res/--input-depth/--input-csp"
            )
        command.extend(["--input-res", args.input_res])
        command.extend(["--input-depth", str(args.input_depth)])
        command.extend(["--input-csp", str(args.input_csp)])

    return command


def run_vca_for_inputs(args: argparse.Namespace, input_files: list[Path], feature_dir: Path) -> dict:
    feature_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    failures = []

    for input_path in input_files:
        feature_path = feature_dir / f"{input_path.stem}.log"
        if args.skip_existing_features and feature_path.exists():
            runs.append(
                {
                    "sequence": input_path.stem,
                    "input": str(input_path),
                    "feature_log": str(feature_path),
                    "status": "skipped_existing",
                }
            )
            continue

        command = build_vca_command(args, input_path, feature_dir)
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            failures.append(
                {
                    "sequence": input_path.stem,
                    "input": str(input_path),
                    "command": command,
                    "returncode": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr,
                }
            )
            continue

        runs.append(
            {
                "sequence": input_path.stem,
                "input": str(input_path),
                "feature_log": str(feature_path),
                "status": "ok",
                "command": command,
            }
        )

    return {"runs": runs, "failures": failures}


def main() -> None:
    args = parse_args()

    input_dir = Path(args.input_dir)
    feature_dir = Path(args.feature_dir)
    log_dir = Path(args.log_dir)
    output_path = Path(args.output)
    vca_bin = Path(args.vca_bin)

    if not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")
    if not vca_bin.is_file():
        raise SystemExit(f"VCA binary not found: {vca_bin}")

    suffixes = {item.strip().lower() for item in args.extensions.split(",") if item.strip()}
    input_files = discover_input_files(input_dir, suffixes)
    if not input_files:
        raise SystemExit(f"No input files found in {input_dir} with suffixes: {sorted(suffixes)}")

    vca_summary = run_vca_for_inputs(args, input_files, feature_dir)
    if vca_summary["failures"]:
        raise SystemExit(json.dumps(vca_summary, indent=2, ensure_ascii=False))

    dataset_summary = build_dataset(feature_dir, log_dir, output_path, args.pass_name)
    pipeline_summary = {
        "input_dir": str(input_dir),
        "feature_dir": str(feature_dir),
        "log_dir": str(log_dir),
        "output": str(output_path),
        "vca_bin": str(vca_bin),
        "input_count": len(input_files),
        "vca_runs": vca_summary["runs"],
        "dataset_summary": dataset_summary,
    }
    print(json.dumps(pipeline_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

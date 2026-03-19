#!/usr/bin/env python3
import argparse
import csv
import json
import re
import shlex
from pathlib import Path
from pathlib import PurePosixPath


PASS2_RE = re.compile(r"Encoding at pass 2")
COMMAND_LINE_RE = re.compile(r"command line:\s+(.*)")
RC_RE = re.compile(
    r"RC\s+(\d+)([IOPBb])(?:\s+\([^\r\n]*?\))?\s+"
    r"qp\s+(\d+)\s+qpa\s+([0-9.]+)\s+level\s+(\d+)\s+"
    r"enh\s+(\d+)\s+fg\s+(\d+)\s+bits\s+(\d+)\s+"
    r"psnr\s+([0-9.]+)\s+mse\s+([0-9.]+)"
    r"(?:\s+vmaf\s+([0-9.]+))?",
    re.IGNORECASE,
)


def normalize_frame_type(frame_type: str) -> str:
    if frame_type in {"B", "b"}:
        return "B"
    return frame_type


def parse_x_options(raw: str) -> dict:
    result = {}
    if not raw:
        return result
    for item in raw.split(":"):
        if not item:
            continue
        if "=" in item:
            key, value = item.split("=", 1)
            result[key] = value
        else:
            result[item] = True
    return result


def parse_command_line(command_line: str | None) -> dict:
    if not command_line:
        return {}
    try:
        tokens = shlex.split(command_line, posix=True)
    except ValueError:
        tokens = command_line.split()

    parsed = {
        "raw": command_line,
        "encoder_binary": PurePosixPath(tokens[0]).name if tokens else None,
        "input_basename": None,
        "top_level": {},
        "x_options": {},
    }

    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in {"-i", "-o", "-w", "-b", "-r", "-e", "-x"} and i + 1 < len(tokens):
            value = tokens[i + 1]
            if token == "-i":
                parsed["input_basename"] = PurePosixPath(value).name
            elif token == "-x":
                parsed["x_options"] = parse_x_options(value)
            else:
                parsed["top_level"][token] = value
            i += 2
            continue
        i += 1

    return parsed


def extract_metadata(text: str) -> dict:
    command_lines = COMMAND_LINE_RE.findall(text)
    command_line = command_lines[-1].strip() if command_lines else None
    return {
        "command_line": command_line,
        "command": parse_command_line(command_line),
    }


def select_pass_segment(text: str, pass_name: str) -> str:
    if pass_name != "pass2":
        return text

    marks = list(PASS2_RE.finditer(text))
    if not marks:
        raise ValueError("pass2 marker not found")
    return text[marks[-1].start() :]


def parse_encoder_log(path: Path, pass_name: str) -> tuple[dict, dict[int, dict]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    metadata = extract_metadata(text)
    segment = select_pass_segment(text, pass_name)

    frames = []
    seen = set()
    for match in RC_RE.finditer(segment):
        frame = {
            "timestamp": int(match.group(1)),
            "type_raw": match.group(2),
            "type": normalize_frame_type(match.group(2)),
            "qp": int(match.group(3)),
            "qpa": float(match.group(4)),
            "bits": int(match.group(8)),
            "psnr": float(match.group(9)),
            "mse": float(match.group(10)),
            "vmaf": float(match.group(11)) if match.group(11) is not None else None,
        }
        key = (
            frame["timestamp"],
            frame["type_raw"],
            frame["qp"],
            frame["qpa"],
            frame["bits"],
            frame["psnr"],
            frame["mse"],
            frame["vmaf"],
        )
        if key in seen:
            continue
        seen.add(key)
        if frame["type_raw"] == "O":
            continue
        frames.append(frame)

    if not frames:
        raise ValueError("no non-overlay RC frames parsed")

    frames.sort(key=lambda item: (item["timestamp"], item["type_raw"]))

    by_timestamp = {}
    for frame in frames:
        timestamp = frame["timestamp"]
        if timestamp in by_timestamp:
            raise ValueError(f"duplicate non-overlay RC frame found at timestamp {timestamp}")
        by_timestamp[timestamp] = frame

    return metadata, by_timestamp


def parse_feature_log(path: Path) -> tuple[list[str], list[dict]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        if not reader.fieldnames:
            raise ValueError("feature file has no header")
        if "poc" not in reader.fieldnames:
            raise ValueError("feature file does not contain 'poc' column")

        rows = []
        for row in reader:
            if not row:
                continue
            normalized = {}
            for key, value in row.items():
                normalized[key] = value.strip() if isinstance(value, str) else value
            if not any(value for value in normalized.values() if value is not None):
                continue
            normalized["_poc_int"] = int(normalized["poc"])
            rows.append(normalized)

    if not rows:
        raise ValueError("feature file contains no rows")

    return list(reader.fieldnames), rows


def collect_files_by_stem(directory: Path, suffixes: set[str]) -> tuple[dict[str, Path], dict[str, list[str]]]:
    grouped = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in suffixes:
            continue
        grouped.setdefault(path.stem, []).append(path)

    unique = {}
    duplicates = {}
    for stem, paths in grouped.items():
        if len(paths) == 1:
            unique[stem] = paths[0]
        else:
            duplicates[stem] = [path.name for path in paths]
    return unique, duplicates


def extend_fieldnames(fieldnames: list[str], new_fieldnames: list[str]) -> list[str]:
    existing = set(fieldnames)
    for name in new_fieldnames:
        if name not in existing:
            fieldnames.append(name)
            existing.add(name)
    return fieldnames


def join_pair(feature_path: Path, log_path: Path, pass_name: str) -> tuple[list[str], list[dict], dict]:
    feature_fieldnames, feature_rows = parse_feature_log(feature_path)
    metadata, enc_frames = parse_encoder_log(log_path, pass_name)

    sequence_name = feature_path.stem
    input_basename = metadata.get("command", {}).get("input_basename")
    input_stem = Path(input_basename).stem if input_basename else None

    joined_rows = []
    missing_log_pocs = []
    type_mismatches = []

    for row in feature_rows:
        poc = row["_poc_int"]
        enc_frame = enc_frames.get(poc)
        if enc_frame is None:
            missing_log_pocs.append(poc)
            continue

        feature_type = normalize_frame_type(row.get("frame_type", ""))
        if feature_type and feature_type != enc_frame["type"]:
            type_mismatches.append(
                {
                    "poc": poc,
                    "feature_type": row.get("frame_type", ""),
                    "log_type": enc_frame["type_raw"],
                }
            )
            continue

        merged = {
            "sequence": sequence_name,
            "feature_file": feature_path.name,
            "encoder_log": log_path.name,
        }

        for key, value in row.items():
            if key.startswith("_"):
                continue
            merged[key] = value

        merged["enc_frame_type_raw"] = enc_frame["type_raw"]
        merged["enc_frame_type"] = enc_frame["type"]
        merged["enc_qp"] = enc_frame["qp"]
        merged["enc_qpa"] = enc_frame["qpa"]
        merged["enc_bits"] = enc_frame["bits"]
        merged["enc_psnr"] = enc_frame["psnr"]
        merged["enc_mse"] = enc_frame["mse"]
        merged["enc_vmaf"] = enc_frame["vmaf"]
        joined_rows.append(merged)

    pair_summary = {
        "sequence": sequence_name,
        "feature_file": feature_path.name,
        "encoder_log": log_path.name,
        "feature_rows": len(feature_rows),
        "joined_rows": len(joined_rows),
        "missing_log_pocs": missing_log_pocs,
        "type_mismatches": type_mismatches,
        "log_input_basename": input_basename,
        "log_input_stem_matches_feature_name": input_stem == sequence_name if input_stem else None,
    }

    dataset_fieldnames = (
        ["sequence", "feature_file", "encoder_log"]
        + feature_fieldnames
        + [
            "enc_frame_type_raw",
            "enc_frame_type",
            "enc_qp",
            "enc_qpa",
            "enc_bits",
            "enc_psnr",
            "enc_mse",
            "enc_vmaf",
        ]
    )

    return dataset_fieldnames, joined_rows, pair_summary


def write_dataset(output_path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_dataset(feature_dir: Path, log_dir: Path, output_path: Path, pass_name: str) -> dict:
    if not feature_dir.is_dir():
        raise ValueError(f"Feature directory not found: {feature_dir}")
    if not log_dir.is_dir():
        raise ValueError(f"Log directory not found: {log_dir}")

    feature_files, feature_duplicates = collect_files_by_stem(feature_dir, {".log", ".csv"})
    log_files, log_duplicates = collect_files_by_stem(log_dir, {".log"})

    common_stems = sorted(set(feature_files) & set(log_files))
    feature_only = sorted(set(feature_files) - set(log_files))
    log_only = sorted(set(log_files) - set(feature_files))

    all_rows = []
    dataset_fieldnames = []
    pair_summaries = []
    skipped_pairs = []

    for stem in common_stems:
        try:
            pair_fieldnames, joined_rows, pair_summary = join_pair(
                feature_files[stem], log_files[stem], pass_name
            )
        except Exception as exc:
            skipped_pairs.append(
                {
                    "sequence": stem,
                    "feature_file": feature_files[stem].name,
                    "encoder_log": log_files[stem].name,
                    "reason": str(exc),
                }
            )
            continue

        dataset_fieldnames = extend_fieldnames(dataset_fieldnames, pair_fieldnames)
        all_rows.extend(joined_rows)
        pair_summaries.append(pair_summary)

    if not pair_summaries:
        raise ValueError("No feature/log pairs were parsed successfully.")

    write_dataset(output_path, dataset_fieldnames, all_rows)

    return {
        "feature_dir": str(feature_dir),
        "log_dir": str(log_dir),
        "output": str(output_path),
        "pairs_matched_by_stem": len(common_stems),
        "pairs_parsed": len(pair_summaries),
        "rows_written": len(all_rows),
        "feature_only": feature_only,
        "log_only": log_only,
        "feature_duplicates": feature_duplicates,
        "log_duplicates": log_duplicates,
        "skipped_pairs": skipped_pairs,
        "pair_summaries": pair_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge VCA GOP16 feature logs with encoder pass2 RC logs into one training dataset."
    )
    parser.add_argument("--feature-dir", required=True, help="Directory containing VCA feature logs (*.log or *.csv).")
    parser.add_argument("--log-dir", required=True, help="Directory containing encoder logs (*.log).")
    parser.add_argument("--output", required=True, help="Output dataset CSV path.")
    parser.add_argument("--pass", dest="pass_name", default="pass2", choices=["pass1", "pass2"])
    args = parser.parse_args()

    feature_dir = Path(args.feature_dir)
    log_dir = Path(args.log_dir)
    output_path = Path(args.output)
    try:
        summary = build_dataset(feature_dir, log_dir, output_path, args.pass_name)
    except Exception as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

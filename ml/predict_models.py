from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from utils import ensure_columns, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用已训练好的 I/P/B 分层模型生成预测值。")
    parser.add_argument("--dataset-csv", required=True, help="待预测数据集 CSV。")
    parser.add_argument("--model-dir", required=True, help="train_models.py 产出的 models 目录。")
    parser.add_argument("--output-csv", required=True, help="预测结果 CSV。")
    return parser.parse_args()


def select_rows(bundle: dict, dataframe: pd.DataFrame) -> pd.DataFrame:
    mask = dataframe["frame_type"].astype(str).str.upper() == bundle["frame_type"]
    temporal_layer = bundle.get("temporal_layer")
    if temporal_layer is not None:
        mask &= dataframe["temporal_layer"] == temporal_layer
    return dataframe.loc[mask].copy()


def main() -> None:
    args = parse_args()

    dataframe = load_dataset(args.dataset_csv)
    model_dir = Path(args.model_dir)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_paths = sorted(model_dir.glob("*.joblib"))
    if not model_paths:
        raise SystemExit(f"模型目录下没有 .joblib 文件: {model_dir}")

    prediction_rows = []
    for model_path in model_paths:
        bundle = joblib.load(model_path)
        feature_columns = bundle["feature_columns"]
        subset = select_rows(bundle, dataframe)
        if subset.empty:
            continue

        ensure_columns(subset, feature_columns, bundle["model_name"])
        predictions = bundle["pipeline"].predict(subset.loc[:, feature_columns])

        target_column = bundle["target_column"]
        prediction_column = f"pred_{target_column}"

        for (_, row), prediction in zip(subset.iterrows(), predictions):
            output_row = row.to_dict()
            output_row["model_name"] = bundle["model_name"]
            output_row[prediction_column] = float(prediction)
            prediction_rows.append(output_row)

    if not prediction_rows:
        raise SystemExit("没有任何样本匹配到已加载模型。")

    pd.DataFrame(prediction_rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"预测完成，输出文件: {output_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from utils import compute_regression_metrics, ensure_columns, load_dataset, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对已训练好的 I/P/B 分层模型做整集评估。")
    parser.add_argument("--dataset-csv", required=True, help="评估数据集 CSV。")
    parser.add_argument("--model-dir", required=True, help="train_models.py 产出的 models 目录。")
    parser.add_argument("--output-dir", required=True, help="评估结果输出目录。")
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
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_paths = sorted(model_dir.glob("*.joblib"))
    if not model_paths:
        raise SystemExit(f"模型目录下没有 .joblib 文件: {model_dir}")

    metrics_rows = []
    prediction_rows = []

    for model_path in model_paths:
        bundle = joblib.load(model_path)
        target_column = bundle["target_column"]
        feature_columns = bundle["feature_columns"]

        subset = select_rows(bundle, dataframe)
        if subset.empty:
            metrics_rows.append(
                {
                    "model_name": bundle["model_name"],
                    "rows_eval": 0,
                    "mae": None,
                    "rmse": None,
                    "median_ae": None,
                    "r2": None,
                    "max_abs_error": None,
                }
            )
            continue

        ensure_columns(subset, feature_columns + [target_column], bundle["model_name"])
        subset = subset.dropna(subset=[target_column]).copy()
        if subset.empty:
            metrics_rows.append(
                {
                    "model_name": bundle["model_name"],
                    "rows_eval": 0,
                    "mae": None,
                    "rmse": None,
                    "median_ae": None,
                    "r2": None,
                    "max_abs_error": None,
                }
            )
            continue

        predictions = bundle["pipeline"].predict(subset.loc[:, feature_columns])
        metrics = compute_regression_metrics(subset[target_column], predictions)
        metrics_rows.append(
            {
                "model_name": bundle["model_name"],
                "rows_eval": int(len(subset)),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "median_ae": metrics["median_ae"],
                "r2": metrics["r2"],
                "max_abs_error": metrics["max_abs_error"],
            }
        )

        for (_, row), prediction in zip(subset.iterrows(), predictions):
            prediction_rows.append(
                {
                    "model_name": bundle["model_name"],
                    "sequence": row.get("sequence", ""),
                    "poc": row.get("poc"),
                    "frame_type": row.get("frame_type", ""),
                    "temporal_layer": row.get("temporal_layer"),
                    "actual": row[target_column],
                    "prediction": float(prediction),
                    "error": float(prediction - row[target_column]),
                    "abs_error": float(abs(prediction - row[target_column])),
                }
            )

    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.DataFrame(prediction_rows)

    metrics_df.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    save_json(output_dir / "summary.json", {"model_dir": str(model_dir.resolve()), "metrics": metrics_rows})

    print(f"评估完成，输出目录: {output_dir}")


if __name__ == "__main__":
    main()

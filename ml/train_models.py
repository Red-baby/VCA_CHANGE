from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from model_config import get_model_specs
from utils import build_pipeline, compute_regression_metrics, ensure_columns, load_dataset, save_json, split_subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 I/P/B 分层随机森林模型。")
    parser.add_argument("--dataset-csv", required=True, help="由 build_rc_dataset.py 生成的数据集 CSV。")
    parser.add_argument("--output-dir", required=True, help="模型、指标和预测结果输出目录。")
    parser.add_argument("--target", default="enc_psnr", help="回归目标列，默认 enc_psnr。")
    parser.add_argument("--models", default="", help="可选，逗号分隔的模型名，例如 I,P,B_TL1。默认训练全部模型。")
    parser.add_argument("--group-column", default="sequence", help="默认按该列做分组切分，避免同序列泄漏。")
    parser.add_argument("--test-size", type=float, default=0.2, help="测试集占比，默认 0.2。")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子，默认 42。")
    parser.add_argument("--n-estimators", type=int, default=400, help="随机森林树数，默认 400。")
    parser.add_argument(
        "--max-depth",
        type=int,
        default=0,
        help="树最大深度，0 表示不限制。默认 0。",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=1,
        help="叶子最小样本数，默认 1。",
    )
    return parser.parse_args()


def build_prediction_rows(model_name: str, split_name: str, rows: pd.DataFrame, predictions, target: str) -> list[dict]:
    output = []
    for (_, row), prediction in zip(rows.iterrows(), predictions):
        actual = row[target]
        output.append(
            {
                "model_name": model_name,
                "split": split_name,
                "sequence": row.get("sequence", ""),
                "poc": row.get("poc"),
                "frame_type": row.get("frame_type", ""),
                "temporal_layer": row.get("temporal_layer"),
                "mini_gop_offset": row.get("mini_gop_offset"),
                "actual": actual,
                "prediction": float(prediction),
                "error": float(prediction - actual),
                "abs_error": float(abs(prediction - actual)),
            }
        )
    return output


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    dataframe = load_dataset(args.dataset_csv)
    model_specs = get_model_specs(args.models.split(",") if args.models else None)
    ensure_columns(dataframe, [args.target], "训练数据集")

    max_depth = None if args.max_depth == 0 else args.max_depth

    metrics_rows = []
    importance_rows = []
    prediction_rows = []
    manifest_models = []
    skipped_models = []

    for spec in model_specs:
        subset = spec.select_rows(dataframe)
        if subset.empty:
            skipped_models.append({"model_name": spec.name, "reason": "该模型没有可用样本"})
            continue

        required_columns = list(spec.feature_columns) + [args.target]
        ensure_columns(subset, required_columns, f"{spec.name} 模型数据")
        subset = subset.dropna(subset=[args.target]).copy()
        if subset.empty:
            skipped_models.append({"model_name": spec.name, "reason": f"{args.target} 全为空"})
            continue

        train_df, test_df, split_info = split_subset(
            subset,
            group_column=args.group_column,
            test_size=args.test_size,
            random_state=args.random_state,
        )

        pipeline = build_pipeline(
            n_estimators=args.n_estimators,
            max_depth=max_depth,
            min_samples_leaf=args.min_samples_leaf,
            random_state=args.random_state,
        )

        x_train = train_df.loc[:, spec.feature_columns]
        y_train = train_df.loc[:, args.target]
        pipeline.fit(x_train, y_train)

        train_predictions = pipeline.predict(x_train)
        train_metrics = compute_regression_metrics(y_train, train_predictions)
        prediction_rows.extend(build_prediction_rows(spec.name, "train", train_df, train_predictions, args.target))

        if not test_df.empty:
            x_test = test_df.loc[:, spec.feature_columns]
            y_test = test_df.loc[:, args.target]
            test_predictions = pipeline.predict(x_test)
            test_metrics = compute_regression_metrics(y_test, test_predictions)
            prediction_rows.extend(
                build_prediction_rows(spec.name, "test", test_df, test_predictions, args.target)
            )
        else:
            test_metrics = compute_regression_metrics([], [])

        model_path = model_dir / f"{spec.name}.joblib"
        bundle = {
            "model_name": spec.name,
            "frame_type": spec.frame_type,
            "temporal_layer": spec.temporal_layer,
            "feature_columns": list(spec.feature_columns),
            "target_column": args.target,
            "split_info": split_info,
            "pipeline": pipeline,
        }
        joblib.dump(bundle, model_path)

        regressor = pipeline.named_steps["rf"]
        for feature_name, importance in zip(spec.feature_columns, regressor.feature_importances_):
            importance_rows.append(
                {
                    "model_name": spec.name,
                    "feature_name": feature_name,
                    "importance": float(importance),
                }
            )

        metrics_rows.append(
            {
                "model_name": spec.name,
                "frame_type": spec.frame_type,
                "temporal_layer": spec.temporal_layer,
                "rows_total": int(len(subset)),
                "rows_train": int(len(train_df)),
                "rows_test": int(len(test_df)),
                "split_strategy": split_info["strategy"],
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_median_ae": train_metrics["median_ae"],
                "train_r2": train_metrics["r2"],
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_median_ae": test_metrics["median_ae"],
                "test_r2": test_metrics["r2"],
                "test_max_abs_error": test_metrics["max_abs_error"],
            }
        )

        manifest_models.append(
            {
                "model_name": spec.name,
                "model_path": str(model_path),
                "frame_type": spec.frame_type,
                "temporal_layer": spec.temporal_layer,
                "feature_columns": list(spec.feature_columns),
                "target_column": args.target,
                "rows_total": int(len(subset)),
                "split_info": split_info,
            }
        )

    if not manifest_models:
        raise SystemExit("没有任何模型训练成功，请检查数据集和过滤条件。")

    metrics_df = pd.DataFrame(metrics_rows)
    importance_df = pd.DataFrame(importance_rows).sort_values(
        ["model_name", "importance"],
        ascending=[True, False],
    )
    predictions_df = pd.DataFrame(prediction_rows)

    metrics_df.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "dataset_csv": str(Path(args.dataset_csv).resolve()),
        "output_dir": str(output_dir.resolve()),
        "target_column": args.target,
        "group_column": args.group_column,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "n_estimators": args.n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "models": manifest_models,
        "skipped_models": skipped_models,
    }
    save_json(output_dir / "manifest.json", manifest)

    print(f"已训练 {len(manifest_models)} 个模型，输出目录: {output_dir}")
    if skipped_models:
        print("以下模型被跳过:")
        for item in skipped_models:
            print(f"  - {item['model_name']}: {item['reason']}")


if __name__ == "__main__":
    main()

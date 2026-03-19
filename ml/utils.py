from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline


TEXT_COLUMNS = {
    "sequence",
    "feature_file",
    "encoder_log",
    "frame_type",
    "enc_frame_type_raw",
    "enc_frame_type",
}


def load_dataset(dataset_csv: str | Path) -> pd.DataFrame:
    path = Path(dataset_csv)
    dataframe = pd.read_csv(path, encoding="utf-8-sig")
    if dataframe.empty:
        raise ValueError(f"数据集为空: {path}")

    for column in dataframe.columns:
        if column in TEXT_COLUMNS:
            dataframe[column] = dataframe[column].fillna("").astype(str).str.strip()
        else:
            dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    if "frame_type" not in dataframe.columns:
        raise ValueError("数据集缺少 frame_type 列")
    if "sequence" not in dataframe.columns:
        raise ValueError("数据集缺少 sequence 列")

    dataframe["frame_type"] = dataframe["frame_type"].str.upper()
    return dataframe


def ensure_columns(dataframe: pd.DataFrame, columns: list[str] | tuple[str, ...], context: str) -> None:
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"{context} 缺少列: {', '.join(missing)}")


def split_subset(
    dataframe: pd.DataFrame,
    group_column: str,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if dataframe.empty:
        raise ValueError("不能切分空数据集")

    if len(dataframe) < 2:
        return (
            dataframe.copy(),
            dataframe.iloc[0:0].copy(),
            {
                "strategy": "all_train",
                "reason": "样本数少于 2，无法切分测试集",
                "train_rows": int(len(dataframe)),
                "test_rows": 0,
            },
        )

    if group_column in dataframe.columns:
        groups = dataframe[group_column].fillna("").astype(str)
        if groups.nunique() >= 2:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_idx, test_idx = next(splitter.split(dataframe, groups=groups))
            train_df = dataframe.iloc[train_idx].copy()
            test_df = dataframe.iloc[test_idx].copy()
            return (
                train_df,
                test_df,
                {
                    "strategy": "group",
                    "group_column": group_column,
                    "train_rows": int(len(train_df)),
                    "test_rows": int(len(test_df)),
                    "train_groups": sorted(train_df[group_column].dropna().astype(str).unique().tolist()),
                    "test_groups": sorted(test_df[group_column].dropna().astype(str).unique().tolist()),
                },
            )

    test_rows = max(1, int(round(len(dataframe) * test_size)))
    if test_rows >= len(dataframe):
        test_rows = len(dataframe) - 1

    train_df, test_df = train_test_split(
        dataframe,
        test_size=test_rows,
        random_state=random_state,
        shuffle=True,
    )
    return (
        train_df.copy(),
        test_df.copy(),
        {
            "strategy": "row",
            "reason": "sequence 数不足 2，退化为行级随机切分",
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        },
    )


def build_pipeline(
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    random_state: int,
) -> Pipeline:
    regressor = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", regressor),
        ]
    )


def compute_regression_metrics(y_true, y_pred) -> dict:
    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred, dtype=float)
    if y_true_array.size == 0:
        return {
            "count": 0,
            "mae": None,
            "rmse": None,
            "median_ae": None,
            "r2": None,
            "max_abs_error": None,
        }

    abs_error = np.abs(y_true_array - y_pred_array)
    mse_value = mean_squared_error(y_true_array, y_pred_array)
    return {
        "count": int(y_true_array.size),
        "mae": float(mean_absolute_error(y_true_array, y_pred_array)),
        "rmse": float(np.sqrt(mse_value)),
        "median_ae": float(median_absolute_error(y_true_array, y_pred_array)),
        "r2": float(r2_score(y_true_array, y_pred_array)) if y_true_array.size >= 2 else None,
        "max_abs_error": float(abs_error.max()),
    }


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path: str | Path, payload: dict | list) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(json_ready(payload), indent=2, ensure_ascii=False),
        encoding="utf-8-sig",
    )

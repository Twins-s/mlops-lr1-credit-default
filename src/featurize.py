"""Этап featurize: построение матрицы признаков.

ID удаляется: это номер записи, а не свойство клиента — модель, которая
«выучила» номер, на новых клиентах бесполезна. Редкие и недокументированные
коды EDUCATION (0, 5, 6) и MARRIAGE (0) сводятся к категории «прочее».
Добавляются агрегаты по истории платежей: самые информативные признаки
дефолта — длительность и регулярность просрочек.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import BILL_AMOUNTS, PAY_AMOUNTS, PAY_STATUS
from src.utils import get_logger, load_params, write_csv

log = get_logger("featurize")

IN = {
    "train": Path("data/processed/train.csv"),
    "test": Path("data/processed/test.csv"),
}
OUT = {"train": Path("data/features/train.csv"), "test": Path("data/features/test.csv")}


def clean_categories(features: pd.DataFrame) -> pd.DataFrame:
    features = features.copy()
    if "EDUCATION" in features.columns:
        features["EDUCATION"] = features["EDUCATION"].where(
            features["EDUCATION"].between(1, 4), 4
        )
    if "MARRIAGE" in features.columns:
        features["MARRIAGE"] = features["MARRIAGE"].where(
            features["MARRIAGE"].between(1, 3), 3
        )
    return features


def add_aggregates(features: pd.DataFrame) -> pd.DataFrame:
    """Агрегаты по шести месяцам истории. Нет нужных колонок — нет признака."""
    features = features.copy()
    pay = [c for c in PAY_STATUS if c in features.columns]
    if pay:
        status = features[pay]
        features["PAY_MAX_DELAY"] = status.max(axis=1)
        features["PAY_N_DELAYS"] = (status > 0).sum(axis=1)
    bills = [c for c in BILL_AMOUNTS if c in features.columns]
    paid = [c for c in PAY_AMOUNTS if c in features.columns]
    if bills and "LIMIT_BAL" in features.columns:
        limit = features["LIMIT_BAL"].clip(lower=1)
        features["UTILIZATION"] = (features[bills[0]] / limit).clip(-1, 10)
        features["BILL_MEAN_TO_LIMIT"] = (features[bills].mean(axis=1) / limit).clip(
            -1, 10
        )
    if bills and paid:
        total_bill = features[bills].sum(axis=1).clip(lower=1)
        features["PAY_TO_BILL"] = (features[paid].sum(axis=1) / total_bill).clip(0, 10)
    return features.replace([np.inf, -np.inf], np.nan).fillna(0)


def build(
    frame: pd.DataFrame,
    target: str,
    drop: list[str],
    clean: bool = True,
    aggregates: bool = True,
) -> pd.DataFrame:
    features = frame.drop(columns=[c for c in drop if c in frame.columns])
    if clean:
        features = clean_categories(features)
    if aggregates:
        features = add_aggregates(features)
    ordered = [c for c in features.columns if c != target]
    if target in features.columns:
        ordered.append(target)  # при предсказании целевой колонки нет
    return features[ordered]


def build_from_params(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Те же признаки, что и в пайплайне, — по параметрам из params.yaml."""
    return build(
        frame,
        target=params["data"]["target"],
        drop=list(params["data"]["drop"]),
        clean=bool(params["featurize"]["clean_categories"]),
        aggregates=bool(params["featurize"]["aggregates"]),
    )


def main() -> None:
    params = load_params()
    for part, path in IN.items():
        frame = pd.read_csv(path)
        built = build_from_params(frame, params)
        write_csv(built, OUT[part])
        log.info("%s: %d строк, признаков %d", part, len(built), built.shape[1] - 1)


if __name__ == "__main__":
    main()

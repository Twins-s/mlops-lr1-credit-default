"""Этап prepare: проверка исходных данных и разбиение на обучение и тест.

Режимы разбиения (data.split):
  stratified — случайное с сохранением доли дефолтов (основной режим);
  random     — случайное без стратификации;
  ordered    — по порядку поступления (ID): тест — последние клиенты.
               Аналог разбиения по времени для набора без даты.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import validate_raw
from src.utils import get_logger, load_params, write_csv

log = get_logger("prepare")

TRAIN_OUT = Path("data/processed/train.csv")
TEST_OUT = Path("data/processed/test.csv")
SPLITS = ("stratified", "random", "ordered")


def check(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Проверка данных по схеме Pandera: типы, диапазоны, пропуски."""
    validated = validate_raw(frame)
    log.info("схема пройдена: %d строк, %d колонок", len(validated), validated.shape[1])
    if validated[target].nunique() < 2:
        raise ValueError(f"в целевой переменной {target} один класс")
    return validated


def split(
    frame: pd.DataFrame, test_size: float, mode: str, seed: int, target: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if mode not in SPLITS:
        raise ValueError(f"неизвестный режим разбиения: {mode}, ожидался {SPLITS}")
    if mode == "ordered":
        ordered = frame.sort_values("ID").reset_index(drop=True)
        edge = int(len(ordered) * (1 - test_size))
        return ordered.iloc[:edge], ordered.iloc[edge:]
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame[target] if mode == "stratified" else None,
    )
    return train.sort_values("ID"), test.sort_values("ID")


def main() -> None:
    params = load_params()
    data_params = params["data"]
    target = data_params["target"]

    raw = pd.read_csv(data_params["raw"])
    raw = check(raw, target)
    raw = raw.drop_duplicates(subset="ID", keep="last")

    train, test = split(
        raw,
        test_size=float(data_params["test_size"]),
        mode=str(data_params["split"]),
        seed=int(params["train"]["seed"]),
        target=target,
    )
    write_csv(train, TRAIN_OUT)
    write_csv(test, TEST_OUT)
    log.info(
        "разбиение %s: обучение %d строк (дефолтов %.1f%%), тест %d строк (%.1f%%)",
        data_params["split"],
        len(train),
        100 * train[target].mean(),
        len(test),
        100 * test[target].mean(),
    )


if __name__ == "__main__":
    main()

"""Имитация выгрузки данных из источника.

В промышленном проекте здесь был бы запрос к базе банка. В наборе нет даты,
но клиенты пронумерованы (ID) в порядке поступления в выборку, поэтому новая
порция данных — это следующий диапазон ID:

    python -m src.ingest                   # граница из params.yaml (v1: ID <= 15000)
    python -m src.ingest --until-id 30000  # v2: вся выборка

Клиенты с кредитным лимитом выше ingest.stream_limit_bal в обучение не попадают:
в ЛР4 они моделируют поток новых данных со смещённым распределением.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils import get_logger, load_params, write_csv

log = get_logger("ingest")


def select(frame: pd.DataFrame, until_id: int, stream_limit_bal: int) -> pd.DataFrame:
    """Срез для обучения: ID не больше until_id и лимит не выше порога потока."""
    mask = (frame["ID"] <= until_id) & (frame["LIMIT_BAL"] <= stream_limit_bal)
    return frame.loc[mask]


def main() -> None:
    params = load_params()
    ingest = params["ingest"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until-id", type=int, default=ingest["until_id"])
    parser.add_argument("--source", type=Path, default=Path(ingest["source"]))
    parser.add_argument("--out", type=Path, default=Path(params["data"]["raw"]))
    args = parser.parse_args()

    source = pd.read_csv(args.source)
    sliced = select(source, args.until_id, int(ingest["stream_limit_bal"]))
    if sliced.empty:
        raise ValueError(f"нет записей с ID <= {args.until_id}")
    write_csv(sliced, args.out)
    log.info(
        "выгрузка ID 1—%d, лимит <= %d: %d строк -> %s",
        args.until_id,
        ingest["stream_limit_bal"],
        len(sliced),
        args.out,
    )


if __name__ == "__main__":
    main()

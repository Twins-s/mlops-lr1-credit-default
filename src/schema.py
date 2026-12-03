"""Схема исходных данных. Проверка выполняется до любой обработки.

Pandera описывает ожидания от таблицы декларативно: типы, диапазоны,
обязательность. Нарушение схемы — это ошибка данных, а не кода, и она должна
обнаруживаться на входе пайплайна, а не в метрике на выходе.

Кодировка признаков — по описанию набора UCI (Yeh, Lien, 2009):
SEX 1/2; EDUCATION 1–4 (0, 5, 6 встречаются как «неизвестно»);
MARRIAGE 1–3 (0 — «неизвестно»); PAY_k от −2 (не пользовался) до 9 (просрочка
девять месяцев и более); суммы — в новых тайваньских долларах.
"""

from __future__ import annotations

from pandera.pandas import Check, Column, DataFrameSchema

PAY_STATUS = [f"PAY_{k}" for k in range(1, 7)]
BILL_AMOUNTS = [f"BILL_AMT{k}" for k in range(1, 7)]
PAY_AMOUNTS = [f"PAY_AMT{k}" for k in range(1, 7)]


def _columns() -> dict[str, Column]:
    columns: dict[str, Column] = {
        "ID": Column(int, Check.greater_than_or_equal_to(1), unique=True),
        "LIMIT_BAL": Column(int, Check.in_range(1_000, 10_000_000)),
        "SEX": Column(int, Check.isin([1, 2])),
        "EDUCATION": Column(int, Check.in_range(0, 6)),
        "MARRIAGE": Column(int, Check.in_range(0, 3)),
        "AGE": Column(int, Check.in_range(18, 100)),
    }
    for name in PAY_STATUS:
        columns[name] = Column(int, Check.in_range(-2, 9))
    for name in BILL_AMOUNTS:
        # Отрицательный счёт допустим: переплата клиента.
        columns[name] = Column(int, Check.in_range(-1_000_000, 10_000_000))
    for name in PAY_AMOUNTS:
        columns[name] = Column(int, Check.greater_than_or_equal_to(0))
    columns["default"] = Column(int, Check.isin([0, 1]))
    return columns


RAW_SCHEMA = DataFrameSchema(
    _columns(),
    strict=False,  # лишние колонки допустимы
    coerce=True,  # типы приводятся, если это возможно без потерь
    name="raw_credit",
)
# Колонки по умолчанию в Pandera non-nullable: пропуск — это нарушение схемы.


def validate_raw(frame):
    """Проверяет таблицу целиком и собирает все нарушения, а не первое."""
    return RAW_SCHEMA.validate(frame, lazy=True)

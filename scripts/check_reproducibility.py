"""Проверка воспроизводимости: два прогона с нуля дают одинаковые метрики.

Пайплайн дважды выполняется во временных копиях проекта (без кеша DVC и без
готовых выходов). Метрики сравниваются между собой и с reports/metrics.json
в репозитории с точностью до допуска. Код возврата 1 — расхождение.

    python scripts/check_reproducibility.py [--tol 1e-6]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_sandbox import ROOT, run_pipeline  # noqa: E402


def same(a: dict, b: dict, tol: float) -> list[str]:
    diffs = []
    for key in sorted(set(a) | set(b)):
        if (
            key not in a
            or key not in b
            or not math.isclose(a[key], b[key], abs_tol=tol)
        ):
            diffs.append(f"{key}: {a.get(key)} != {b.get(key)}")
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args()

    first = run_pipeline()
    print("прогон 1:", first)
    second = run_pipeline()
    print("прогон 2:", second)
    committed = json.loads((ROOT / "reports/metrics.json").read_text(encoding="utf-8"))
    print("в репозитории:", committed)

    diffs = same(first, second, args.tol) + same(first, committed, args.tol)
    if diffs:
        print("РАСХОЖДЕНИЕ:", *diffs, sep="\n  ")
        sys.exit(1)
    print(f"воспроизводимо: метрики совпадают с допуском {args.tol}")


if __name__ == "__main__":
    main()

"""Сравнение конфигураций пайплайна без изменения кода.

Каждая конфигурация — набор переопределений params.yaml из файла
experiments/lr1_variants.yaml. Результат — таблица Markdown
в reports/lr1_comparison.md.

    python scripts/compare_configs.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_sandbox import ROOT, run_pipeline  # noqa: E402

VARIANTS = ROOT / "experiments/lr1_variants.yaml"
OUT = ROOT / "reports/lr1_comparison.md"
COLUMNS = ["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "n_test"]


def main() -> None:
    variants = yaml.safe_load(VARIANTS.read_text(encoding="utf-8"))
    lines = [
        "| Конфигурация | Переопределения | " + " | ".join(COLUMNS) + " | Время, с |",
        "|---|---|" + "---|" * (len(COLUMNS) + 1),
    ]
    for name, overrides in variants.items():
        started = time.perf_counter()
        metrics = run_pipeline(overrides or {})
        elapsed = time.perf_counter() - started
        shown = ", ".join(f"{k}={v}" for k, v in (overrides or {}).items()) or "—"
        values = " | ".join(str(metrics[c]) for c in COLUMNS)
        lines.append(f"| {name} | {shown} | {values} | {elapsed:.0f} |")
        print(lines[-1], flush=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

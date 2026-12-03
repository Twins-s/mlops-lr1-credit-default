"""Прогон пайплайна «с нуля» во временной копии проекта.

Копируются только код, params.yaml, dvc.yaml и исходные данные (data/raw);
этапы выполняются командами из dvc.yaml в порядке prepare → featurize →
train → evaluate. Рабочий каталог проекта не меняется, поэтому так удобно
сравнивать конфигурации и проверять воспроизводимость.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
COPY = ["src", "params.yaml", "dvc.yaml", "data/raw"]


def set_dotted(params: dict, key: str, value: Any) -> None:
    node = params
    *path, last = key.split(".")
    for part in path:
        node = node[part]
    node[last] = value


def run_pipeline(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Возвращает metrics.json прогона с заданными переопределениями параметров."""
    with tempfile.TemporaryDirectory(prefix="mlops-sandbox-") as tmp:
        work = Path(tmp)
        for item in COPY:
            src = ROOT / item
            dst = work / item
            if src.is_dir():
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        params = yaml.safe_load((work / "params.yaml").read_text(encoding="utf-8"))
        params = copy.deepcopy(params)
        for key, value in (overrides or {}).items():
            set_dotted(params, key, value)
        (work / "params.yaml").write_text(
            yaml.safe_dump(params, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        stages = yaml.safe_load((work / "dvc.yaml").read_text(encoding="utf-8"))
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        env.pop("MLFLOW_TRACKING_URI", None)  # песочница ничего не пишет в MLflow
        for name, stage in stages["stages"].items():
            cmd = stage["cmd"].split()
            if cmd[0] == "python":
                cmd[0] = sys.executable  # тот же интерпретатор и окружение
            result = subprocess.run(
                cmd, cwd=work, env=env, capture_output=True, text=True, encoding="utf-8"
            )
            if result.returncode != 0:
                raise RuntimeError(f"этап {name} упал:\n{result.stderr[-2000:]}")
        return json.loads((work / "reports/metrics.json").read_text(encoding="utf-8"))

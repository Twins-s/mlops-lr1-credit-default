"""Загрузка исходного набора UCI «Default of Credit Card Clients» (id 350).

Файл кладётся в data/external/ — этот каталог вне Git и вне DVC: он играет роль
«внешнего источника» (базы данных банка). Из него src.ingest делает срезы,
которые уже ставятся под версионный контроль DVC.

    python -m src.download
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from src.utils import get_logger, load_params, write_csv

log = get_logger("download")

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
XLS_NAME = "default of credit card clients.xls"

# Приводим имена к единообразию: в оригинале после PAY_0 сразу идёт PAY_2,
# а целевая колонка названа фразой с пробелами.
RENAME = {"PAY_0": "PAY_1", "default payment next month": "default"}


def main() -> None:
    target = Path(load_params()["ingest"]["source"])
    if target.exists():
        log.info("%s уже есть, загрузка не нужна", target)
        return
    xls = target.parent / XLS_NAME
    if not xls.exists():
        log.info("скачиваю %s", URL)
        with urllib.request.urlopen(URL, timeout=120) as response:  # noqa: S310
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extract(XLS_NAME, target.parent)
    frame = pd.read_excel(xls, header=1, engine="calamine").rename(columns=RENAME)
    write_csv(frame, target)
    log.info("%d строк, %d колонок -> %s", len(frame), frame.shape[1], target)


if __name__ == "__main__":
    main()

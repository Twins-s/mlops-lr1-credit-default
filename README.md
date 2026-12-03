# MLOps: Default of Credit Card Clients

Лабораторные работы по курсу «Технологии MLOps». **Вариант 6**: набор
[Default of Credit Card Clients (UCI)](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
Задача — бинарная классификация: допустит ли клиент тайваньского банка дефолт
по кредитной карте в следующем месяце. 30 000 клиентов, 23 признака:
лимит, пол, образование, семейное положение, возраст, статусы платежей,
суммы счетов и платежей за апрель–сентябрь 2005 г. Доля дефолтов — 22 %.

Поток данных для ЛР4 — **клиенты с высоким кредитным лимитом**
(`LIMIT_BAL > 300 000` NT$, 15 % набора). В обучающие версии данных они не входят.

## ЛР1. Воспроизводимый проект: данные и пайплайн

### Структура

```
├── src/                     пакет с кодом; каждый этап — python -m src.<этап>
│   ├── download.py          загрузка исходного набора UCI в data/external/
│   ├── ingest.py            срез из источника -> data/raw/credit.csv (версии данных)
│   ├── schema.py            схема исходных данных (Pandera)
│   ├── prepare.py           этап prepare: проверка схемы, разбиение
│   ├── featurize.py         этап featurize: очистка категорий, агрегаты платежей
│   ├── train.py             этап train: обучение модели из params.yaml
│   ├── evaluate.py          этап evaluate: метрики, кривая ROC, порог допуска
│   ├── tracking.py          MLflow (включается переменной MLFLOW_TRACKING_URI, с ЛР2)
│   └── utils.py
├── data/                    raw/ под DVC; processed/, features/ — выходы этапов; external/ — вне Git и DVC
├── models/                  model.joblib — выход этапа train (под DVC)
├── reports/                 metrics.json, plots/roc.csv, сравнения
├── notebooks/               lr1_data_and_pipeline.ipynb — рабочий ноутбук
├── scripts/                 dvc_push.py, check_reproducibility.py, compare_configs.py
├── experiments/             конфигурации для сравнения (переопределения params.yaml)
├── tests/
├── params.yaml              все параметры пайплайна
├── dvc.yaml, dvc.lock       описание пайплайна и зафиксированные хеши
├── pyproject.toml, uv.lock  зависимости (группа dev) и точные версии
└── .pre-commit-config.yaml  ruff-check, ruff-format, check-added-large-files (1 МБ), check-yaml, detect-private-key
```

### Хранилище данных

Регистрация на DagsHub закрыта, поэтому S3-хранилище DagsHub заменено публичным
репозиторием-хранилищем [`Twins-s/mlops-dvc-storage`](https://github.com/Twins-s/mlops-dvc-storage)
со стандартной раскладкой удалённого хранилища DVC (`files/md5/…`).

| Remote | Где записан | Адрес | Назначение |
|---|---|---|---|
| `storage` (по умолчанию) | `.dvc/config` — в Git | `https://raw.githubusercontent.com/Twins-s/mlops-dvc-storage/main` | `dvc pull`, `dvc status -c` — без токена |
| `storage-push` | `.dvc/config.local` — **не** в Git | путь к локальному клону хранилища | `dvc push` |

Принцип тот же, что с ключами DagsHub: общий адрес — в коммите, всё
машинно-зависимое и секретное — только через `--local`. Запись делает
`python scripts/dvc_push.py`: `dvc push -r storage-push` в клон, затем `git push`
клона. В Colab клон создаётся автоматически, токен берётся из секретов `GITHUB_USER` / `GITHUB_TOKEN`.

### Как воспроизвести

**Google Colab** (так же выполняется ноутбук `notebooks/lr1_data_and_pipeline.ipynb`):

```python
!git clone -q https://github.com/Twins-s/mlops-lr1-credit-default.git
%cd mlops-lr1-credit-default
!pip install -q uv
!uv export --frozen --no-hashes --no-emit-project -o /content/requirements.lock.txt
!pip install -q -r /content/requirements.lock.txt
!dvc pull          # данные и выходы этапов из хранилища
!dvc repro         # Data and pipelines are up to date.
!dvc metrics show
```

**Локально** (нужен только [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Twins-s/mlops-lr1-credit-default.git
cd mlops-lr1-credit-default
uv sync --frozen                 # окружение строго по uv.lock, включая группу dev
uv run pre-commit install
uv run dvc pull
uv run dvc repro
uv run dvc metrics show
```

Чтобы пересчитать всё с исходных данных: `uv run dvc repro -f`.
Чтобы сделать срез заново из первоисточника: `python -m src.download && python -m src.ingest --until-id 30000`.

### Пайплайн

| Этап | Вход | Выход | Что делает |
|---|---|---|---|
| prepare | `data/raw/credit.csv` | `data/processed/{train,test}.csv` | проверка схемы Pandera, удаление дублей ID, стратифицированное разбиение 80/20 |
| featurize | `data/processed/*.csv` | `data/features/*.csv` | удаление ID, сведение редких кодов EDUCATION/MARRIAGE, агрегаты: макс. просрочка, число просрочек, загрузка лимита, доля оплаты |
| train | `data/features/train.csv` | `models/model.joblib` | модель из `params.yaml` (по умолчанию GradientBoosting 200/3/20, lr 0.05) |
| evaluate | модель и тест | `reports/metrics.json`, `reports/plots/roc.csv` | ROC AUC, PR AUC, F1, precision, recall, accuracy; ошибка, если ROC AUC < 0.70 |

```
 +-------------------------+
 | data\raw\credit.csv.dvc |
 +-------------------------+
              *
         +---------+
         | prepare |
         +---------+
              *
        +-----------+
        | featurize |
        +-----------+
         **        **
+-------+            *
| train |          **
+-------+        **
         **    **
        +----------+
        | evaluate |
        +----------+
```

Повторный `dvc repro` ничего не пересчитывает:

```
'data\raw\credit.csv.dvc' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'featurize' didn't change, skipping
Stage 'train' didn't change, skipping
Stage 'evaluate' didn't change, skipping
Data and pipelines are up to date.
```

### Версии данных и метрики

В наборе нет даты, но клиенты пронумерованы (ID). Новая порция данных — это следующий
диапазон ID: `python -m src.ingest --until-id N`.

| Версия | Тег | Срез | Строк | Тест, строк | ROC AUC | PR AUC | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| v1 | `data-id15000` | ID 1–15000 | 12 713 | 2 543 | 0.7628 | 0.5499 | 0.4505 | 0.8081 |
| v2 (текущая) | `data-id30000` | ID 1–30000 | 25 437 | 5 088 | **0.7789** | 0.5745 | 0.4775 | 0.8103 |

Рост ROC AUC на v2 объясняется удвоением обучающей выборки, а не улучшением модели:
код и параметры обеих версий одинаковы.

Сценарий смены версии:

```bash
python -m src.ingest --until-id 30000            # новая порция
dvc add data/raw/credit.csv && dvc repro
python scripts/dvc_push.py                       # dvc push — всегда раньше git push
git add -A && git commit -m "ЛР1: данные v2" && git tag data-id30000
git push origin main --follow-tags

git checkout data-id15000 && dvc checkout && dvc repro   # возврат к v1
#   -> 'Data and pipelines are up to date.', roc_auc 0.7628 — как было
git checkout main && dvc checkout                        # обратно на v2, roc_auc 0.7789
```

Без `dvc checkout` в рабочем каталоге остались бы данные v2 при коде и метафайлах v1.
На чистом клоне в локальном кеше есть только текущая версия, поэтому перед переключением
выполняется `dvc fetch --all-tags` (или `dvc pull` вместо `dvc checkout`).

### Дополнительные задания

**Настраиваемое разбиение** (`data.split`) и **вторая модель** (`train.model`) сравниваются
без изменения кода: `python scripts/compare_configs.py` прогоняет конфигурации из
`experiments/lr1_variants.yaml` во временных копиях проекта (данные v2):

| Конфигурация | Переопределения | ROC AUC | PR AUC | F1 | Accuracy |
|---|---|---|---|---|---|
| stratified (база) | — | 0.7789 | 0.5745 | 0.4775 | 0.8103 |
| random | `data.split=random` | 0.7796 | 0.5669 | 0.4693 | 0.8048 |
| ordered (по ID) | `data.split=ordered` | 0.7942 | 0.5869 | 0.4804 | 0.8176 |
| RandomForest 300/10/20 | `train.model=random_forest …` | 0.7800 | 0.5715 | 0.4617 | 0.8052 |
| LogisticRegression C=1 | `train.model=logistic_regression` | 0.7533 | 0.5245 | 0.4166 | 0.7980 |

*Разбиение.* В этом наборе нет оси времени: все клиенты описаны за один и тот же период
(апрель–сентябрь 2005 г.), поэтому утечки «из будущего», как у данных с датой, здесь нет.
Случайное и стратифицированное разбиения дают одинаковый ROC AUC (разница 0.0007).
Стандартная ошибка ROC AUC на 5 тыс. объектов около 0.007, так что эта разница —
шум. Стратификация нужна для стабильности: доля дефолтов в обучении и тесте
одинакова (23.7 %), и метрики разных прогонов сравнимы. Разбиение «по порядку ID»
(аналог разбиения по времени: тест — последние поступившие клиенты) даёт +0.015.
Это не заслуга модели, а другой состав теста: среди последних ID дефолтов меньше
(22.8 % против 23.9 % в обучении), и такие клиенты разделяются легче. Значит,
метрика на одном разбиении зависит от того, какие клиенты попали в тест. Поэтому
модели сравниваются только на одном и том же разбиении.

*Модели.* Бустинг и случайный лес почти равны по ROC AUC (0.779 и 0.780), но у бустинга
выше PR AUC и F1, то есть он лучше находит именно дефолты. Логистическая регрессия
на 0.025 хуже: зависимость от статусов платежей нелинейная. Базовой оставлен бустинг,
а подбор гиперпараметров — тема ЛР2.

**Проверка воспроизводимости:** `python scripts/check_reproducibility.py` дважды
выполняет пайплайн с нуля и сравнивает метрики между собой и с `reports/metrics.json`:

```
прогон 1: {'roc_auc': 0.7789, 'pr_auc': 0.5745, 'f1': 0.4775, ...}
прогон 2: {'roc_auc': 0.7789, 'pr_auc': 0.5745, 'f1': 0.4775, ...}
воспроизводимо: метрики совпадают с допуском 1e-06
```

### Где смотреть метрики

* `reports/metrics.json` — метрики текущей версии (`dvc metrics show`, `dvc metrics diff data-id15000`);
* `reports/plots/roc.csv` — кривая ROC (`dvc plots show`);
* `reports/lr1_comparison.md` — сравнение конфигураций.

### Заметки о переносимости

* `.gitattributes` фиксирует окончания строк LF, а этапы пишут CSV и JSON с LF.
  Иначе на Windows хеши файлов в `dvc.lock` отличались бы от хешей в Linux (Colab, CI).
* Хук pre-commit на Windows, если путь к проекту содержит кириллицу, нужно запускать
  при активированном окружении (`.venv\Scripts` в `PATH`).

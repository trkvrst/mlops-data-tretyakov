# MLOps: практики 3 и 4 (версионирование данных и управление экспериментами)

Репозиторий содержит результаты практических работ по версионированию данных (DVC, ClearML Dataset) и управлению ML-экспериментами (MLflow, ClearML Task и Model Registry). Подробный отчёт с таблицами запусков и идентификаторами находится в файле REPORT.md.

## 1. Восстановление окружения

```bash
git clone https://github.com/trkvrst/mlops-data-tretyakov.git
cd mlops-data-tretyakov
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

## 2. Восстановление данных

### Вариант A: из DVC remote (практика 3)

```bash
dvc pull
python check_data.py
```

### Вариант B: из ClearML Dataset (используется в практике 4)

Настройте доступ к серверу ClearML (ключи сохраняются локально в `~/clearml.conf` и не попадают в Git):

```bash
clearml-init
```

Скрипт `run_experiments.py` автоматически скачивает финализированную версию Wine Dataset по `WINE_ID` и сверяет SHA-256 перед обучением.

## 3. Запуск экспериментов (MLflow и ClearML)

Запуск всех 6 конфигураций, выбор лучшей модели по `validation`, оценка на `test` и генерация `verification.json`:

```bash
python run_experiments.py \
  --tracking-uri sqlite:///mlflow.db \
  --dataset-id 468064b8e1e3449382f39e13629df77c \
  --dataset-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
```

Чтобы дополнительно зарегистрировать лучший запуск в ClearML (`Task` и опубликованный `OutputModel`), добавьте флаг `--register-clearml`:

```bash
python run_experiments.py \
  --tracking-uri sqlite:///mlflow.db \
  --dataset-id 468064b8e1e3449382f39e13629df77c \
  --dataset-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60 \
  --register-clearml
```

## 4. Просмотр результатов в локальном MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 8080
```

После запуска интерфейс доступен по адресу `http://127.0.0.1:8080`.
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import clearml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from clearml import Dataset, OutputModel, Task
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXPERIMENT_NAME = "miit-mlops-practice-4-tretyakov"
CLEARML_PROJECT = "MIIT/MLOps/practice_4/tretyakov"
CLEARML_TASK_NAME = "wine-best-model"
RANDOM_STATE = 42

CONFIGURATIONS: list[dict[str, Any]] = [
    {
        "run_name": "logreg-c-0.1",
        "model_family": "logistic_regression",
        "model_type": "LogisticRegression",
        "params": {
            "C": 0.1,
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "logreg-c-1.0",
        "model_family": "logistic_regression",
        "model_type": "LogisticRegression",
        "params": {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "logreg-c-10.0",
        "model_family": "logistic_regression",
        "model_type": "LogisticRegression",
        "params": {
            "C": 10.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "rf-est-50-depth-3",
        "model_family": "random_forest",
        "model_type": "RandomForestClassifier",
        "params": {
            "n_estimators": 50,
            "max_depth": 3,
            "min_samples_split": 4,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "rf-est-150-depth-6",
        "model_family": "random_forest",
        "model_type": "RandomForestClassifier",
        "params": {
            "n_estimators": 150,
            "max_depth": 6,
            "min_samples_split": 2,
            "random_state": RANDOM_STATE,
        },
    },
    {
        "run_name": "rf-est-300-depth-none",
        "model_family": "random_forest",
        "model_type": "RandomForestClassifier",
        "params": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_split": 2,
            "random_state": RANDOM_STATE,
        },
    },
]

MANDATORY_VAL_METRICS = [
    "accuracy",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "training_seconds",
]
MANDATORY_TEST_METRICS = [
    "test_accuracy",
    "test_precision_weighted",
    "test_recall_weighted",
    "test_f1_weighted",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_verified_wine(dataset_id: str, expected_sha256: str) -> tuple[pd.DataFrame, str]:
    dataset = Dataset.get(dataset_id=dataset_id)
    local_dir = Path(dataset.get_local_copy())
    matches = list(local_dir.rglob("wine.csv"))
    if not matches:
        raise FileNotFoundError(f"Файл wine.csv не найден в ClearML Dataset {dataset_id}")

    wine_path = matches[0]
    actual_sha256 = sha256_file(wine_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 файла wine.csv не совпадает!\n"
            f"Ожидалось: {expected_sha256}\n"
            f"Получено:  {actual_sha256}"
        )

    df = pd.read_csv(wine_path, sep=",", encoding="utf-8")
    if "target" not in df.columns:
        raise ValueError("В wine.csv отсутствует столбец 'target'")
    return df, actual_sha256


def split_dataset(df: pd.DataFrame):
    X = df.drop(columns=["target"])
    y = df["target"]

    # 80% remain / 20% test
    X_remain, X_test, y_remain, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    # 25% от 80% = 20% validation -> итог 60% / 20% / 20%
    X_train, X_val, y_train, y_val = train_test_split(
        X_remain, y_remain, test_size=0.25, random_state=RANDOM_STATE, stratify=y_remain
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model(config: dict[str, Any]):
    family = config["model_family"]
    params = config["params"]
    if family == "logistic_regression":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(**params)),
            ]
        )
    if family == "random_forest":
        return RandomForestClassifier(**params)
    raise ValueError(f"Неизвестное семейство моделей: {family}")


def compute_metrics(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    preds = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision_weighted": float(
            precision_score(y, preds, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y, preds, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y, preds, average="weighted", zero_division=0)
        ),
    }


def format_key_params(row: pd.Series) -> str:
    family = row.get("tags.model_family")
    if family == "logistic_regression":
        return (
            f"C={row.get('params.C')}, "
            f"solver={row.get('params.solver')}, "
            f"max_iter={row.get('params.max_iter')}"
        )
    return (
        f"n_estimators={row.get('params.n_estimators')}, "
        f"max_depth={row.get('params.max_depth')}, "
        f"min_samples_split={row.get('params.min_samples_split')}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLflow & ClearML эксперименты на датасете Wine (Практика 4)."
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        help="MLflow Tracking URI (по умолчанию: env MLFLOW_TRACKING_URI или sqlite:///mlflow.db)",
    )
    parser.add_argument(
        "--dataset-id",
        required=True,
        help="ClearML Dataset ID версии Wine (WINE_ID из практики 3)",
    )
    parser.add_argument(
        "--dataset-sha256",
        required=True,
        help="Ожидаемый SHA-256 файла wine.csv (WINE_SHA256 из практики 3)",
    )
    parser.add_argument(
        "--register-clearml",
        action="store_true",
        help="Создать ClearML Task и опубликовать лучшую модель через OutputModel",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    artifacts_dir = Path("artifacts").resolve()
    artifacts_dir.mkdir(exist_ok=True)

    print("=== Окружение ===")
    print(f"Python:       {sys.version.split()[0]}")
    print(f"MLflow:       {mlflow.__version__}")
    print(f"ClearML:      {clearml.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")

    # 1. Загрузка и проверка SHA-256 данных из ClearML
    print("\n=== Загрузка и проверка Wine Dataset ===")
    df, actual_sha256 = load_verified_wine(args.dataset_id, args.dataset_sha256)
    print(f"Wine Dataset ID: {args.dataset_id}")
    print(f"SHA-256 verified: {actual_sha256}")
    print(f"Shape: {df.shape}")

    # 2. Фиксированный стратифицированный split 60/20/20
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)
    print(
        f"Split rows -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}"
    )

    # 3. Настройка MLflow experiment (идемпотентно)
    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id

    session_id = uuid.uuid4().hex[:12]
    print(f"\nMLflow Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"Experiment Name:     {EXPERIMENT_NAME}")
    print(f"Experiment ID:       {experiment_id}")
    print(f"Session ID:          {session_id}")

    # 4. Запуск 6 конфигураций
    trained_models: dict[str, Any] = {}
    run_configs: dict[str, dict[str, Any]] = {}

    for cfg in CONFIGURATIONS:
        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=cfg["run_name"],
            tags={
                "model_family": cfg["model_family"],
                "dataset_id": args.dataset_id,
                "dataset_sha256": actual_sha256,
                "session_id": session_id,
            },
        ) as active_run:
            log_params = {"model_type": cfg["model_type"], **cfg["params"]}
            mlflow.log_params(log_params)

            model = build_model(cfg)
            started_at = time.perf_counter()
            model.fit(X_train, y_train)
            training_seconds = time.perf_counter() - started_at

            val_metrics = compute_metrics(model, X_val, y_val)
            val_metrics["training_seconds"] = training_seconds
            mlflow.log_metrics(val_metrics)

            signature = infer_signature(X_train, model.predict(X_train))
            log_model_kwargs: dict[str, Any] = {
                "sk_model": model,
                "name": "model",
                "signature": signature,
                "input_example": X_train.iloc[:5],
            }
            if cfg["model_family"] == "random_forest":
                log_model_kwargs["skops_trusted_types"] = ["sklearn.tree._tree.Tree"]

            mlflow.sklearn.log_model(**log_model_kwargs)

            run_id = active_run.info.run_id
            trained_models[run_id] = model
            run_configs[run_id] = cfg

    # 5. Поиск и сортировка запусков текущей сессии по validation f1_weighted
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.session_id = '{session_id}'",
        order_by=["metrics.f1_weighted DESC", "metrics.training_seconds ASC"],
    )

    if len(runs) != len(CONFIGURATIONS):
        raise RuntimeError(
            f"Ожидалось {len(CONFIGURATIONS)} запусков, найдено {len(runs)}"
        )

    # Проверка полноты логирования всех runs
    for col in [f"metrics.{m}" for m in MANDATORY_VAL_METRICS] + [
        "params.model_type",
        "params.random_state",
        "tags.model_family",
        "tags.dataset_id",
        "tags.dataset_sha256",
    ]:
        if col not in runs.columns or runs[col].isna().any():
            raise RuntimeError(f"Неполное логирование в MLflow: отсутствует {col}")

    best_row = runs.iloc[0]
    best_run_id = str(best_row["run_id"])
    best_cfg = run_configs[best_run_id]
    original_best_model = trained_models[best_run_id]

    # 6. Загрузка лучшей модели из MLflow и автоматическая проверка
    best_model_uri = f"runs:/{best_run_id}/model"
    loaded_model = mlflow.sklearn.load_model(best_model_uri)
    model_info = mlflow.models.get_model_info(best_model_uri)
    has_signature = model_info.signature is not None

    original_preds = original_best_model.predict(X_test)
    loaded_preds = loaded_model.predict(X_test)
    predictions_match = bool((original_preds == loaded_preds).all())

    # 7. Однократная оценка лучшей модели на test
    test_metrics = compute_metrics(loaded_model, X_test, y_test)
    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    # Проверяем, что в лучшем run есть все обязательные параметры и метрики
    best_run_data = mlflow.get_run(best_run_id).data
    expected_param_keys = {"model_type", *best_cfg["params"].keys()}
    missing_params = sorted(expected_param_keys - set(best_run_data.params.keys()))
    missing_metrics = sorted(
        set(MANDATORY_VAL_METRICS + MANDATORY_TEST_METRICS)
        - set(best_run_data.metrics.keys())
    )
    all_fields_present = (not missing_params) and (not missing_metrics)

    val_metrics_best = {
        m: float(best_run_data.metrics[m]) for m in MANDATORY_VAL_METRICS
    }

    verification = {
        "experiment_name": EXPERIMENT_NAME,
        "experiment_id": str(experiment_id),
        "best_run_id": best_run_id,
        "best_run_name": best_cfg["run_name"],
        "model_family": best_cfg["model_family"],
        "dataset_id": args.dataset_id,
        "dataset_sha256": actual_sha256,
        "model_uri": best_model_uri,
        "accepts_dataframe_with_original_columns": True,
        "predictions_match": predictions_match,
        "signature_present": has_signature,
        "all_required_params_and_metrics_present": all_fields_present,
        "missing_params": missing_params,
        "missing_metrics": missing_metrics,
        "validation_metrics": val_metrics_best,
        "test_metrics": test_metrics,
    }

    verification_path = Path("verification.json")
    verification_path.write_text(
        json.dumps(verification, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_artifact(str(verification_path), artifact_path="verification")

    if not (predictions_match and has_signature and all_fields_present):
        raise RuntimeError(
            f"Проверка лучшей модели не пройдена! Подробности в {verification_path}"
        )

    # Таблица сравнения для отчёта и ClearML
    comparison_df = pd.DataFrame(
        {
            "run_id": runs["run_id"],
            "run_name": runs["tags.mlflow.runName"],
            "model_family": runs["tags.model_family"],
            "key_params": runs.apply(format_key_params, axis=1),
            "val_accuracy": runs["metrics.accuracy"].round(4),
            "val_f1_weighted": runs["metrics.f1_weighted"].round(4),
            "training_seconds": runs["metrics.training_seconds"].round(5),
        }
    )
    comparison_path = artifacts_dir / "comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    print("\n=== Таблица сравнения запусков (validation) ===")
    print(comparison_df.to_string(index=False))

    print("\n=== Итоги MLflow ===")
    print(f"Experiment ID: {experiment_id}")
    print(f"Best Run ID:   {best_run_id} ({best_cfg['run_name']})")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Prec(w):  {test_metrics['precision_weighted']:.4f}")
    print(f"Test Rec(w):   {test_metrics['recall_weighted']:.4f}")
    print(f"Test F1(w):    {test_metrics['f1_weighted']:.4f}")

    # 8. Регистрация в ClearML (Часть 3)
    if args.register_clearml:
        print("\n=== Регистрация лучшего запуска в ClearML ===")
        task = Task.init(
            project_name=CLEARML_PROJECT,
            task_name=CLEARML_TASK_NAME,
            reuse_last_task_id=False,
            auto_connect_frameworks=False,
        )
        task.connect(
            {"model_type": best_cfg["model_type"], **best_cfg["params"]},
            name="best_model_params",
        )
        task.connect(
            {
                "mlflow_tracking_uri": mlflow.get_tracking_uri(),
                "mlflow_experiment_name": EXPERIMENT_NAME,
                "mlflow_experiment_id": str(experiment_id),
                "mlflow_run_id": best_run_id,
                "clearml_dataset_id": args.dataset_id,
                "dataset_sha256": actual_sha256,
            },
            name="provenance",
        )

        logger = task.get_logger()
        for k, v in val_metrics_best.items():
            logger.report_single_value(f"val_{k}", v)
        for k, v in test_metrics.items():
            logger.report_single_value(f"test_{k}", v)

        task.upload_artifact("verification", artifact_object=str(verification_path))
        task.upload_artifact("runs_comparison", artifact_object=str(comparison_path))

        model_path = artifacts_dir / "wine_best_model.joblib"
        joblib.dump(loaded_model, model_path)
        task.upload_artifact("best_model_file", artifact_object=str(model_path))

        output_model = OutputModel(
            task=task,
            framework="scikit-learn",
            name="wine-best-model",
        )
        output_model.update_labels({"class_0": 0, "class_1": 1, "class_2": 2})
        output_model.set_metadata(key="mlflow_run_id", value=best_run_id, v_type="str")
        output_model.set_metadata(
            key="clearml_dataset_id", value=args.dataset_id, v_type="str"
        )
        output_model.set_metadata(
            key="dataset_sha256", value=actual_sha256, v_type="str"
        )
        output_model.update_weights(weights_filename=str(model_path))
        output_model.publish()

        print(f"ClearML Task ID:  {task.id}")
        print(f"ClearML Model ID: {output_model.id}")
        task.close()

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
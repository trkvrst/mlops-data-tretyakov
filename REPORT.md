# Отчет по практической работе: версионирование данных с DVC и ClearML

## 1. Окружение и версии
- **Python:** 3.12
- **DVC:** 3.67.1
- **ClearML:** 2.1.12
- **scikit-learn:** 1.9.1
- **pandas:** 3.0.6

## 2. Git и DVC
- **Ссылка на репозиторий:** https://github.com/trkvrst/mlops-data-tretyakov.git
- **Локальный DVC remote:** `../my_dvc_remote` (сохранен на уровень выше репозитория)

### Git commits и tags:
- `8c74171` — Add base dataset v1 (создан tag `data-v1`)
- `dbb5315` — Configure local DVC remote
- `49102ea` — Добавлен датасет Wine (ветка feature/wine)
- `cd0c3d0` — Добавлены вычисляемые признаки в Iris (ветка feature/iris-features)
- `bafc7ec` — Merge branch 'feature/wine' into feature/iris-features (слияние веток)

### Хэши файлов (SHA-256):
- **Базовый iris.csv:** 6d700503c9c2e2c71d187b889a87af8a8d3a6dd5bae1266d46f4ee4db5a6349f
- **Итоговый wine.csv:** 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
- **Итоговый iris.csv с признаками:** 3e1ba63f55da2aabc432d00b1670140f5162bf9ef34b837598ec2fc176c9ff26
- **Итоговый data.dvc:** b63003486e5847feba08f387096e7a53191e49eae92790a231dc6c99bbce7692

**Результат восстановления из чистого clone:** 
Клонирование Git-репозитория прошло успешно. Команда `dvc pull` корректно скачала оба финальных файла (`iris.csv` с вычисляемыми признаками и добавленный `wine.csv`) из настроенного `local_remote` хранилища.

## 3. ClearML Dataset
- **BASE_ID:** b68d4172f0374720a89eaa71f5ae917b
- **WINE_ID:** 468064b8e1e3449382f39e13629df77c
- **IRIS_FEATURES_ID:** 584e9d62a993471aa0df3066328695be

**Состав и хэши трех скачанных версий:**
*   **Версия 1.0.0 (Base):**
    *   Файл: `iris.csv` (SHA-256: 6d700503c9c2e2c71d187b889a87af8a8d3a6dd5bae1266d46f4ee4db5a6349f)
    *   Строк: 150, Столбцов: 5
*   **Версия 1.1.0 (Child Wine):**
    *   Файл: `iris.csv` (SHA-256: 6d700503c9c2e2c71d187b889a87af8a8d3a6dd5bae1266d46f4ee4db5a6349f)
    *   Файл: `wine.csv` (SHA-256: 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60)
    *   Строк: 178, Столбцов: 14
*   **Версия 2.0.0 (Iris Features):**
    *   Файл: `iris.csv` (с дополнительными вычисляемыми столбцами `sepal_area` и `petal_area`)

## 4. Сравнительная таблица

| Характеристика | DVC | ClearML Dataset |
| :--- | :--- | :--- |
| **Идентификатор версии** | Определяется Git-коммитом и хэшем в файле `.dvc`. | Определяется уникальным Dataset ID и lineage. |
| **Расположение метаданных** | В системе контроля версий Git (файл `.dvc`). | На сервере ClearML (ClearML Server). |
| **Расположение файлов** | В настроенном DVC remote (локальное хранилище, S3 и т.д.). | На ClearML File Server или внешнем storage. |
| **Создание дочерней версии** | Путем создания новой Git-ветки или Git-коммита. | Создание нового Dataset с явным указанием `parent_datasets`. |
| **Способ переключения версии** | Через `git switch` на нужную ветку, а затем `dvc checkout`. | Через запрос конкретной версии по Dataset ID в коде. |
| **Восстановление на чистой машине** | Выполнение `git clone` репозитория, а затем `dvc pull`. | Запрос `Dataset.get(id)` и получение локальной копии. |
| **Поведение при ветвлении** | Используется механизм Git branches для параллельной работы. | Указание одного и того же родителя (parent) для нескольких новых версий. |
| **Поведение при слиянии** | Происходит Git merge с использованием специального DVC merge driver. | Создание производной версии с указанием нескольких parents. |
| **Связь версии с Git** | Жестко связана: Git хранит историю `.dvc` файлов. | Не связана напрямую: ID датасета независим от коммитов. |
| **Доступность через UI** | Зависит от сторонних сервисов (например, DVC Studio). | Доступно "из коробки" в ClearML Web UI. |

## 5. Ответы на контрольные вопросы

1. **Какой объект однозначно определяет версию данных в DVC?**
Версию данных однозначно определяет хэш, записанный в `.dvc`-файле (или `dvc.lock`), который, в свою очередь, зафиксирован в конкретном Git-коммите.
2. **Почему одного Git-коммита недостаточно без DVC remote?**
Git хранит только легковесные метаданные DVC. Сами объемные данные находятся в локальном DVC cache, и без загрузки их в DVC remote другой пользователь или сервер не сможет получить физические файлы при восстановлении.
3. **Чем Dataset version отличается от Dataset ID в ClearML?**
Dataset version — это просто человекочитаемый номер (например, 1.0.0), который пользователи могут вводить неоднозначно. Dataset ID — это строгий уникальный идентификатор конкретного состояния данных в базе ClearML.
4. **Почему `finalize()` нельзя считать созданием следующей версии?**
Метод `finalize()` просто делает текущую версию неизменяемой (immutable), предотвращая дальнейшее добавление файлов, но не порождает новый набор данных.
5. **Как доказать, что ClearML version 2.0.0 создана от базы, а не от 1.1.0?**
Это подтверждается lineage (графом зависимостей): при создании версии 2.0.0 в параметре `parent_datasets` указывается Dataset ID версии 1.0.0 (базы), а не 1.1.0.
6. **Что произойдёт, если после `git switch` не выполнить DVC checkout?**
Метаданные Git переключатся на новую ветку, но реальные рабочие файлы в директории `workspace` останутся от старой ветки, что приведет к рассинхронизации данных и кода.
7. **В каком сценарии удобнее DVC, а в каком ClearML Dataset?**
DVC удобнее для тесной привязки данных к коду при разработке (использование веток Git, разрешение конфликтов слияния скриптов и данных одновременно). ClearML Dataset удобнее, когда наборы данных выступают независимыми артефактами, требующими централизованного хранения и удобного поиска через Web UI для различных ML-экспериментов.

---

## Эксперименты (Практика 4)

### 1. Окружение для экспериментов
- **Python:** 3.12.7
- **MLflow:** 3.18.0
- **ClearML:** 2.3.0
- **scikit-learn:** 1.9.1

### 2. Данные и схема разделения (split)
- **Источник:** ClearML Dataset из практики 3 (`MIIT/MLOps/practice_3/tretyakov`, версия `1.1.0`)
- **ClearML Dataset ID (`WINE_ID`):** `468064b8e1e3449382f39e13629df77c`
- **SHA-256 файла `wine.csv`:** `38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60`
- **Размерность таблицы:** 178 строк, 14 столбцов (`target` — целевая переменная, 13 числовых признаков)
- **Схема split:** стратифицированное разделение по `target` с фиксированным `random_state=42` в долях **60% / 20% / 20%**:
  - `train`: 106 строк (60%)
  - `validation`: 36 строк (20%)
  - `test`: 36 строк (20%, не участвует в выборе конфигурации)

### 3. Параметры MLflow и идентификаторы ClearML
- **MLflow Tracking URI:** `sqlite:///mlflow.db`
- **MLflow Experiment Name:** `miit-mlops-practice-4-tretyakov`
- **MLflow Experiment ID:** `1`
- **Лучший MLflow Run ID:** `989490e8a5e243fd8aca0b2713873412` (`rf-est-150-depth-6`)
- **ClearML Project / Task:** `MIIT/MLOps/practice_4/tretyakov` / `wine-best-model`
- **ClearML Task ID:** `fe70bc3d2be044ae8e77b338e6e6e204`
- **ClearML Model ID (OutputModel, Published):** `88055bea5dc84330bcf77ee8fb70f84b`

### 4. Таблица запусков (validation)

| run ID | model family | основные параметры | validation F1 | training time (s) |
| :--- | :--- | :--- | ---: | ---: |
| `989490e8a5e243fd8aca0b2713873412` | `random_forest` | `n_estimators=150, max_depth=6, min_samples_split=2` | 1.0000 | 0.06896 |
| `e8e99aa6aa7645799ea909e6ca361d25` | `random_forest` | `n_estimators=50, max_depth=3, min_samples_split=4` | 0.9448 | 0.02600 |
| `0ffe1fb4924f408cbf183c68905be585` | `random_forest` | `n_estimators=300, max_depth=None, min_samples_split=2` | 0.9448 | 0.13603 |
| `88991147ccb14d259ac7c6a391c8caef` | `logistic_regression` | `C=1.0, solver=lbfgs, max_iter=1000` | 0.9435 | 0.00333 |
| `32bca738ab0648c4bc733233589cbd91` | `logistic_regression` | `C=0.1, solver=lbfgs, max_iter=1000` | 0.9435 | 0.04752 |
| `98af653fab014871bfc31ba872af3360` | `logistic_regression` | `C=10.0, solver=lbfgs, max_iter=1000` | 0.9147 | 0.00326 |

### 5. Обоснование выбора лучшей модели и анализ времени обучения
Лучшей конфигурацией по метрике `f1_weighted` на `validation` выбран запуск `989490e8a5e243fd8aca0b2713873412` (`RandomForestClassifier` с `n_estimators=150, max_depth=6, min_samples_split=2`), показавший `validation F1 = 1.0000` и `validation accuracy = 1.0000`.

**Анализ времени обучения и качества:**
- Конфигурации `LogisticRegression` обучаются быстрее (от `0.0033` с при `C=1.0` и `C=10.0`), но уступают по качеству на validation (`0.9147–0.9435`), причём ослабление регуляризации до `C=10.0` ухудшает F1 до `0.9147`.
- Увеличение числа деревьев Random Forest с 150 до 300 без ограничения глубины (`max_depth=None`) почти вдвое увеличило время обучения (`0.1360` с против `0.0690` с), но снизило validation F1 до `0.9448`.
- Конфигурация `rf-est-150-depth-6` даёт оптимальный баланс: умеренное время обучения (`0.069` с) и максимальное качество на validation без избыточного усложнения ансамбля.

### 6. Итоговая оценка на test и проверка модели
После выбора лучшего run и его загрузки по URI `runs:/989490e8a5e243fd8aca0b2713873412/model` выполнена автоматическая проверка (результаты сохранены в `verification.json` и прикреплены к MLflow run и ClearML Task):
- модель принимает `DataFrame` с исходными именами столбцов;
- предсказания исходной и загруженной моделей полностью совпадают (`predictions_match: true`);
- `signature` присутствует, все обязательные параметры и метрики залогированы.

**Метрики лучшей модели на `test` (однократная оценка):**
- `test_accuracy`: `0.9444`
- `test_precision_weighted`: `0.9491`
- `test_recall_weighted`: `0.9444`
- `test_f1_weighted`: `0.9435`

### 7. Запуск проекта и локального MLflow UI в чистом окружении

```bash
git clone https://github.com/trkvrst/mlops-data-tretyakov.git
cd mlops-data-tretyakov
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

# Авторизация ClearML (требуется для скачивания Wine Dataset по ID)
clearml-init

# Запуск экспериментов (добавьте --register-clearml для создания ClearML Task и OutputModel)
python run_experiments.py \
  --tracking-uri sqlite:///mlflow.db \
  --dataset-id 468064b8e1e3449382f39e13629df77c \
  --dataset-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60

# Просмотр запусков в локальном MLflow UI (http://127.0.0.1:8080)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 8080
```

import os
from pathlib import Path
from clearml import Dataset

# Настройки проекта
project_name = "MIIT/MLOps/practice_3/tretyakov"
dataset_name = "sklearn-tabular-tretyakov"

def cleanup_data_folder():
    """Удаляет старые CSV перед генерацией новых"""
    for file in Path("data").glob("*.csv"):
        file.unlink()

# --- 1. Базовая версия (1.0.0) ---
print("\n>>> Подготовка базовой версии...")
cleanup_data_folder()
os.system("python prepare_data.py base")

base_dataset = Dataset.create(
    dataset_project=project_name,
    dataset_name=dataset_name,
    dataset_version="1.0.0",
    dataset_tags=["base"],
    description="Базовая версия: исходный Iris"
)
base_dataset.add_files(path="data/iris.csv")
base_dataset.upload()
base_dataset.finalize()
base_id = base_dataset.id
print("BASE_ID:", base_id)


# --- 2. Дочерняя версия с Wine (1.1.0) ---
print("\n>>> Подготовка версии с Wine...")
os.system("python prepare_data.py wine") # Добавит wine.csv рядом с iris.csv

wine_dataset = Dataset.create(
    dataset_project=project_name,
    dataset_name=dataset_name,
    dataset_version="1.1.0",
    parent_datasets=[base_id], # Строго указываем предка
    description="Добавлен датасет Wine"
)
wine_dataset.add_files(path="data/wine.csv") # Загружаем только новый файл
wine_dataset.upload()
wine_dataset.finalize()
wine_id = wine_dataset.id
print("WINE_ID:", wine_id)


# --- 3. Отдельная ветвь lineage (2.0.0) ---
print("\n>>> Подготовка версии с признаками Ириса...")
cleanup_data_folder()
os.system("python prepare_data.py iris_features") # Создаст только измененный iris.csv

iris_features_dataset = Dataset.create(
    dataset_project=project_name,
    dataset_name=dataset_name,
    dataset_version="2.0.0",
    parent_datasets=[base_id], # СНОВА используем базовый ID
    description="Iris с добавленными признаками (отдельная ветка)"
)
iris_features_dataset.add_files(path="data/iris.csv")
iris_features_dataset.upload()
iris_features_dataset.finalize()
iris_features_id = iris_features_dataset.id
print("IRIS_FEATURES_ID:", iris_features_id)


# --- 4. Скачивание версий для проверки ---
print("\n>>> Скачивание версий для отчета...")
download_base = "clearml_downloads/base_1_0_0"
download_wine = "clearml_downloads/wine_1_1_0"
download_iris = "clearml_downloads/iris_features_2_0_0"

Dataset.get(dataset_id=base_id).get_mutable_local_copy(target_folder=download_base, overwrite=False)
Dataset.get(dataset_id=wine_id).get_mutable_local_copy(target_folder=download_wine, overwrite=False)
Dataset.get(dataset_id=iris_features_id).get_mutable_local_copy(target_folder=download_iris, overwrite=False)

print("\nУСПЕХ! Все версии загружены и скачаны обратно. Скопируйте ID выше в REPORT.md.")
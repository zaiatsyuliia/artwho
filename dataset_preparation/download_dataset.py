"""
Запуск:
- завантажити WikiArt і Kaggle та відфільтрувати виключених художників
    python dataset_preparation/download_dataset.py
"""

import json, os, shutil, sys, tempfile, unicodedata
from pathlib import Path
from dotenv import load_dotenv

load_dotenv("dataset_preparation/.env")

ROOT = Path("D:/wikiart")
CACHE = ROOT / "hf_cache"
TMP = ROOT / "tmp"
WIKIART_DIR = ROOT / "dataset"
KAGGLE_DIR = ROOT / "kaggle_artworks"
IMAGES_DIR = KAGGLE_DIR / "images" / "images"

os.environ["HF_HOME"] = str(CACHE)
os.environ["HF_DATASETS_CACHE"] = str(CACHE / "datasets")
os.environ["HF_HUB_CACHE"] = str(CACHE / "hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE / "hub")
os.environ["TMPDIR"] = str(TMP)
tempfile.tempdir = str(TMP)

for path in [CACHE / "datasets", CACHE / "hub", TMP, KAGGLE_DIR]:
    path.mkdir(parents=True, exist_ok=True)

from datasets import load_dataset, load_dataset_builder
import kaggle
import pandas as pd


def normalize_name(name: str) -> str:
    """Нормалізує ім'я до нижнього регістру без діакритики та спецсимволів"""
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")
    return name.lower().replace(" ", "_").replace("-", "_")


def load_excluded_indices(builder) -> set:
    """Повертає множину індексів художників, яких треба виключити з WikiArt"""
    with open("dataset_preparation/excluded_artists.json", "r", encoding="utf-8") as f:
        excluded_slugs = set(json.load(f)["excluded_artists"].keys())

    return {
        i for i, slug in enumerate(builder.info.features["artist"].names)
        if slug in excluded_slugs
    }


def check_disk_space(info):
    """Перевіряє наявність вільного місця на диску перед завантаженням"""
    required_gb = (
        (info.download_size or 0) + (info.dataset_size or 0)
    ) / (1024 ** 3) * 1.3 + 5

    free_gb = shutil.disk_usage("D:/").free / (1024 ** 3)

    if free_gb < required_gb:
        sys.exit(
            f"Недостатньо місця: {free_gb:.1f} GB доступно, потрібно ~{required_gb:.1f} GB"
        )


def download_wikiart(builder, excluded_indices: set):
    """Завантажує WikiArt, фільтрує виключених художників та зберігає на диск"""
    if (WIKIART_DIR / "dataset_info.json").exists():
        print(f"WikiArt вже існує: {WIKIART_DIR}")
        shutil.rmtree(CACHE, ignore_errors=True)
        return

    check_disk_space(builder.info)

    print("Завантаження WikiArt...")

    dataset = load_dataset(
        "huggan/wikiart",
        split="train",
        cache_dir=str(CACHE / "datasets"),
    )

    dataset = dataset.filter(lambda x: int(x["artist"]) not in excluded_indices)
    dataset.save_to_disk(str(WIKIART_DIR))

    # очищаємо кеш одразу після збереження — він більше не потрібен
    shutil.rmtree(CACHE, ignore_errors=True)

    print(f"WikiArt збережено: {WIKIART_DIR} | Зображень: {len(dataset)}")


def download_kaggle():
    """Завантажує Kaggle датасет"""
    if (KAGGLE_DIR / "artists.csv").exists() and (KAGGLE_DIR / "images").exists():
        print(f"Kaggle вже існує: {KAGGLE_DIR}")
        return

    print("Завантаження Kaggle dataset...")

    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        "ikarus777/best-artworks-of-all-time",
        path=str(KAGGLE_DIR),
        unzip=True,
    )

    resized_dir = KAGGLE_DIR / "resized"
    if resized_dir.exists():
        shutil.rmtree(resized_dir)
        print("resized видалено")


def filter_kaggle_artists():
    """Видаляє виключених художників з Kaggle: папки зображень та рядки у artists.csv"""
    artists_df = pd.read_csv(KAGGLE_DIR / "artists.csv")

    excluded_artists = set(
        artists_df[
            artists_df["nationality"].fillna("").str.lower() == "russian"
        ]["name"]
    )

    print("\nВиключені Kaggle художники:")
    for name in sorted(excluded_artists):
        print(f"  - {name}")

    excluded_slugs = {normalize_name(name) for name in excluded_artists}

    removed_dirs = 0
    if IMAGES_DIR.exists():
        for folder in IMAGES_DIR.iterdir():
            if folder.is_dir() and normalize_name(folder.name) in excluded_slugs:
                shutil.rmtree(folder)
                removed_dirs += 1
                print(f"Видалено папку: {folder.name}")

    # оновлюємо csv без виключених художників
    artists_df[~artists_df["name"].isin(excluded_artists)].to_csv(
        KAGGLE_DIR / "artists.csv", index=False
    )

    print(f"\nВидалено папок: {removed_dirs}")
    print("artists.csv оновлено")


def main():
    builder = load_dataset_builder("huggan/wikiart")
    excluded_indices = load_excluded_indices(builder)

    download_wikiart(builder, excluded_indices)
    download_kaggle()
    filter_kaggle_artists()

    print("Готово")


if __name__ == "__main__":
    main()
"""
Запуск:
- побудувати top10/top25 і повний список художників
    python dataset_preparation/prepare_artist_lists.py
"""

import json, re, shutil
from collections import Counter
from pathlib import Path
import pyarrow as pa
import pyarrow.ipc as ipc
from bs4 import BeautifulSoup
from datasets import load_dataset_builder
from ftfy import fix_text
from selenium import webdriver

ROOT = Path("D:/wikiart")
WIKIART_DIR = ROOT / "dataset"
KAGGLE_IMAGES = ROOT / "kaggle_artworks" / "images" / "images"
KAGGLE_CACHE = ROOT / "kaggle_cache"
EXCLUSION_LIST = Path("dataset_preparation/excluded_artists.json")
TOP_ARTISTS_FILE = Path("dataset_preparation/top_artists.json")
ALL_ARTISTS_FILE = Path("dataset_preparation/all_artists.json")

URL = "https://theartwolf.com/most-important-painters/"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def normalize(s: str) -> str:
    """Нормалізує ім'я художника до slug-формату"""
    s = fix_text(s).lower()
    for k, v in {"é":"e","è":"e","ê":"e","á":"a","à":"a","ä":"a","ö":"o","ó":"o",
                 "ø":"o","ü":"u","ú":"u","í":"i","ñ":"n","ç":"c","ł":"l"}.items():
        s = s.replace(k, v)
    s = re.sub(r"\([^)]*\)", "", s)
    s = s.replace("_", "-").replace(" ", "-")
    s = re.sub(r"[^a-z0-9\-]+", "-", s)
    return re.sub(r"-+", "-", s).strip("-")


def read_wikiart_counts(dataset_slugs: list[str]) -> dict[str, int]:
    """Читає .arrow файли WikiArt і рахує кількість робіт на художника"""
    counter = Counter()
    for arrow_file in sorted(WIKIART_DIR.glob("data-*.arrow")):
        with open(arrow_file, "rb") as f:
            try:
                reader = ipc.open_stream(f)
            except pa.lib.ArrowInvalid:
                f.seek(0)
                reader = ipc.open_file(f)

            batches = (
                reader.get_batch(i) for i in range(reader.num_record_batches)
            ) if hasattr(reader, "num_record_batches") else reader

            for batch in batches:
                for val in batch.column("artist"):
                    counter[val.as_py()] += 1

    return {dataset_slugs[artist_id]: count for artist_id, count in counter.items()}


def read_kaggle_counts() -> dict[str, int]:
    """Рахує кількість зображень у папках Kaggle dataset"""
    if not KAGGLE_IMAGES.exists():
        print("Kaggle images не знайдено, пропускаємо")
        return {}

    result = {}
    for folder in KAGGLE_IMAGES.iterdir():
        if not folder.is_dir():
            continue

        count = 0
        for f in folder.iterdir():
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                count += 1
        if count > 0:
            result[normalize(folder.name)] = count
    return result


def apply_rules(wikiart_n: int, kaggle_n: int | None) -> tuple[str, int, str]:
    """
    Визначає, яке джерело краще (WikiArt чи Kaggle)
    
    WikiArt ≥ 500:
        якщо Kaggle має від 100 до 500 зображень - обирається Kaggle;
        якщо Kaggle має більше 500 зображень - обирається джерело з меншою кількістю з двох;
        в інших випадках залишається WikiArt

    WikiArt < 100:
        якщо Kaggle має від 100 до 500 зображень - обирається Kaggle;
        якщо Kaggle < 100 - обирається джерело з більшою кількістю зображень;
        якщо Kaggle > 500 - залишається WikiArt

    100 ≤ WikiArt < 500:
        якщо Kaggle має від 100 до 500 зображень і більше, ніж WikiArt - обирається Kaggle;
        в інших випадках залишається WikiArt
    """
    if kaggle_n is None:
        return "wikiart", wikiart_n, "Kaggle немає"

    # WikiArt ≥ 500
    if wikiart_n >= 500:
        if kaggle_n > 500:
            if kaggle_n < wikiart_n:
                return "kaggle", kaggle_n, "Kaggle менше за WikiArt (>500)"
            return "wikiart", wikiart_n, "WikiArt менше або рівний Kaggle (>500)"

        if 100 <= kaggle_n <= 500:
            return "kaggle", kaggle_n, "Kaggle в діапазоні 100-500"

        return "kaggle", kaggle_n, "Kaggle < 100"

    # WikiArt < 100
    if wikiart_n < 100:
        if 100 <= kaggle_n <= 500:
            return "kaggle", kaggle_n, "Kaggle 100-500"

        if kaggle_n < 100:
            if kaggle_n > wikiart_n:
                return "kaggle", kaggle_n, "Kaggle більше"
            return "wikiart", wikiart_n, "WikiArt більше"

        return "wikiart", wikiart_n, "Kaggle > 500"

    # 100 ≤ WikiArt < 500
    if 100 <= wikiart_n < 500:
        if 100 <= kaggle_n < 500:
            if kaggle_n > wikiart_n:
                return "kaggle", kaggle_n, "Kaggle більше (100–500)"
            return "wikiart", wikiart_n, "WikiArt більше (100–500)"

        return "wikiart", wikiart_n, "Kaggle поза діапазоном"

    return "wikiart", wikiart_n, "WikiArt краще"


def copy_kaggle_to_cache(slug: str) -> None:
    """Копіює зображення художника з Kaggle dataset у локальний кеш"""
    # шукаємо папку по slug, бо регістр може відрізнятись
    src = None

    for folder in KAGGLE_IMAGES.iterdir():
        if folder.is_dir() and normalize(folder.name) == slug:
            src = folder
            break

    if src is None:
        print(f"Kaggle папку не знайдено для: {slug}")
        return

    dest = KAGGLE_CACHE / slug
    dest.mkdir(parents=True, exist_ok=True)

    for img in src.iterdir():
        if not (img.is_file() and img.suffix.lower() in IMAGE_EXTS):
            continue

        out = dest / img.name
        if not out.exists():
            shutil.copy2(img, out)


def get_ranked_artists() -> list[str]:
    """Парсить рейтинг художників з сайту TheArtWolf"""
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")

    driver = webdriver.Chrome(options=options)
    driver.get(URL)
    html = driver.page_source
    driver.quit()

    Path("dataset_preparation/theartwolf.html").write_text(html, encoding="utf-8")

    text = BeautifulSoup(html, "html.parser").get_text("\n")
    matches = re.findall(r"\n([A-ZÉÈÁÀÄÖÜÍÑÇ\-\.\s]{4,})\s+\((?:c\.)?\d{4}", text)

    seen, result = set(), []
    for m in matches:
        name = " ".join(m.split()).title()
        if len(name.split()) <= 5 and name not in seen:
            seen.add(name)
            result.append(name)

    return result


def build_artist_entry(slug, dataset_slugs, wikiart_counts, kaggle_counts):
    """Будує запис художника та копіює Kaggle-дані якщо потрібно"""
    wa_count = wikiart_counts.get(slug, 0)
    kg_count = kaggle_counts.get(slug)
    source, final, _ = apply_rules(wa_count, kg_count)

    print(f"  [{source:>7}] {slug:<40} wa={wa_count} kg={kg_count} - {final}")

    if source == "kaggle":
        copy_kaggle_to_cache(slug)

    return {
        "slug": slug,
        "index": dataset_slugs.index(slug) if slug in dataset_slugs else -1,
        "source": source,
        "final_count": final,
    }


def build_top(dataset_slugs, excluded, wikiart_counts, kaggle_counts):
    """Будує top10/top25 за рейтингом"""
    dataset_set = set(dataset_slugs)
    ranked = [
        normalize(name) for name in get_ranked_artists()
    ]

    # зберігаємо порядок рейтингу, прибираємо дублі й виключених
    matched = list(dict.fromkeys(
        s for s in ranked if s in dataset_set and s not in excluded
    ))

    result = {}
    for label, n in (("top10", 10), ("top25", 25)):
        print(f"\n{label.upper()} художники")
        result[label] = [
            build_artist_entry(slug, dataset_slugs, wikiart_counts, kaggle_counts)
            for slug in matched[:n]
        ]

    TOP_ARTISTS_FILE.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), "utf-8"
    )

def build_all(dataset_slugs, excluded, wikiart_counts, kaggle_counts):
    """Будує повний список"""
    KAGGLE_CACHE.mkdir(parents=True, exist_ok=True)

    wikiart_slugs = [
        s for s in dataset_slugs
        if s not in excluded and s != "Unknown Artist"
    ]
    wikiart_set = set(wikiart_slugs)

    # художники лише з Kaggle(відсутні у WikiArt і не виключені)
    kaggle_only = {
        slug: count for slug, count in kaggle_counts.items()
        if slug not in excluded and slug not in wikiart_set
    }

    print(f"WikiArt після фільтрації: {len(wikiart_slugs)}")
    print(f"Нових з Kaggle: {len(kaggle_only)}")

    all_artists = [
        build_artist_entry(slug, dataset_slugs, wikiart_counts, kaggle_counts)
        for slug in wikiart_slugs
    ]

    for slug in sorted(kaggle_only, key=kaggle_only.get, reverse=True):
        copy_kaggle_to_cache(slug)
        all_artists.append({
            "slug": slug, "index": -1,
            "source": "kaggle", "final_count": kaggle_only[slug],
        })

    ALL_ARTISTS_FILE.write_text(json.dumps({
        "artists": all_artists,
        "kaggle_cache_dir": str(KAGGLE_CACHE),
        "wikiart_dir": str(WIKIART_DIR),
    }, ensure_ascii=False, indent=2), "utf-8")

    kaggle_swapped = sum(1 for a in all_artists if a["source"] == "kaggle" and a["index"] != -1)
    print(f"Всього художників: {len(all_artists)}")
    print(f"  - WikiArt замінено на Kaggle: {kaggle_swapped}")
    print(f"  - Нових з Kaggle: {len(kaggle_only)}")


def main():
    dataset_slugs = list(
        load_dataset_builder("huggan/wikiart")
        .info.features["artist"].names
    )

    excluded = set(
        json.loads(EXCLUSION_LIST.read_text("utf-8"))["excluded_artists"].keys()
    )

    print(f"WikiArt dataset: {len(dataset_slugs)} художників")
    print(f"Excluded: {len(excluded)}")

    wikiart_counts = read_wikiart_counts(dataset_slugs)
    kaggle_counts = read_kaggle_counts()

    print(f"\nЗчитано WikiArt: {len(wikiart_counts)} художників")
    print(f"Зчитано Kaggle: {len(kaggle_counts)} художників")

    build_top(dataset_slugs, excluded, wikiart_counts, kaggle_counts)

    print("\nУсі художники")
    build_all(dataset_slugs, excluded, wikiart_counts, kaggle_counts)


if __name__ == "__main__":
    main()
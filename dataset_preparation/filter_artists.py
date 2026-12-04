"""
Запуск:
- знайти виключених художників і записати excluded_artists.json
    python dataset_preparation/filter_artists.py
"""

import json, time, requests
from pathlib import Path
from datasets import load_dataset_builder

CACHE_FILE = Path("dataset_preparation/artist_cache.json")
EXCLUSION_FILE = Path("dataset_preparation/excluded_artists.json")

TARGET_QIDS = {"Q159", "Q34266"}
ARTIST_KEYWORDS = {"painter", "artist", "illustrator"}
HEADERS = {"User-Agent": "ArtistFilter/1.0"}
HARDCODED = {"joaquã­n-sorolla": "Joaquín Sorolla"}

SEARCH_URL = "https://www.wikidata.org/w/api.php"
ENTITY_URL = "https://www.wikidata.org/wiki/Special:EntityData/{}.json"


def slug_to_name(slug):
    """Перетворює slug художника на читабельне ім'я"""
    return HARDCODED.get(slug) or " ".join(
        p.capitalize() for p in slug.replace("_", "-").split("-")
    )


def wikidata_get(url, params=None):
    """Виконує GET-запит до Wikidata з повторними спробами при помилках"""
    for attempt in range(5):
        wait = 5 + attempt * 5
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code in {429, 500, 502, 503, 504}:
                # тимчасова помилка сервера, пробуємо ще раз
                time.sleep(wait) 
                continue

            r.raise_for_status()
            return r
        except Exception:
            time.sleep(wait)
    return None  # всі спроби вичерпано


def find_qids(name):
    """Шукає художника у Wikidata та повертає список QID"""
    r = wikidata_get(SEARCH_URL, {
        "action": "wbsearchentities",
        "search": name,
        "language": "en",
        "format": "json",
        "limit": 10,
    })

    if not r:
        return []

    data = r.json().get("search", [])
    first_word = name.lower().split()[0]

    qids = []
    for x in data:
        desc = (x.get("description") or "").lower()
        label = (x.get("label") or "").lower()

        # залишаємо лише потенційних художників або збіг по імені
        if any(kw in desc for kw in ARTIST_KEYWORDS) or first_word in label:
            qids.append(x["id"])

    return qids


def get_countries(qid):
    """Повертає список країн громадянства художника"""
    time.sleep(1.0)  # пауза щоб не перевантажувати API
    r = wikidata_get(ENTITY_URL.format(qid))
    
    if not r:
        return []

    claims = r.json().get("entities", {}).get(qid, {}).get("claims", {})
    # перебираємо властивості за пріоритетом: P27 = громадянство, P495 = країна походження, P17 = країна
    for prop in ("P27", "P495", "P17"):
        entries = claims.get(prop)
        if not entries:
            continue

        return [
            c["mainsnak"]["datavalue"]["value"]["id"]
            for c in entries
            if c.get("mainsnak", {}).get("datavalue")
        ]

    return []


def is_target_artist(name):
    """Перевіряє, чи художник підпадає під критерії виключення"""
    if name.lower() == "unknown artist":
        return False, "unknown"
    
    qids = find_qids(name)
    if not qids:
        return False, "not found"
    
    for qid in qids:
        countries = get_countries(qid)
        if not countries:
            continue  # немає даних про країну, пробуємо наступний QID
        
        # якщо знайдено країну з списку виключення
        if any(c in TARGET_QIDS for c in countries):
            return True, "excluded"
        return False, "not excluded"
    return False, "not found"


def main():
    slugs = list(load_dataset_builder("huggan/wikiart").info.features["artist"].names)
    print(f"Художників: {len(slugs)}")

    # завантажуємо кеш щоб не запитувати Wikidata повторно
    cache = json.loads(CACHE_FILE.read_text("utf-8")) if CACHE_FILE.exists() else {}
    print(f"Кеш: {len(cache)}")

    results = {}
    for slug in slugs:
        name = slug_to_name(slug)
        cached = cache.get(slug)

        # беремо з кешу, якщо вже є валідний запис
        if cached and not str(cached.get("status", "")).startswith("error"):
            results[slug] = cached
            continue

        excluded, status = is_target_artist(name)
        results[slug] = cache[slug] = {"name": name, "excluded": excluded, "status": status}

        # зберігаємо кеш після кожного запиту
        CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), "utf-8")
        time.sleep(3.0)

    excluded_indices = [
        i for i, slug in enumerate(slugs)
        if results.get(slug, {}).get("excluded")
    ]

    excluded_artists = {
        slug: slug_to_name(slug)
        for slug in slugs
        if results.get(slug, {}).get("excluded")
    }

    print(f"Виключається: {len(excluded_indices)}, береться для моделі: {len(slugs) - len(excluded_indices)}")

    EXCLUSION_FILE.write_text(json.dumps({
        "excluded_indices": excluded_indices,
        "excluded_artists": excluded_artists,
    }, ensure_ascii=False, indent=2), "utf-8")

    print(f"EXCLUDED_ARTIST_INDICES = {excluded_indices}")


if __name__ == "__main__":
    main()
"""
Запуск:
- завантажити картини всіх художників зі списку
    python download_ukr_artists.py --out D:/wikiart/ukrartists
- завантажити картини лише вказаних художників
    python download_ukr_artists.py --out D:/wikiart/ukrartists --artists trush pymonenko
"""

import argparse, csv, hashlib, io, re, sys, time, imagehash, requests
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from PIL import Image

WIKIART = "https://www.wikiart.org/"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"

# заголовки запитів до WikiArt
WIKIART_UA = {"User-Agent": "Mozilla/5.0 python-requests", "Accept-Language": "en,uk;q=0.8"}

# email для Wikimedia (вимагає контакт у запитах)
EMAIL = ""

# заголовки запитів до Commons
COMMONS_UA = {"User-Agent": f"ukr-art-classifier/1.0 (contact: {EMAIL}) python-requests"}

ARTISTS = {
    "shevchenko": ("en/taras-shevchenko", "Paintings by Taras Shevchenko"),
    "primachenko": ("en/maria-primachenko", None),
    "bilokur": ("en/kateryna-bilokur", None),
    "bohomazov": ("en/oleksandr-bogomazov", "Paintings by Alexander Bogomazov"),
    "murashko": ("en/oleksandr-murashko", "Paintings by Oleksandr Murashko"),
    "vasylkivsky": ("uk/vasilkivskiy", "Paintings by Serhii Vasylkivskyi"),
    "trush": ("uk/trush-ivan-ivanovych", "Paintings by Ivan Trush"),
    "pymonenko": ("uk/mikola-pimonenko", "Paintings by Mykola Pymonenko"),
    "marchuk": ("uk/marchuk-ivan-stepanovich", None),
    "novakivsky": ("en/oleksa-novakivskiy", "Paintings by Oleksa Novakivskyi"),
}

# художники, для яких Commons докачує картини, якщо --artists не вказано
COMMONS_DEFAULT = ["vasylkivsky", "trush", "murashko", "bohomazov"]

# назви файлів, які явно не є картинами
SKIP_RE = re.compile(
    r"grave|могил|памятник|пам'ятник|monument|stamp|cartes postales|"
    r"autograph|автограф|signature|information board|vodolaha|founders|"
    r"park \d|sculpture|bust of", re.I)

FIELDS = ["artist", "title", "year", "page_url", "image_url", "file",
          "sha256", "phash", "width", "height"]

MIN_SIDE = 300 # px, менші зображення відкидаємо
PHASH_DIST = 4 # макс. різниця phash, за якої картини вважаються дублікатами
DEPTH = 2 # глибина обходу підкатегорій Commons
THUMB_WIDTH = 1280 # px мініатюри з Commons лише стандартні розміри


def request(session, method, url, retries=3, timeout=40, **kw):
    """Надсилає запит до сайту й повторює його, якщо сайт не відповів"""
    # кілька спроб, бо сайт може тимчасово не відповісти
    for attempt in range(1, retries + 1):
        try:
            r = session.request(method, url, timeout=timeout, **kw)
            if r.status_code == 200: 
                return r
            print(f"  ! {r.status_code} для {url[:90]}")
        except requests.RequestException as e: # помилка мережі
            print(f"  ! помилка {e}")
        if attempt < retries:
            time.sleep(2 * attempt) # з кожною спробою чекаємо довше
    return None


def find_year(text):
    """Знаходить у тексті рік (1000-2099)"""
    m = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", text)
    return m.group(1) if m else ""


def summary(name, counts, st):
    """Друкує підсумок по художнику: ok / dup / small / error та загальну кількість"""
    print(f"{name}: {dict(counts)}; разом {st.n[name]}")


class Store:
    """Сховище: metadata.csv, відсіювання дублікатів і збереження файлів"""

    def __init__(self, out):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        path = out / "metadata.csv"

        # читаємо метадані попередніх запусків, якщо вони є
        rows = []
        if path.exists():
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f)) # кожен рядок стає словником

        # зберігаємо дані про завантажене, щоб не завантажувати повторно
        self.n = Counter(r["artist"] for r in rows) # картин на художника
        self.pages = {r["page_url"] for r in rows} # сторінки, що вже були
        self.sha = {r["sha256"] for r in rows} # точні хеші файлів
        self.phashes = [imagehash.hex_to_hash(r["phash"]) for r in rows if r.get("phash")] # візуальні хеші

        # відкриваємо csv для дописування й додаємо заголовок, якщо файл новий
        new = not path.exists()
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.f, fieldnames=FIELDS)
        if new:
            self.writer.writeheader()

    def save(self, session, delay, name, title, year, page_url, img_url, prefix, retries=3, timeout=40):
        """Качає картинку й зберігає, якщо вона нова"""
        time.sleep(delay) # пауза, щоб не навантажувати сайт
        r = request(session, "GET", img_url, retries, timeout)
        if r is None:
            return "error"

        # перевіряємо, чи файл є зображенням
        try:
            img = Image.open(io.BytesIO(r.content))
            img.load()
        except Exception:
            return "error"

        # занадто малі зображення відкидаємо
        w, h = img.size
        if min(w, h) < MIN_SIDE:
            return "small"

        # перевіряємо, чи картина не є дублікатом
        sha = hashlib.sha256(r.content).hexdigest() # точний хеш файлу
        p = imagehash.phash(img.convert("RGB")) # візуальний хеш
        if sha in self.sha or any(p - q <= PHASH_DIST for q in self.phashes):
            return "dup"
        self.sha.add(sha)
        self.phashes.append(p)

        # визначаємо розширення файлу
        ext = Path(urlparse(img_url).path).suffix.lower()
        ext = ext if ext in (".jpg", ".jpeg", ".png") else ".jpg"

        # формуємо ім'я файлу: префікс, номер і назва латиницею
        slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower()[:50]
        self.n[name] += 1
        fname = f"{prefix}{self.n[name]:03d}_{slug or 'untitled'}{ext}"

        # зберігаємо файл і записуємо метадані в csv
        (self.out / name).mkdir(exist_ok=True)
        (self.out / name / fname).write_bytes(r.content)
        self.writer.writerow(dict(
            artist=name, title=title, year=year, page_url=page_url,
            image_url=img_url, file=f"{name}/{fname}", sha256=sha,
            phash=str(p), width=w, height=h))
        self.f.flush()
        self.pages.add(page_url)
        print(f"  [{self.n[name]}] {title} ({year})")
        return "ok"


def wikiart_works(session, name):
    """Збирає з WikiArt список робіт художника"""
    path = ARTISTS[name][0]
    base = WIKIART + path

    # завантажуємо сторінку зі списком усіх робіт художника
    r = request(session, "GET", base + "/all-works/text-list")
    if r is None:
        return []
    lang, slug = path.split("/")
    works = {}

    # перебираємо посилання на сторінці й залишаємо лише посилання на роботи
    for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
        href = urljoin(base, a["href"]).split("#")[0]
        parts = urlparse(href).path.strip("/").split("/")
        
        if (parts[:2] == [lang, slug] and len(parts) == 3 and parts[2] != "all-works"):
            li = a.find_parent("li")
            year = find_year(li.get_text(" ", strip=True)) if li else ""
            works.setdefault(href, (a.get_text(strip=True), year, href))
    return list(works.values())


def wikiart_image_url(session, page_url):
    """Знаходить на сторінці роботи адресу зображення"""
    r = request(session, "GET", page_url)
    if r is None:
        return None
    soup = BeautifulSoup(r.text, "html.parser")

    # спочатку шукаємо адресу в мета-тезі og:image
    meta = soup.find("meta", property="og:image")
    url = meta.get("content") if meta else None

    # якщо там немає, шукаємо в тегу img з itemprop="image"
    if not url:
        img = soup.find("img", itemprop="image")
        url = img.get("src") if img else None

    # значок сайту картиною не є
    if not url or "favicon" in url:
        return None
    return url


def run_wikiart(args, st, session):
    """Завантажує картини всіх вибраних художників з WikiArt"""
    session.headers.update(WIKIART_UA)
    delay = args.delay or 1.0 # пауза між запитами за замовчуванням

    # обробляємо кожного художника окремо
    for name in args.artists or ARTISTS:
        print(f"\nWikiArt: {name}")
        works = wikiart_works(session, name)
        print(f"знайдено: {len(works)}; уже є в датасеті: {st.n[name]}")
        counts = Counter()

        # для кожної роботи знаходимо зображення й зберігаємо його
        for title, year, page_url in works:
            if page_url in st.pages:
                continue
            time.sleep(delay)
            img_url = wikiart_image_url(session, page_url)
            if img_url:
                result = st.save(session, delay, name, title, year, page_url, img_url, "") # завантажуємо й зберігаємо картину
            else:
                result = "error"
            counts[result] += 1
        summary(name, counts, st)


def api(session, **params):
    """Надсилає запит до API Commons і повторює його, якщо відповідь не JSON."""
    params["format"] = "json"

    # до 4 спроб, бо запит може не вдатися або повернути не JSON
    for attempt in range(1, 5):
        # використовуємо POST, бо довгі назви файлів не вміщаються в URL
        r = request(session, "POST", COMMONS_API, retries=1, data=params)
        if r is not None:
            try:
                return r.json()
            except ValueError:
                print("  ! API повернув не JSON")
        time.sleep(2 * attempt)
    return {}


def members(session, cat, cmtype):
    """Збирає назви файлів (cmtype="file") або підкатегорій ("subcat") категорії Commons"""
    out, cont = [], {}

    # API віддає по 500 елементів за раз, тому запитуємо, доки список не закінчиться
    while True:
        data = api(session, action="query", list="categorymembers", cmtitle=cat, cmtype=cmtype, cmlimit=500, **cont) # запит елементів
        out += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
        if "continue" not in data: # остання сторінка
            return out
        cont = {"cmcontinue": data["continue"]["cmcontinue"]} # токен для продовження
        time.sleep(0.3)


def commons_titles(session, name):
    """Збирає назви файлів-картин з категорії художника та її підкатегорій"""
    todo = [(f"Category:{ARTISTS[name][1]}", DEPTH)] # категорії, які треба обійти
    seen, titles = set(), []

    # по черзі обходимо категорії й збираємо назви файлів
    while todo:
        cat, depth = todo.pop()
        if cat in seen:
            continue
        seen.add(cat)
        titles += members(session, cat, "file")

        # якщо глибина дозволяє, додаємо підкатегорії в чергу
        if depth > 0:
            for sub in members(session, cat, "subcat"):
                todo.append((sub, depth - 1))

    return [t for t in dict.fromkeys(titles)
            if t.lower().endswith((".jpg", ".jpeg", ".png"))
            and not SKIP_RE.search(t)]


def commons_works(session, st, titles):
    """Перебирає файли Commons і вибирає нові картини, які підходять для датасету"""
    # дані про файли запитуємо по 40 за раз (обмеження API)
    for i in range(0, len(titles), 40):
        data = api(session, action="query", titles="|".join(titles[i:i + 40]),
                   prop="imageinfo", iiprop="url|size|mime|extmetadata",
                   iiurlwidth=THUMB_WIDTH, iiextmetadatafilter="DateTimeOriginal")

        # перебираємо отримані файли й пропускаємо непідходящі
        for page in data.get("query", {}).get("pages", {}).values():
            ii = (page.get("imageinfo") or [{}])[0]
            w, h = ii.get("width", 0), ii.get("height", 0)
            page_url = ("https://commons.wikimedia.org/wiki/" + page["title"].replace(" ", "_"))

            # пропускаємо файл, якщо він не jpg/png, уже завантажений, замалий або має дивні пропорції
            if (ii.get("mime") not in ("image/jpeg", "image/png")
                    or page_url in st.pages or min(w, h) < MIN_SIDE
                    or not 0.2 < w / max(h, 1) < 5):
                continue

            # рік беремо з метаданих файлу, якщо вони є
            meta = ii.get("extmetadata") or {}
            date = (meta.get("DateTimeOriginal") or {}).get("value", "")
            yield (re.sub(r"\.\w+$", "", page["title"][5:]), find_year(date), page_url, ii.get("thumburl") or ii["url"])


def run_commons(args, st, session):
    """Докачує картини з Commons для художників, у яких там є категорія"""
    session.headers.update(COMMONS_UA)
    delay = args.delay or 1.5

    for name in args.artists or COMMONS_DEFAULT:
        if not ARTISTS[name][1]:
            continue
        print(f"\nCommons: {name}")
        titles = commons_titles(session, name)
        print(f"знайдено: {len(titles)}; уже є в датасеті: {st.n[name]}")
        counts = Counter()

        # перебираємо нові картини й зберігаємо їх (префікс "c" у назві файлу)
        for title, year, page_url, img_url in commons_works(session, st, titles):
            result = st.save(session, delay, name, title, year, page_url, img_url, "c", retries=1, timeout=60)
            counts[result] += 1
        summary(name, counts, st)


def main():
    """Читає аргументи й послідовно запускає WikiArt та Commons"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--artists", nargs="*", choices=list(ARTISTS))
    ap.add_argument("--delay", type=float)
    args = ap.parse_args()

    st = Store(Path(args.out))
    session = requests.Session()
    run_wikiart(args, st, session) # спочатку WikiArt
    run_commons(args, st, session) # потім Commons докачує
    st.f.close()
    print(f"\nготово. метадані: {Path(args.out) / 'metadata.csv'}")


if __name__ == "__main__":
    sys.exit(main())
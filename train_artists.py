"""
Запуск:
- навчання моделі на 10 найпопулярніших художниках
    py -3.11 train_artists.py --top top10
- навчання моделі на 25 найпопулярніших художниках
    py -3.11 train_artists.py --top top25
- навчання моделі на всіх художниках зі списку
    py -3.11 train_artists.py --top all
"""

import argparse, json, os, random, shutil, time, torch
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow.ipc as ipc
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import EfficientNet_B3_Weights

os.environ["TEMP"] = os.environ["TMP"] = "D:/wikiart/tmp"


parser = argparse.ArgumentParser()
parser.add_argument("--top", choices=["top10", "top25", "all"], default="top10")
args = parser.parse_args()
TOP_KEY = args.top


TOP_JSON = "./dataset_preparation/top_artists.json"
ALL_JSON = "./dataset_preparation/all_artists.json"
ARROW_DIR = Path("D:/wikiart/dataset")
CACHE_DIR = Path(f"D:/wikiart/{TOP_KEY}_cache")
SAVE_DIR = Path(f"D:/wikiart/checkpoints_{TOP_KEY}")
EXPORT_DIR = Path(__file__).parent / "model" / TOP_KEY

for d in (CACHE_DIR, SAVE_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

META_PATH = CACHE_DIR / "meta.json" # шляхи і мітки закешованих зображень
MODEL_PATH = SAVE_DIR / "best_artist_model.pt" # найкраща модель за val accuracy
RESUME_PATH = SAVE_DIR / "resume.json" # стан навчання для продовження після перерви


BATCH_SIZE = 16
IMG_SIZE = 300
TEST_SPLIT = 0.20
VAL_FROM_TRAIN = 0.10 # частка val, яку беремо від train: 10% від train ≈ 8% від усіх зображень
PATIENCE = 5 # скільки епох без покращення val acc до early stop
SEED = 42

# середнє і std ImageNet, на яких навчалась EfficientNet
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# налаштування двох етапів навчання
STAGES = [
    {
        "epochs": 20, "augment": "normal", "mode": "two_lr",
        "lr_backbone": 1e-5, "lr_head": 1e-4,
        "label_smooth": 0.0, "mixup_alpha": 0.0,
    },
    {
        "epochs": 30, "augment": "strong", "mode": "single_lr",
        "lr": 3e-5, "label_smooth": 0.1, "mixup_alpha": 0.3,
    },
]


def set_seed(seed):
    """Фіксує всі генератори випадкових чисел для відтворюваності"""
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_json(path):
    """Зчитує JSON-файл і повертає його вміст"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    """Записує дані у JSON-файл"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)

def read_arrow(path):
    """Читає .arrow файл (формат IPC file або stream)"""
    with open(path, "rb") as f:
        try:
            return ipc.open_file(f).read_all()
        except Exception:
            f.seek(0)
            return ipc.open_stream(f).read_all()

def format_lr(optimizer):
    """Повертає рядок з поточним lr (двома, якщо є backbone і head) для логу"""
    lrs = [pg["lr"] for pg in optimizer.param_groups]
    return f"lr=[{lrs[0]:.2e}, {lrs[1]:.2e}]" if len(lrs) == 2 else f"lr={lrs[0]:.2e}"


set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pin_memory = device.type == "cuda"
print(f"mode: {TOP_KEY}, device: {device}")


def load_entries(top_key):
    """Повертає список художників для режиму top_key та папку Kaggle-кешу"""
    # режим all: беремо повний список художників
    if top_key == "all":
        raw = load_json(ALL_JSON)
        return raw["artists"], Path(raw["kaggle_cache_dir"])

    # режими top10 / top25: беремо відповідний список з top_artists.json
    raw = load_json(TOP_JSON)
    try:
        kaggle_cache_dir = Path(load_json(ALL_JSON)["kaggle_cache_dir"])
    except Exception:
        kaggle_cache_dir = Path("D:/wikiart/kaggle_cache")
    return raw[top_key], kaggle_cache_dir

def dedup_entries(entries):
    """Прибирає дублікати по slug, зберігаючи перший запис"""
    seen, result = set(), []
    # додаємо запис, лише якщо такого slug ще не було
    for e in entries:
        if e["slug"] not in seen:
            seen.add(e["slug"]); result.append(e)
    return result

def build_slug_dirs(kaggle_cache_dir, known_slugs):
    """Знаходить у Kaggle-кеші папки художників (назва папки = slug)"""
    mapping = defaultdict(list)
    if kaggle_cache_dir.exists():
        for d in kaggle_cache_dir.iterdir():
            if d.is_dir() and d.name in known_slugs:
                mapping[d.name].append(d)
    return mapping


# завантажуємо художників для обраного режиму і прибираємо дублікат
entries, kaggle_cache_dir = load_entries(TOP_KEY)
entries = dedup_entries(entries)

artist_slugs = [e["slug"] for e in entries] # місце в списку стає номером класу
slug_to_source = {e["slug"]: e["source"] for e in entries}
slug_to_index = {e["slug"]: e["index"] for e in entries} # номер у .arrow за slug
slug_to_class = {slug: i for i, slug in enumerate(artist_slugs)}
class_to_slug = {i: slug for i, slug in enumerate(artist_slugs)}

# групи художників за джерелом картин
wikiart_entries = [e for e in entries if e["source"] == "wikiart" and e["index"] != -1] # картини з WikiArt
kaggle_replace_entries = [e for e in entries if e["source"] == "kaggle" and e["index"] != -1] # є в WikiArt, але беремо з Kaggle
kaggle_only_entries = [e for e in entries if e["index"] == -1] # є тільки в Kaggle

wikiart_slug_set = {e["slug"] for e in wikiart_entries}
kaggle_replace_slug_set = {e["slug"] for e in kaggle_replace_entries}
kaggle_only_slug_set = {e["slug"] for e in kaggle_only_entries}

allowed_indices = {e["index"] for e in wikiart_entries} # чиї картини читати з .arrow
idx_to_class = {e["index"]: slug_to_class[e["slug"]] for e in wikiart_entries} # клас за номером у .arrow

NUM_CLASSES = len(artist_slugs)
seen_slugs = {e["slug"] for e in entries}
kaggle_slug_to_dirs = build_slug_dirs(kaggle_cache_dir, seen_slugs)

# коротка статистика по даних
print(f"classes: {NUM_CLASSES}")
print(f"wikiart (arrow): {len(wikiart_slug_set)}")
print(f"kaggle (replace): {len(kaggle_replace_slug_set)}")
print(f"kaggle (only): {len(kaggle_only_slug_set)}")
print(f"kaggle cache: {kaggle_cache_dir}")


def check_missing_classes(labels, num_classes, class_to_slug):
    """Знаходить класи без картин"""
    counts = Counter(labels)
    return [class_to_slug[l] for l in range(num_classes) if counts.get(l, 0) == 0]

def cache_arrow_images(arrow_dir, allowed_indices, idx_to_class, cache_dir, all_images, all_labels):
    """Зберігає потрібні картини з .arrow у кеш"""
    arrow_files = sorted(arrow_dir.glob("data-*.arrow"))
    start = time.time()
    for file_i, path in enumerate(arrow_files, 1):
        table = read_arrow(path)
        artists = table.column("artist").to_pylist() # номер художника для кожного рядка таблиці
        images = table.column("image")

        # зберігаємо лише картини потрібних художників
        for row_i, artist_idx in enumerate(artists):
            if artist_idx not in allowed_indices:
                continue
            img_obj = images[row_i].as_py()
            img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else img_obj
            if not img_bytes:
                continue
            img_path = cache_dir / f"{len(all_images):06d}.jpg"
            if not img_path.exists():
                img_path.write_bytes(img_bytes)
            all_images.append(str(img_path))
            all_labels.append(idx_to_class[artist_idx])
        del table
        print(f"arrow {file_i}/{len(arrow_files)}  imgs={len(all_images):,}  {(time.time()-start)/60:.1f}m")

def cache_kaggle_images(target_slugs, slug_to_class, kaggle_slug_to_dirs, cache_dir, all_images, all_labels):
    """Копіює картини з Kaggle у кеш"""
    added = 0
    # копіюємо картини з їхніх Kaggle-папок
    for slug in target_slugs:
        if slug not in slug_to_class:
            continue
        label = slug_to_class[slug]
        dirs = kaggle_slug_to_dirs.get(slug, [])
        if not dirs:
            print(f"  ! Kaggle dirs not found: {slug}"); continue
        for d in dirs:
            for img_path in d.iterdir():
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                dest = cache_dir / f"{len(all_images):06d}.jpg"
                try:
                    Image.open(img_path).convert("RGB").save(dest, "JPEG", quality=95)
                    all_images.append(str(dest)); all_labels.append(label); added += 1
                except Exception:
                    pass
    return added


# якщо кеш є, завантажуємо його, інакше створюємо
if META_PATH.exists():
    meta = load_json(META_PATH)
    all_images, all_labels = meta["paths"], meta["labels"]
    print(f"cache loaded: {len(all_images):,}")
    # перевіряємо, що в кеші є всі класи
    missing = check_missing_classes(all_labels, NUM_CLASSES, class_to_slug)
    if missing:
        print(f"missing classes: {missing}\ndelete {CACHE_DIR} and restart"); exit(1)
else:
    all_images, all_labels = [], []
    # спочатку зображення з WikiArt, потім з Kaggle
    cache_arrow_images(ARROW_DIR, allowed_indices, idx_to_class, CACHE_DIR, all_images, all_labels)
    kaggle_added = cache_kaggle_images(
        kaggle_replace_slug_set | kaggle_only_slug_set,
        slug_to_class, kaggle_slug_to_dirs, CACHE_DIR, all_images, all_labels,
    )
    print(f"kaggle added: {kaggle_added:,}")
    save_json(META_PATH, {"paths": all_images, "labels": all_labels})
    print(f"total cached: {len(all_images):,}")
    # перевіряємо, що після побудови кешу немає порожніх класів
    missing = check_missing_classes(all_labels, NUM_CLASSES, class_to_slug)
    if missing:
        print(f"WARNING: missing classes after cache build: {missing}\nВидаліть cache і перевірте джерела даних."); exit(1)


# 72% train / 8% val / 20% test 
# test - повністю ізольований, модель його не бачить під час навчання
# val - 10% від train (8% від всього), потрібен для зупинки навчання
# train - для самого навчання

def split_indices(all_labels, num_classes, test_split, val_from_train):
    """Ділить картини на train, val і test окремо для кожного класу"""
    buckets = defaultdict(list)
    for i, label in enumerate(all_labels):
        buckets[label].append(i)
    train_idx, val_idx, test_idx = [], [], []
    
    # кожен клас ділимо окремо, щоб усі класи були в кожній вибірці
    for label in range(num_classes):
        items = buckets[label]; random.shuffle(items)
        n_test = max(1, int(len(items) * test_split)) # хоча б одна картина в test
        pool = items[n_test:]
        n_val = max(1, int(len(pool) * val_from_train)) # хоча б одна картина у val
        val_idx.extend(pool[:n_val]); train_idx.extend(pool[n_val:]); test_idx.extend(items[:n_test])
    return train_idx, val_idx, test_idx


train_idx, val_idx, test_idx = split_indices(all_labels, NUM_CLASSES, TEST_SPLIT, VAL_FROM_TRAIN)

# списки шляхів і міток для кожної вибірки
train_images = [all_images[i] for i in train_idx]
train_labels = [all_labels[i] for i in train_idx]
val_images = [all_images[i] for i in val_idx]
val_labels = [all_labels[i] for i in val_idx]
test_images = [all_images[i] for i in test_idx]
test_labels = [all_labels[i] for i in test_idx]

total = len(all_images)
print(f"train: {len(train_idx):,}  ({len(train_idx)/total:.0%})")
print(f"val: {len(val_idx):,}  ({len(val_idx)/total:.0%})")
print(f"test: {len(test_idx):,}  ({len(test_idx)/total:.0%})")


# легка аугментація (етап 1)
normal_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(), # віддзеркалення по горизонталі
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # зміна кольору
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# сильна аугментація (етап 2)
strong_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 48, IMG_SIZE + 48)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1), # рідке вертикальне віддзеркалення
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    transforms.RandomRotation(20),
    transforms.RandAugment(num_ops=2, magnitude=9), # 2 випадкові операції аугментації
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)), # випадково стирає ділянку зображення
])

# для val і test без аугментації
test_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class ArtDataset(Dataset):
    """Читає картини з диска"""

    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


val_loader = DataLoader(
    ArtDataset(val_images, val_labels, test_tf),
    batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin_memory,
)
test_loader = DataLoader(
    ArtDataset(test_images, test_labels, test_tf),
    batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin_memory,
)


model = models.efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1) # EfficientNet-B3 з вагами ImageNet
# замінюємо останній шар на новий
model.classifier = nn.Sequential(nn.Dropout(p=0.3, inplace=True), nn.Linear(model.classifier[1].in_features, NUM_CLASSES),)
model = model.to(device)


# чим менше картин у класу, тим більша його вага
counts = Counter(all_labels)
class_weights = 1.0 / torch.tensor([counts[i] for i in range(NUM_CLASSES)], dtype=torch.float)
class_weights = class_weights / class_weights.sum() * NUM_CLASSES


def load_resume(resume_path, model_path, model, device):
    """Відновлює модель і стан навчання, якщо вони збережені"""
    resume = {"stage": 0, "epoch": 0, "best_acc": 0.0, "patience": 0} # початковий стан
    if resume_path.exists() and model_path.exists():
        resume = load_json(resume_path)
        resume.setdefault("best_acc", 0.0)
        model.load_state_dict(torch.load(model_path, map_location=device)["model_state"]) # відновлюємо ваги
        print(f"resume: stage {resume['stage']+1} epoch {resume['epoch']} "
              f"best_val_acc {resume['best_acc']:.4f}")
    return resume

resume = load_resume(RESUME_PATH, MODEL_PATH, model, device)
best_acc = resume["best_acc"]
patience = resume["patience"]


def mixup_batch(imgs, labels, alpha, num_classes):
    """Змішує пари зображень і повертає mixed imgs та soft labels"""
    lam = np.random.beta(alpha, alpha) # коефіцієнт змішування
    idx = torch.randperm(imgs.size(0)) # випадковий порядок для пар
    mixed = lam * imgs + (1 - lam) * imgs[idx]
    y_a = torch.zeros(imgs.size(0), num_classes, device=imgs.device).scatter_(1, labels.unsqueeze(1), 1)
    y_b = torch.zeros(imgs.size(0), num_classes, device=imgs.device).scatter_(1, labels[idx].unsqueeze(1), 1)
    return mixed, lam * y_a + (1 - lam) * y_b

def mixup_loss(criterion, outputs, soft_labels):
    """Втрата для м'яких міток"""
    log_probs = torch.nn.functional.log_softmax(outputs, dim=1)
    return -(soft_labels * log_probs).sum(dim=1).mean()


def run_epoch(loader, train=True, mixup_alpha=0.0):
    """Проходить одну епоху, повертає втрату і точність"""
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with (torch.enable_grad() if train else torch.no_grad()):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
                if mixup_alpha > 0.0:
                    # навчання на змішаних картинах
                    mixed, soft = mixup_batch(imgs, labels, mixup_alpha, NUM_CLASSES)
                    out = model(mixed)
                    loss = mixup_loss(criterion, out, soft)
                    # точність рахуємо на звичайних картинах
                    with torch.no_grad():
                        correct += (model(imgs).argmax(1) == labels).sum().item()
                else:
                    # звичайне навчання
                    out = model(imgs)
                    loss = criterion(out, labels)
                    correct += (out.argmax(1) == labels).sum().item()
                loss.backward(); optimizer.step()
            else:
                # оцінка без оновлення ваг
                out = model(imgs)
                loss = criterion(out, labels)
                correct += (out.argmax(1) == labels).sum().item()
            total_loss += loss.item(); total += labels.size(0)
    return total_loss / len(loader), correct / total

def build_optimizer(stage, model):
    """Створює AdamW оптимізатор з одним або двома lr"""
    if stage["mode"] == "two_lr":
        # окремий lr для основи моделі і для нового шару
        return torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": stage["lr_backbone"]},
            {"params": model.classifier.parameters(), "lr": stage["lr_head"]},
        ], weight_decay=1e-4)
    return torch.optim.AdamW(model.parameters(), lr=stage["lr"], weight_decay=1e-4)

def save_checkpoint(model_path, model, artist_slugs, slug_to_class, slug_to_source, top_key, num_classes, val_acc):
    """Зберігає найкращу модель і дані про неї"""
    torch.save({
        "model_state": model.state_dict(),
        "artist_slugs": artist_slugs,
        "slug_to_class": slug_to_class,
        "slug_to_source": slug_to_source,
        "top_key": top_key,
        "num_classes": num_classes,
        "val_acc": val_acc,
    }, model_path)


for stage_i, stage in enumerate(STAGES):
    # пропускаємо етапи, які вже пройдені
    if stage_i < resume["stage"]:
        continue

    # на новому етапі починаємо рахунок заново, бо через сильну аугментацію точність спочатку нижча
    if stage_i > resume["stage"]:
        best_acc = 0.0; patience = 0

    done_epochs = resume["epoch"] if stage_i == resume["stage"] else 0
    remaining = stage["epochs"] - done_epochs
    if remaining <= 0:
        continue

    # аугментація залежить від етапу, дані перемішуються
    train_loader = DataLoader(
        ArtDataset(train_images, train_labels, normal_tf if stage["augment"] == "normal" else strong_tf),
        batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin_memory,)

    # функція втрат: з вагами класів і згладжуванням міток
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=stage["label_smooth"],)
    optimizer = build_optimizer(stage, model)
    # косинусний scheduler: плавно знижує lr протягом етапу
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR( optimizer, T_max=stage["epochs"], eta_min=1e-8,)
    
    # доганяємо scheduler до поточної епохи
    for _ in range(done_epochs):
        scheduler.step()

    use_mixup = stage.get("mixup_alpha", 0.0)
    lr_str = (f"backbone={stage['lr_backbone']:.0e}, head={stage['lr_head']:.0e}" if stage["mode"] == "two_lr" else f"{stage['lr']:.0e}")

    print(f"\nstage: {stage_i + 1}")
    print(f"epochs: {stage['epochs']} | done: {done_epochs} | left: {remaining}")
    print(f"lr: {lr_str} | smoothing: {stage['label_smooth']} | augment: {stage['augment']} | mixup: {use_mixup}")

    # навчання, перевірка на val, збереження найкращої моделі
    for epoch in range(done_epochs + 1, stage["epochs"] + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(train_loader, train=True, mixup_alpha=use_mixup)
        vl_loss, vl_acc = run_epoch(val_loader, train=False, mixup_alpha=0.0)
        scheduler.step()

        print(f"[{stage_i+1}-{epoch:02d}/{stage['epochs']}] "
              f"train {tr_loss:.4f}/{tr_acc:.1%}  "
              f"val {vl_loss:.4f}/{vl_acc:.1%}  "
              f"{format_lr(optimizer)}  {time.time()-start:.0f}s")

        if vl_acc > best_acc:
            # стало краще, зберігаємо модель
            best_acc = vl_acc; patience = 0
            save_checkpoint(MODEL_PATH, model, artist_slugs, slug_to_class, slug_to_source, TOP_KEY, NUM_CLASSES, vl_acc)
            print(f"  saved val_acc={vl_acc:.1%}")
        else:
            patience += 1
            if patience >= PATIENCE:
                # повертаємо найкращі ваги і переходимо до наступного етапу
                print("early stop")
                model.load_state_dict(torch.load(MODEL_PATH, map_location=device)["model_state"])
                save_json(RESUME_PATH, {"stage": stage_i + 1, "epoch": 0, "best_acc": best_acc, "patience": 0})
                patience = 0
                break

        save_json(RESUME_PATH, {"stage": stage_i, "epoch": epoch, "best_acc": best_acc, "patience": patience})


print(f"\nфінальна оцінка на тесті")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device)["model_state"])
test_loss, test_acc = run_epoch(test_loader, train=False)
print(f"test loss={test_loss:.4f}  acc={test_acc:.4f}")
print(f"model: {MODEL_PATH}")

export_path = EXPORT_DIR / "best_artist_model.pt"
shutil.copy2(MODEL_PATH, export_path)
print(f"exported: {export_path}")
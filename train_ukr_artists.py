"""
Запуск:
- навчання моделі (наприклад, dinov2_b)
    py -3.11 train_ukr_artists.py --arch dinov2_b
- таблиця порівняння навчених моделей
    py -3.11 train_ukr_artists.py --table 
- збереження моделі dinov2_b у папку model/ukr для evaluate_artists.py
    py -3.11 train_ukr_artists.py --export dinov2_b 
"""

import argparse, json, random, shutil, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import (ConvNeXt_Tiny_Weights, EfficientNet_B3_Weights, EfficientNet_V2_S_Weights)

# доступні моделі (--arch): назва, розмір входу, множник lr для backbone
ARCHS = {
    "effnet_b3":     ("EfficientNet-B3",    300, 1.0),
    "convnext_tiny": ("ConvNeXt-Tiny",      288, 1.0),
    "effnet_v2_s":   ("EfficientNet-V2-S",  300, 1.0),
    "dinov2_s":      ("DINOv2 ViT-S/14",    252, 1.0),
    "dinov2_b":      ("DINOv2 ViT-B/14",    252, 0.5),
    "clip_b16":      ("CLIP ViT-B/16",      224, 0.3),
}

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="D:/wikiart/ukrartists")
parser.add_argument("--arch", default="effnet_b3", choices=list(ARCHS))
parser.add_argument("--table", action="store_true")
parser.add_argument("--export", choices=list(ARCHS), metavar="ARCH")
args = parser.parse_args()

ARCH = args.arch
NAME, IMG_SIZE, BACKBONE_LR_SCALE = ARCHS[ARCH]
DATA_DIR = Path(args.data)
SAVE_DIR = Path("D:/wikiart/checkpoints_ukr")
SAVE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = SAVE_DIR / f"best_artist_model_{ARCH}.pt"
RESULT_PATH = SAVE_DIR / f"results_{ARCH}.json"
EXPORT_PATH = Path(__file__).resolve().parent / "model" / "ukr" / "best_artist_model.pt"


# режим --export: копіює навчену модель у папку
if args.export:
    src = SAVE_DIR / f"best_artist_model_{args.export}.pt"
    if not src.exists():
        raise SystemExit(f"немає файлу {src}: спершу навчіть модель --arch {args.export}")
    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, EXPORT_PATH)
    print(f"експортовано: {src} -> {EXPORT_PATH}")
    raise SystemExit


def print_table():
    """Виводить таблицю порівняння всіх навчених моделей, щоб було видно, чому обрана саме ця"""
    res = {}
    # читає файли з результатами тих моделей, які вже навчені
    for a in ARCHS:
        path = SAVE_DIR / f"results_{a}.json"
        if path.exists():
            res[a] = json.loads(path.read_text(encoding="utf-8"))
    if not res: # жодної навченої моделі
        print(f"немає results_*.json у {SAVE_DIR}: спершу навчіть моделі")
        return
    missing = [a for a in ARCHS if a not in res] # моделі, для яких ще немає результатів
    if missing:
        print("ще не навчені:", ", ".join(missing))

    for r in res.values():
        r["accs"] = {s: h / c for s, (h, c) in r["per_class"].items()} # точність кожного художника
        r["mean_c"] = np.mean(list(r["accs"].values())) # середня точність по класах
        r["worst"] = min(r["accs"], key=r["accs"].get) # художник з найнижчою точністю
        r["min_c"] = r["accs"][r["worst"]] # точність для цього художника
    order = sorted(res, key=lambda a: (-res[a]["mean_c"], res[a]["test_loss"]))

    print("\nпорівняння моделей на тесті (за середньою точністю по класах):")
    print(f"{'Модель':<18}{'Парам.':>8}{'Val':>8}{'Test acc':>10}{'Test loss':>10}"
          f"{'Сер.клас':>10}")
    for a in order:
        r = res[a]
        print(f"{ARCHS[a][0]:<18}{r['params_m']:>7.1f}M{r['val_acc']:>8.1%}"
              f"{r['test_acc']:>10.1%}{r['test_loss']:>10.3f}{r['mean_c']:>10.1%}")

    print("\nточність по художниках на тесті:")
    print(f"{'':<16}" + "".join(f"{a:>14}" for a in order))
    for s, (_, n) in res[order[0]]["per_class"].items():
        print(f"{s:<13}{n:>3}" + "".join(f"{res[a]['accs'][s]:>14.0%}" for a in order))


# режим --table: виводить таблицю порівняння моделей
if args.table: 
    print_table()
    raise SystemExit


BATCH_SIZE = 16  # зображень в одному батчі
TEST_SPLIT = 0.15
VAL_SPLIT = 0.15
PATIENCE = 5 # скільки епох без покращення val до зупинки
SEED = 42

# нормалізація: ImageNet для всіх, окрема для CLIP
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
if ARCH == "clip_b16":
    MEAN = [0.48145466, 0.4578275, 0.40821073]
    STD = [0.26862954, 0.26130258, 0.27577711]

# налаштування двох етапів навчання
STAGES = [
    {"epochs": 20, "augment": "normal", "mode": "two_lr",
     "lr_backbone": 1e-5, "lr_head": 1e-4, "label_smooth": 0.0, "mixup_alpha": 0.0},
    {"epochs": 30, "augment": "strong", "mode": "single_lr",
     "lr": 3e-5, "label_smooth": 0.1, "mixup_alpha": 0.3},
]

# фіксуємо випадковість, щоб розбиття й навчання відтворювались
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pin_memory = device.type == "cuda"
print(f"device: {device}")

# назви художників = назви підпапок датасету
artist_slugs = sorted(d.name for d in DATA_DIR.iterdir() if d.is_dir())
slug_to_class = {slug: i for i, slug in enumerate(artist_slugs)}
NUM_CLASSES = len(artist_slugs) # кількість художників

all_images, all_labels = [], []
for slug in artist_slugs:
    for path in sorted((DATA_DIR / slug).iterdir()):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}: # пропускаємо сторонні файли
            all_images.append(str(path))
            all_labels.append(slug_to_class[slug])

print(f"classes: {NUM_CLASSES}, images: {len(all_images):,}")
counts = Counter(all_labels)

# виводимо кількість картин по художниках
for i, slug in enumerate(artist_slugs):
    print(f"  {slug}: {counts[i]}")


def split_indices(labels, num_classes, test_split, val_split):
    """Ділить картини на train, val і test окремо для кожного художника, тому всі художники є в усіх трьох вибірках. Повертає три списки індексів"""
    buckets = defaultdict(list)
    for i, label in enumerate(labels):
        buckets[label].append(i)

    train_idx, val_idx, test_idx = [], [], []

    # ділимо кожен клас окремо, щоб пропорції зберігались
    for label in range(num_classes):
        items = buckets[label]
        random.shuffle(items)
        n_test = max(1, int(len(items) * test_split))
        n_val = max(1, int(len(items) * val_split))
        test_idx += items[:n_test]
        val_idx += items[n_test:n_test + n_val]
        train_idx += items[n_test + n_val:]
    return train_idx, val_idx, test_idx


train_idx, val_idx, test_idx = split_indices(all_labels, NUM_CLASSES, TEST_SPLIT, VAL_SPLIT)
pick = lambda idx: ([all_images[i] for i in idx], [all_labels[i] for i in idx])
(train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = (pick(train_idx), pick(val_idx), pick(test_idx))

# виводимо розмір кожної вибірки та її частку
for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
    print(f"{name}: {len(idx):,} ({len(idx) / len(all_images):.0%})")


# етап 1: слабка аугментація
normal_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE), # випадкова вирізка потрібного розміру
    transforms.RandomHorizontalFlip(), # випадкове віддзеркалення
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # легка зміна яскравості, контрасту, насиченості
    transforms.RandomRotation(15), # поворот до 15 градусів
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
# етап 2: сильна аугментація
strong_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE + 48, IMG_SIZE + 48)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(), 
    transforms.RandomVerticalFlip(p=0.1), # рідке вертикальне віддзеркалення
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05), # сильніша зміна кольорів, ще й відтінку
    transforms.RandomRotation(20),
    transforms.RandAugment(num_ops=2, magnitude=9), # до кожної картини застосовує 2 випадкові зміни
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)), # випадково закриває ділянку картини
])
# val і test: лише зміна розміру, без аугментації
test_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class ArtDataset(Dataset):
    """Набір картин для навчання: за номером завантажує зображення з диску і повертає його разом із міткою художника"""

    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def make_loader(paths, labels, transform, shuffle=False):
    """Створює завантажувач, який віддає картини батчами з потрібними перетвореннями"""
    return DataLoader(ArtDataset(paths, labels, transform), batch_size=BATCH_SIZE, shuffle=shuffle, pin_memory=pin_memory)


# val і test: без аугментації та перемішування
val_loader = make_loader(val_images, val_labels, test_tf)
test_loader = make_loader(test_images, test_labels, test_tf)


class DinoClassifier(nn.Module):
    """Класифікатор художників на основі DINOv2 (ViT-S/14 або ViT-B/14): ознаки зображення + лінійний шар"""

    def __init__(self, num_classes, hub_name):
        super().__init__()
        self.features = torch.hub.load("facebookresearch/dinov2", hub_name) # завантажуємо DINOv2 з попередньо навченими вагами
        self.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(self.features.embed_dim, num_classes)) # шар, який за ознаками зображення вибирає художника

    def forward(self, x):
        return self.classifier(self.features(x))


class ClipClassifier(nn.Module):
    """Класифікатор художників на основі CLIP ViT-B/16: ознаки зображення + лінійний шар"""

    def __init__(self, num_classes):
        super().__init__()
        import open_clip
        clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", force_quick_gelu=True)  # ваги навчені з QuickGELU
        self.features = clip_model.visual
        self.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(self.features.output_dim, num_classes)) # шар, який за ознаками зображення вибирає художника

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch, num_classes):
    """Створює модель за ключем з ARCHS (з попередньо навченими вагами) і підлаштовує її під num_classes художників"""
    if arch in ("effnet_b3", "effnet_v2_s"):
        if arch == "effnet_b3":
            m = models.efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
        else:
            m = models.efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(m.classifier[1].in_features, num_classes))
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)  # міняємо лише Linear
    elif arch == "dinov2_s":
        m = DinoClassifier(num_classes, "dinov2_vits14")
    elif arch == "dinov2_b":
        m = DinoClassifier(num_classes, "dinov2_vitb14")
    else:  # clip_b16
        m = ClipClassifier(num_classes)
    return m


model = build_model(ARCH, NUM_CLASSES).to(device)
params_m = sum(p.numel() for p in model.parameters()) / 1e6
print(f"arch: {ARCH}, img: {IMG_SIZE}, params: {params_m:.1f}M")

# вага класу обернена до кількості його картин у train: у художників із малою кількістю картин вага більша, щоб вирівняти дисбаланс
train_counts = Counter(train_labels)
class_weights = 1.0 / torch.tensor([train_counts[i] for i in range(NUM_CLASSES)], dtype=torch.float)
class_weights = class_weights / class_weights.sum() * NUM_CLASSES


def mixup_batch(imgs, labels, alpha, num_classes):
    """Змішує зображення батчу попарно та повертає їх разом із відповідно змішаними мітками"""
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0)) # випадкові пари всередині батчу
    mixed = lam * imgs + (1 - lam) * imgs[idx] # змішуємо зображення з їхніми парами
    y = F.one_hot(labels, num_classes).float() # мітки у вигляді векторів
    return mixed, lam * y + (1 - lam) * y[idx]


def run_epoch(loader, criterion, optimizer=None, mixup_alpha=0.0):
    """Одна епоха на train (з optimizer) або перевірка на val/test (без нього); повертає (loss, accuracy)"""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train): # градієнти потрібні лише під час навчання
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if train and mixup_alpha > 0.0: 
                optimizer.zero_grad()
                mixed, soft = mixup_batch(imgs, labels, mixup_alpha, NUM_CLASSES)
                loss = -(soft * F.log_softmax(model(mixed), dim=1)).sum(dim=1).mean()
                with torch.no_grad():
                    correct += (model(imgs).argmax(1) == labels).sum().item()
                loss.backward(); optimizer.step() # обчислюємо градієнти й оновлюємо ваги
            else:
                if train:
                    optimizer.zero_grad()
                out = model(imgs) # передбачення моделі
                loss = criterion(out, labels)
                correct += (out.argmax(1) == labels).sum().item()
                if train:
                    loss.backward(); optimizer.step()

            total_loss += loss.item(); total += labels.size(0)
    return total_loss / len(loader), correct / total


def build_optimizer(stage):
    """Створює AdamW оптимізатор відповідно до конфігурації етапу"""
    if stage["mode"] == "two_lr": # етап 1: різні lr для backbone і голови
        lr_backbone, lr_head = stage["lr_backbone"], stage["lr_head"]
    else: # етап 2: один lr для всього
        lr_backbone = lr_head = stage["lr"]
    return torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": lr_backbone * BACKBONE_LR_SCALE},
        {"params": model.classifier.parameters(), "lr": lr_head},
    ], weight_decay=1e-4)


def save_checkpoint(val_acc):
    """Зберігає ваги найкращої моделі разом з метаданими про класи"""
    torch.save({
        "model_state": model.state_dict(), # самі ваги
        "artist_slugs": artist_slugs, # назви класів у порядку міток
        "slug_to_class": slug_to_class,
        "slug_to_source": {slug: "ukr" for slug in artist_slugs},
        "top_key": "ukr",
        "num_classes": NUM_CLASSES,
        "val_acc": val_acc,
        "arch": ARCH,
        "img_size": IMG_SIZE,
        "mean": MEAN,
        "std": STD,
    }, MODEL_PATH)


start_time, epochs_run = time.time(), 0

# проходить обидва етапи навчання: на кожному своя аугментація, lr і регуляризація
for stage_i, stage in enumerate(STAGES):
    best_loss, patience = float("inf"), 0

    # train із слабкою (етап 1) або сильною (етап 2) аугментацією
    train_loader = make_loader(train_images, train_labels, normal_tf if stage["augment"] == "normal" else strong_tf, shuffle=True) 

    # loss: ваги класів вирівнюють дисбаланс, smoothing м'якшує мітки
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=stage["label_smooth"]) 
    optimizer = build_optimizer(stage)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage["epochs"], eta_min=1e-8)
    print(f"\nstage {stage_i + 1}: epochs={stage['epochs']} augment={stage['augment']} "
          f"smoothing={stage['label_smooth']} mixup={stage['mixup_alpha']}")

    # навчає модель епоха за епохою: вчить на train, перевіряє на val, зберігає найкращі ваги
    for epoch in range(1, stage["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(train_loader, criterion, optimizer, stage["mixup_alpha"]) # прохід по train, ваги оновлюються
        vl_loss, vl_acc = run_epoch(val_loader, criterion) # прохід по val без оновлення ваг
        scheduler.step()
        epochs_run += 1
        print(f"[{stage_i + 1}-{epoch:02d}/{stage['epochs']}] "
              f"train {tr_loss:.4f}/{tr_acc:.1%}  val {vl_loss:.4f}/{vl_acc:.1%}  "
              f"{time.time() - t0:.0f}s")

        # найкращою вважаємо епоху з найменшим val loss
        if vl_loss < best_loss:
            best_loss, patience = vl_loss, 0
            save_checkpoint(vl_acc)
            print(f"  saved val_loss={vl_loss:.4f} (acc={vl_acc:.1%})")
        else:
            patience += 1
            if patience >= PATIENCE:  # повертаємось до найкращих ваг і йдемо далі
                print("early stop")
                model.load_state_dict(torch.load(MODEL_PATH, map_location=device)["model_state"])
                break
minutes = (time.time() - start_time) / 60


def per_class_hits(loader):
    """Скільки картин кожного художника вгадано: {slug: [вгадано, всього]}"""
    model.eval()
    hits = {slug: [0, 0] for slug in artist_slugs}
    with torch.no_grad():
        for imgs, labels in loader:
            pred = model(imgs.to(device)).argmax(1).cpu()
            # порівнюємо передбачення зі справжніми мітками по одній картині
            for y, p in zip(labels.tolist(), pred.tolist()):
                hits[artist_slugs[y]][0] += int(y == p)
                hits[artist_slugs[y]][1] += 1
    return hits


print("\nфінальна оцінка на тесті")
ckpt = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(ckpt["model_state"])
test_loss, test_acc = run_epoch(test_loader, nn.CrossEntropyLoss())
print(f"test loss={test_loss:.4f}  acc={test_acc:.4f}")

print("\nточність по художниках (від найгіршого):")
hits = per_class_hits(test_loader)

# виводимо художників, відсортованих за точністю від найгіршої
for slug, (h, c) in sorted(hits.items(), key=lambda kv: kv[1][0] / kv[1][1]):
    print(f"  {slug:<25} {h / c:6.1%}  ({h}/{c})")
accs = [h / c for h, c in hits.values()] # точність кожного художника
print(f"  середня по класах: {np.mean(accs):.1%}  мінімум: {min(accs):.1%}")
print(f"model: {MODEL_PATH}")

# метрики для таблиці порівняння
RESULT_PATH.write_text(json.dumps({
    "arch": ARCH, "params_m": params_m, "img_size": IMG_SIZE, "val_acc": ckpt["val_acc"],
    "test_acc": test_acc, "test_loss": test_loss, "per_class": hits,
    "epochs": epochs_run, "minutes": minutes,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"results: {RESULT_PATH}")
"""
Запуск:
- навчання лінійного шару на ознаках CLIP та оцінка на тесті
    py -3.11 train_styles_clip.py
- визначення стилю картини
    py -3.11 train_styles_clip.py --predict photo.jpg
"""

import os
os.environ["TEMP"] = os.environ["TMP"] = "D:/wikiart/tmp"
os.environ.setdefault("HF_HOME", "D:/wikiart/hf_models")

try:
    from datasets import load_from_disk
except ImportError:
    load_from_disk = None

import argparse, json, random, sys, torch, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPModel, CLIPTokenizer


ROOT = Path(__file__).resolve().parent
WIKIART_DIR = Path("D:/wikiart/dataset")
CACHE_DIR = Path("D:/wikiart/styles_cache")  
SAVE_DIR = Path("D:/wikiart/checkpoints_styles")
EXPORT_PATH = ROOT / "model" / "styles" / "best_style_model.pt"
CLIP_DIR = ROOT / "model" / "clip" # локальна копія CLIP

CLIP_ID = "openai/clip-vit-large-patch14" 
BATCH_SIZE = 64
NUM_WORKERS = 0
PROBE_EPOCHS = 100 # скільки епох навчаємо лінійний шар
PROBE_LR = 1e-3 # швидкість навчання лінійного шару
TEST_SPLIT = 0.20  
VAL_FROM_TRAIN = 0.10
SEED = 42


MAX_PER_STYLE = 1500 # максимум картин на стиль
MIN_PER_STYLE = 50 # стилі з меншою кількістю картин пропускаємо
CACHE_SIZE = 400

# значення нормалізації CLIP і підготовка картини до моделі
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMG_TF = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD),
])


def as_tensor(out):
    """Повертає ознаки як тензор"""
    return out if torch.is_tensor(out) else out.pooler_output

def load_clip(device):
    """Завантажує CLIP з папки проєкту"""
    if CLIP_DIR.exists():
        model = CLIPModel.from_pretrained(CLIP_DIR, local_files_only=True)
        tok = CLIPTokenizer.from_pretrained(CLIP_DIR, local_files_only=True)
    else:
        model = CLIPModel.from_pretrained(CLIP_ID)
        tok = CLIPTokenizer.from_pretrained(CLIP_ID)
        model.save_pretrained(CLIP_DIR)
        tok.save_pretrained(CLIP_DIR)
    model = model.to(device).eval() # режим оцінки, CLIP не навчається
    if device.type == "cuda":
        model = model.half()
    return model, tok


class PathDS(Dataset):
    """За номером завантажує зображення з диска і готує його для CLIP"""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return IMG_TF(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def embed(model, paths, device):
    """Рахує ознаки CLIP для всіх картин і зберігає їх на диск, щоб не рахувати повторно"""
    cache = SAVE_DIR / f"clip_features_{CLIP_ID.split('/')[-1]}.pt"
    if cache.exists():
        saved = torch.load(cache, map_location="cpu")
        if saved["n"] == len(paths):
            return saved["feats"]
    out = []
    
    # для кожної групи картин рахуємо ознаки
    for i, x in enumerate(DataLoader(PathDS(paths), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS), 1):
        out.append(as_tensor(model.get_image_features(pixel_values=x.to(device, model.dtype))).float().cpu())
        if i % 50 == 0:
            print(f"  {min(i * BATCH_SIZE, len(paths)):,}/{len(paths):,}")
    feats = torch.cat(out)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"feats": feats, "n": len(paths)}, cache)
    return feats

@torch.no_grad()
def text_features(model, tok, classes, device):
    """Рахує ознаки текстових описів кожного стилю, вони потрібні для zero-shot"""
    # для кожного стилю складаємо опис
    enc = tok([f"a painting in the style of {c}" for c in classes], padding=True, return_tensors="pt").to(device)
    return as_tensor(model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])).float().cpu()


def build_cache():
    """Відбирає картини для кожного стилю, зберігає зменшені копії"""
    meta_path = CACHE_DIR / "meta.json"
    if meta_path.exists():
        return json.load(open(meta_path, encoding="utf-8"))

    if load_from_disk is None:
        sys.exit("не встановлено бібліотеку datasets: pip install datasets")
    if not (WIKIART_DIR / "dataset_info.json").exists():
        sys.exit(f"не знайдено датасет WikiArt у {WIKIART_DIR}")
    ds = load_from_disk(str(WIKIART_DIR))
    if "style" not in ds.column_names:
        sys.exit(f"у датасеті немає колонки 'style' (є: {ds.column_names})")
    
    names = ds.features["style"].names
    by_style = defaultdict(list)
    for i, s in enumerate(ds["style"]):
        by_style[s].append(i)

    # лишаємо стилі, де достатньо картин
    keep = [s for s in sorted(by_style) if len(by_style[s]) >= MIN_PER_STYLE]
    classes = [names[s].replace("_", " ") for s in keep]
    rng = random.Random(SEED)
    picked = []
    for label, s in enumerate(keep):
        idx = rng.sample(by_style[s], min(MAX_PER_STYLE, len(by_style[s])))
        picked += [(i, label) for i in idx]
    picked.sort()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"стилів: {len(classes)}, картин для кешування: {len(picked):,}")
    paths, labels, t0 = [], [], time.time()
    for n, (i, label) in enumerate(picked, 1):
        path = CACHE_DIR / f"{n:06d}.jpg"
        if not path.exists():
            img = ds[i]["image"].convert("RGB")
            img.thumbnail((CACHE_SIZE, CACHE_SIZE)) # зменшуємо картину
            img.save(path, "JPEG", quality=92)
        paths.append(str(path))
        labels.append(label)
        if n % 2000 == 0:
            print(f"  {n:,}/{len(picked):,}  {(time.time() - t0) / 60:.1f} хв")

    meta = {"paths": paths, "labels": labels, "classes": classes}
    json.dump(meta, open(meta_path, "w", encoding="utf-8"), ensure_ascii=False)
    return meta


def split_indices(labels, n_classes):
    """Ділить картини на train, val і test окремо для кожного стилю"""
    buckets = defaultdict(list)
    for i, label in enumerate(labels):
        buckets[label].append(i)
    train, val, test = [], [], []
    
    # кожен стиль ділимо окремо, щоб усі стилі були в кожній вибірці
    for label in range(n_classes):
        items = buckets[label]
        random.shuffle(items)
        n_test = max(1, int(len(items) * TEST_SPLIT))
        rest = items[n_test:]
        n_val = max(1, int(len(rest) * VAL_FROM_TRAIN))
        test += items[:n_test]
        val += rest[:n_val]
        train += rest[n_val:]
    return train, val, test


def fit_probe(f_tr, y_tr, f_va, y_va, n_classes, device):
    """Навчає лінійний шар на готових ознаках і лишає ваги тієї епохи, де точність на val найкраща"""
    
    # чим менше картин у стилю, тим більша його вага
    counts = Counter(y_tr.tolist())
    weights = 1.0 / torch.tensor([counts[i] for i in range(n_classes)], dtype=torch.float)
    weights = (weights / weights.sum() * n_classes).to(device)

    f_tr, y_tr, f_va, y_va = f_tr.to(device), y_tr.to(device), f_va.to(device), y_va.to(device)
    probe = nn.Linear(f_tr.size(1), n_classes).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=PROBE_LR, weight_decay=1e-2)
    best_acc, best_state = 0.0, None
    
    # навчаємо шар і щоразу перевіряємо його на val
    for epoch in range(1, PROBE_EPOCHS + 1):
        perm = torch.randperm(len(f_tr), device=device) # перемішуємо ознаки
        for i in range(0, len(perm), 512):
            idx = perm[i:i + 512]
            loss = F.cross_entropy(probe(f_tr[idx]), y_tr[idx], weight=weights)
            opt.zero_grad() # обнуляємо градієнти
            loss.backward() # рахуємо градієнти
            opt.step() # оновлюємо ваги
        with torch.no_grad():
            acc = (probe(f_va).argmax(1) == y_va).float().mean().item()
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in probe.state_dict().items()}
        if epoch % 10 == 0:
            print(f"  епоха {epoch:>3}  val {acc:.1%}  (краща {best_acc:.1%})")
    probe.load_state_dict(best_state)
    return probe.cpu()


def report(logits, y, classes, full=True):
    """Друкує точність top-1 і top-3"""
    pred, top3 = logits.argmax(1), logits.topk(3, dim=1).indices # передбачений стиль і три найімовірніші
    print(f"top-1: {(pred == y).float().mean():.4f}   top-3: {(top3 == y[:, None]).any(1).float().mean():.4f}")
    if not full:
        return
    pred, true = pred.tolist(), y.tolist()
    
    # точність окремо для кожного стилю
    hits = {c: [p == t for p, t in zip(pred, true) if t == c] for c in range(len(classes))}
    print("\nточність по стилях:")
    
    # від найточнішого до найгіршого
    for c, h in sorted(hits.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {classes[c]:<28}{np.mean(h) * 100:>6.1f}%  ({sum(h)}/{len(h)})")
    
    # які стилі модель плутає найчастіше
    print("\nнайчастіші помилки:")
    for (t, p), n in Counter((t, p) for p, t in zip(pred, true) if p != t).most_common(8):
        print(f"  {classes[t]:<28}→ {classes[p]:<28}{n}x")


def run(device):
    """Рахує ознаки CLIP, міряє zero-shot, навчає лінійний шар, оцінює його на тесті й зберігає модель"""
    meta = build_cache()
    classes, paths = meta["classes"], meta["paths"]
    labels = torch.tensor(meta["labels"])

    random.seed(SEED)
    tr, va, te = [torch.tensor(i) for i in split_indices(meta["labels"], len(classes))]
    print(f"стилів: {len(classes)}  train: {len(tr):,}  val: {len(va):,}  test: {len(te):,}")

    model, tok = load_clip(device)
    print(f"\nознаки CLIP ({CLIP_ID}):")
    feats = embed(model, paths, device)

    print("\nzero-shot (без навчання)")
    text = F.normalize(text_features(model, tok, classes, device), dim=1)
    report(100 * F.normalize(feats[te], dim=1) @ text.T, labels[te], classes, full=False)

    print("\nlinear probe")
    mean, std = feats[tr].mean(0), feats[tr].std(0) + 1e-6
    norm = lambda f: (f - mean) / std
    probe = fit_probe(norm(feats[tr]), labels[tr], norm(feats[va]), labels[va], len(classes), device)
    with torch.no_grad():
        logits = probe(norm(feats[te]))
    print("\nоцінка на тесті")
    report(logits, labels[te], classes)

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"probe": probe.state_dict(), "mean": mean, "std": std, "classes": classes, "clip_id": CLIP_ID}, EXPORT_PATH)
    print(f"\nекспортовано: {EXPORT_PATH}")


@torch.no_grad()
def predict(path, device):
    """Визначає стиль картини й друкує п'ять найімовірніших стилів"""
    if not EXPORT_PATH.exists():
        sys.exit(f"не знайдено {EXPORT_PATH}: спочатку навчіть модель")

    # відновлюємо лінійний шар із збереженого файлу
    ckpt = torch.load(EXPORT_PATH, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    probe = nn.Linear(ckpt["mean"].numel(), len(classes))
    probe.load_state_dict(ckpt["probe"])

    model, _ = load_clip(device)
    x = IMG_TF(Image.open(path).convert("RGB")).unsqueeze(0).to(device, model.dtype)
    f = as_tensor(model.get_image_features(pixel_values=x)).float().cpu()
    probs = torch.softmax(probe((f - ckpt["mean"]) / ckpt["std"]), dim=1)[0]

    print(f"\nстиль: {Path(path).name}\n" + "─" * 45)
    for rank, (p, i) in enumerate(zip(*probs.topk(5)), 1):
        print(f"{rank}. {classes[i]:<28}{p.item() * 100:>6.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", default=None)
    args = parser.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.predict and dev.type != "cuda":
        sys.exit("для навчання потрібна CUDA")
    print(f"device: {dev}")
    predict(args.predict, dev) if args.predict else run(dev)
"""
Працює лише з моделями EfficientNet-B3 (effnet_b3), DINOv2 ViT-S/14 (dinov2_s) і DINOv2 ViT-B/14 (dinov2_b).
Для інших архітектур (convnext_tiny, effnet_v2_s, clip_b16) скрипт завершиться з повідомленням, що архітектура не підтримується.

Запуск:
- аналіз моделі top10 на тестовій вибірці (звіт зберігається у папку report)
    py -3.11 evaluate_artists.py --top top10
- передбачення художника для однієї картини моделлю top10
    py -3.11 evaluate_artists.py --top top10 --predict path/to/image.jpg
- аналіз моделі українських художників (модель з model/ukr)
    py -3.11 evaluate_artists.py --top ukr
- передбачення для однієї картини моделлю українських художників
    py -3.11 evaluate_artists.py --top ukr --predict path/to/image.jpg
"""

import os
os.environ["TEMP"] = os.environ["TMP"] = "D:/wikiart/tmp"

import json, random, argparse, torch
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


parser = argparse.ArgumentParser()
parser.add_argument("--top", choices=["top10", "top25", "all", "ukr"], default="top10")
parser.add_argument("--predict", type=str, default=None)
parser.add_argument("--data", default="D:/wikiart/ukrartists")
args = parser.parse_args()
TOP_KEY = args.top

CACHE_DIR = Path(f"D:/wikiart/{TOP_KEY}_cache")
SAVE_DIR = Path(f"D:/wikiart/checkpoints_{TOP_KEY}")
REPORT_DIR = SAVE_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path("model") / TOP_KEY / "best_artist_model.pt"
SEED = 42
VAL_SPLIT = 0.15 if TOP_KEY == "ukr" else 0.20
BATCH_SIZE = 16
IMG_SIZE = 300
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

NORM_TF = transforms.Normalize(MEAN, STD)
TO_TENSOR = transforms.ToTensor()

def load_json(path):
    """Читає json-файл і повертає його вміст"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def slug_to_name(slug):
    """Перетворює назву папки художника на читабельне ім'я"""
    return " ".join(w.capitalize() for w in slug.split("-"))

def open_rgb(path):
    """Відкриває картину й переводить її в RGB"""
    return Image.open(path).convert("RGB")

def save_fig(filename):
    """Зберігає поточний графік у папку зі звітом"""
    out = REPORT_DIR / filename
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"saved: {out}")


# завантаження моделі
print(f"loading model: {MODEL_PATH}")
ckpt = torch.load(MODEL_PATH, map_location="cpu")

artist_slugs = ckpt["artist_slugs"]
NUM_CLASSES = len(artist_slugs)
class_names = [slug_to_name(s) for s in artist_slugs]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

class DinoClassifier(nn.Module):
    """Класифікатор художників на основі DINOv2: ознаки зображення + лінійний шар"""

    def __init__(self, num_classes, hub_name):
        super().__init__()
        # pretrained=False: готові ваги DINOv2 не завантажуємо, бо всі ваги однаково беруться з чекпойнта
        self.features = torch.hub.load("facebookresearch/dinov2", hub_name, pretrained=False)
        self.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(self.features.embed_dim, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


# архітектуру, розмір входу й нормалізацію беремо з чекпойнта; 
# старі чекпойнти (top10 тощо) їх не зберігали, тому для них за замовчуванням використовуємо EfficientNet-B3 з розміром входу 300 px
ARCH = ckpt.get("arch", "effnet_b3")
IMG_SIZE = ckpt.get("img_size", IMG_SIZE)
MEAN = ckpt.get("mean", MEAN)
STD = ckpt.get("std", STD)
NORM_TF = transforms.Normalize(MEAN, STD)

if ARCH == "effnet_b3":
    model = models.efficientnet_b3(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(model.classifier[1].in_features, NUM_CLASSES),
    )
elif ARCH == "dinov2_b":
    model = DinoClassifier(NUM_CLASSES, "dinov2_vitb14")
elif ARCH == "dinov2_s":
    model = DinoClassifier(NUM_CLASSES, "dinov2_vits14")
else:
    raise SystemExit(f"архітектура {ARCH} тут не підтримується")
print(f"arch: {ARCH}, img: {IMG_SIZE}")
model.load_state_dict(ckpt["model_state"])
model = model.to(device).eval()
print(f"val_acc={ckpt['val_acc']:.3f}  classes={NUM_CLASSES}")


# режим --predict: передбачення для однієї картини
if args.predict:
    img_path = Path(args.predict)
    if not img_path.exists():
        print(f"file not found: {img_path}"); exit(1)

    def make_tf(*ops):
        """Збирає перетворення з переданих кроків + у тензор + нормалізація"""
        return transforms.Compose([*ops, TO_TENSOR, NORM_TF])

    # складові перетворень для TTA
    resize = transforms.Resize((IMG_SIZE, IMG_SIZE))
    resize_big = transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32))
    hflip = transforms.RandomHorizontalFlip(p=1.0)
    ccrop = transforms.CenterCrop(IMG_SIZE)
    crop = transforms.functional.crop

    # TTA: прогнозуємо ту саму картину у 8 варіантах (звичайна, віддзеркалена, вирізки по центру й по кутах) і усереднюємо передбачення
    tta_tfs = [
        make_tf(resize),
        make_tf(resize, hflip),
        make_tf(resize_big, ccrop),
        make_tf(resize_big, ccrop, hflip),
        transforms.Compose([resize_big,
            transforms.Lambda(lambda img: crop(img, 0,  0,  IMG_SIZE, IMG_SIZE)), TO_TENSOR, NORM_TF]), # лівий верхній кут
        transforms.Compose([resize_big,
            transforms.Lambda(lambda img: crop(img, 0,  32, IMG_SIZE, IMG_SIZE)), TO_TENSOR, NORM_TF]), # правий верхній кут
        transforms.Compose([resize_big,
            transforms.Lambda(lambda img: crop(img, 32, 0,  IMG_SIZE, IMG_SIZE)), TO_TENSOR, NORM_TF]), # лівий нижній кут
        transforms.Compose([resize_big,
            transforms.Lambda(lambda img: crop(img, 32, 32, IMG_SIZE, IMG_SIZE)), TO_TENSOR, NORM_TF]), # правий нижній кут
    ]
    
    img = open_rgb(img_path)
    # для кожного з 8 варіантів TTA рахуємо ймовірності по всіх художниках
    with torch.no_grad():
        probs_list = [torch.softmax(model(tf(img).unsqueeze(0).to(device)), dim=1) for tf in tta_tfs]
    avg_probs = torch.stack(probs_list).mean(0).squeeze() # усереднюємо ймовірності за всіма варіантами
    top5_probs, top5_idx = avg_probs.topk(5)

    print(f"\nprediction: {img_path.name}\n" + "─" * 45)
    for i, (prob, idx) in enumerate(zip(top5_probs, top5_idx)):
        print(f"{'1.' if i == 0 else f'{i+1}.'} {class_names[idx.item()]:<30} {prob.item()*100:>6.2f}%")

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(12, 5))
    ax_img.imshow(img); ax_img.set_title(img_path.name, fontsize=12); ax_img.axis("off")

    colors = ["#2ecc71"] + ["#3498db"] * 4
    bars = ax_bar.barh(
        [class_names[i.item()] for i in top5_idx.flip(0)],
        [p.item() * 100 for p in top5_probs.flip(0)],
        color=colors[::-1],
    )
    ax_bar.set_xlabel("впевненість (%)"); ax_bar.set_title("топ-5 передбачень"); ax_bar.set_xlim(0, 100)
    for bar, prob in zip(bars, top5_probs.flip(0)):
        ax_bar.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{prob.item()*100:.1f}%", va="center", fontsize=10)

    plt.tight_layout()
    save_fig(f"predict_{img_path.stem}.png")
    exit(0)


# завантаження картин і відтворення тестової вибірки
if TOP_KEY == "ukr":
    DATA_DIR = Path(args.data)
    print(f"\nloading dataset: {DATA_DIR}")
    all_images, all_labels = [], []
    for label, slug in enumerate(artist_slugs):
        for p in sorted((DATA_DIR / slug).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                all_images.append(str(p)); all_labels.append(label)
else:
    print(f"\nloading cache: {CACHE_DIR}")
    meta = load_json(CACHE_DIR / "meta.json")
    all_images = meta["paths"]
    all_labels = meta["labels"]
print(f"total: {len(all_images):,}")

# фіксуємо випадковість, щоб розбиття збігалося з навчанням
random.seed(SEED); np.random.seed(SEED)
# групуємо індекси картин за художниками
buckets = defaultdict(list)
for i, label in enumerate(all_labels):
    buckets[label].append(i)

val_idx = []
for label in range(NUM_CLASSES):
    items = buckets[label]
    random.shuffle(items)
    val_idx.extend(items[:max(1, int(len(items) * VAL_SPLIT))])

val_images = [all_images[i] for i in val_idx]
val_labels = [all_labels[i] for i in val_idx]
print(f"val: {len(val_idx):,}")

val_counts = Counter(val_labels)
for i in range(NUM_CLASSES):
    print(f"  {class_names[i]:<30} {val_counts[i]:>4}")


# передбачення моделі на тестовій вибірці
val_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), TO_TENSOR, NORM_TF])

print("\ninference...")
all_preds, all_true, all_probs, per_image = [], [], [], []

# проходимо по тесту батчами й записуємо передбачення для кожної картини
with torch.no_grad():
    for i in range(0, len(val_images), BATCH_SIZE):
        paths = val_images[i:i + BATCH_SIZE]
        labels = val_labels[i:i + BATCH_SIZE]
        imgs = torch.stack([val_tf(open_rgb(p)) for p in paths]).to(device)
        probs = torch.softmax(model(imgs), dim=1) # ймовірності по всіх художниках
        preds = probs.argmax(dim=1) # найімовірніший художник

        # зберігаємо результат по кожній картині батчу окремо
        for j in range(len(paths)):
            tl, pl = labels[j], preds[j].item() # справжній і передбачений клас
            all_preds.append(pl); all_true.append(tl)
            all_probs.append(probs[j].cpu().numpy())
            per_image.append({"path": paths[j], "true": tl, "pred": pl,
                               "correct_prob": probs[j, tl].item(), "correct": tl == pl})

        if (i // BATCH_SIZE) % 20 == 0:
            print(f"  {i + len(paths)}/{len(val_images)}")

acc = sum(p == t for p, t in zip(all_preds, all_true)) / len(all_true)
print(f"\nточність на тесті: {acc*100:.2f}%")


# звіт по класах
report = classification_report(all_true, all_preds, target_names=class_names)
print(report)
(REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")


# матриця помилок
cm = confusion_matrix(all_true, all_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax, vmin=0, vmax=1)
ax.set_xlabel("передбачено", fontsize=12)
ax.set_ylabel("справжнє", fontsize=12)
ax.set_title(f"матриця помилок - {TOP_KEY} (точність={acc*100:.1f}%)", fontsize=14)
plt.xticks(rotation=45, ha="right", fontsize=9); plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
save_fig("confusion_matrix.png")


# точність по кожному художнику
per_class_correct = defaultdict(int)
per_class_total = defaultdict(int)
for item in per_image:
    per_class_total[item["true"]] += 1
    if item["correct"]:
        per_class_correct[item["true"]] += 1

class_acc = {i: per_class_correct[i] / per_class_total[i] for i in range(NUM_CLASSES)}
sorted_class_acc = sorted(class_acc.items(), key=lambda x: x[1], reverse=True)

print("\nточність по класах:")
for rank, (ci, av) in enumerate(sorted_class_acc, 1):
    print(f"  {rank:2d}. {class_names[ci]:<30} {av*100:>6.2f}%  ({per_class_correct[ci]}/{per_class_total[ci]})")


# стовпчикова діаграма
fig, ax = plt.subplots(figsize=(12, 6))
x_names = [class_names[i] for i, _ in sorted_class_acc]
x_accs = [a * 100 for _, a in sorted_class_acc]
colors = ["#2ecc71" if a >= 85 else "#e67e22" if a >= 70 else "#e74c3c" for a in x_accs]
bars = ax.bar(x_names, x_accs, color=colors)
ax.axhline(y=acc * 100, color="navy", linestyle="--", linewidth=1.5)
ax.set_ylabel("точність (%)"); ax.set_title(f"точність по класах - {TOP_KEY}"); ax.set_ylim(0, 105)
plt.xticks(rotation=45, ha="right", fontsize=9)
for bar, a in zip(bars, x_accs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{a:.1f}%", ha="center", va="bottom", fontsize=8)
ax.legend(handles=[
    mpatches.Patch(color="#2ecc71", label="≥85%"),
    mpatches.Patch(color="#e67e22", label="70–85%"),
    mpatches.Patch(color="#e74c3c", label="<70%"),
    plt.Line2D([0], [0], color="navy", linestyle="--", label=f"середня: {acc*100:.1f}%"),
])
plt.tight_layout()
save_fig("per_class_accuracy.png")


# топ-5 художників із найвищою середньою впевненістю
class_avg_conf = {}
for ci in range(NUM_CLASSES):
    items = [x for x in per_image if x["true"] == ci and x["correct"]]
    if items:
        avg_conf = sum(x["correct_prob"] for x in items) / len(items)
        class_avg_conf[ci] = (avg_conf, random.choice(items))

top5_correct = sorted(class_avg_conf.items(), key=lambda x: x[1][0], reverse=True)[:5]

print("\nтоп-5 класів за середньою впевненістю:")
for ci, (avg_conf, _) in top5_correct:
    print(f"  {class_names[ci]:<30} avg: {avg_conf*100:.1f}%  ({per_class_correct[ci]}/{per_class_total[ci]})")


# топ-5 впевнених помилок
wrong_items = sorted(
    [x for x in per_image if not x["correct"]],
    key=lambda x: all_probs[per_image.index(x)][x["pred"]],
    reverse=True,
)
top5_wrong = random.sample(wrong_items[:20], min(5, len(wrong_items)))

print("\nтоп-5 впевнених помилок:")
for i, item in enumerate(top5_wrong, 1):
    conf = all_probs[per_image.index(item)][item["pred"]] * 100
    print(f"  {i}. справжнє: {class_names[item['true']]:<25} передбачено: {class_names[item['pred']]:<25} {conf:.1f}%")


# save grids
def save_grid(items_data, title, filename, correct=True):
    """Малює сітку з прикладами картин і підписами та зберігає її у файл"""
    n = len(items_data)
    accent = "#2ecc71" if correct else "#e74c3c"
    bg = "#f0faf3" if correct else "#fdf0f0"

    fig, axes = plt.subplots(2, n, figsize=(4 * n, 6), gridspec_kw={"height_ratios": [5, 1], "hspace": 0.04})
    if n == 1: axes = axes.reshape(2, 1)
    fig.patch.set_facecolor("white")

    # малюємо кожну картину зі своїм підписом
    for col, (item, conf) in enumerate(items_data):
        ax_img, ax_txt = axes[0, col], axes[1, col]

        ax_img.imshow(Image.open(item["path"]).convert("RGB"))
        ax_img.set_xticks([]); ax_img.set_yticks([])

        # кольорова рамка навколо картини
        for spine in ax_img.spines.values():
            spine.set_edgecolor(accent); spine.set_linewidth(2)

        ax_txt.set_facecolor(bg)
        ax_txt.set_xticks([]); ax_txt.set_yticks([])
        for spine in ax_txt.spines.values(): spine.set_visible(False)

        if correct:
            top, bot = class_names[item["true"]], f"{conf * 100:.1f}% confidence"
        else:
            top = f"✗  {class_names[item['pred']]}"
            bot = f"was  {class_names[item['true']]}  •  {conf * 100:.1f}%"

        ax_txt.text(0.5, 0.70, top, ha="center", va="center", fontsize=9.5, fontweight="bold", color=accent, transform=ax_txt.transAxes)
        ax_txt.text(0.5, 0.25, bot, ha="center", va="center", fontsize=8, color="#888888", transform=ax_txt.transAxes)

    fig.suptitle(title, fontsize=12, fontweight="bold", color="#222", y=1.01)
    plt.tight_layout()
    out = REPORT_DIR / filename
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"saved: {out}")


# зберігаємо картинки топ-5 правильних і топ-5 помилок
save_grid(
    [(best_item, avg_conf) for _, (avg_conf, best_item) in top5_correct],
    f"топ-5 правильних - {TOP_KEY}", "top5_correct.png", correct=True,
)
save_grid(
    [(item, all_probs[per_image.index(item)][item["pred"]]) for item in top5_wrong],
    f"топ-5 помилок - {TOP_KEY}", "top5_wrong.png", correct=False,
)


# найчастіші пари помилок
error_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
for item in per_image:
    if not item["correct"]:
        error_matrix[item["true"], item["pred"]] += 1

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(error_matrix, annot=True, fmt="d", cmap="Reds", xticklabels=class_names, yticklabels=class_names, ax=ax, linewidths=0.3)
ax.set_xlabel("передбачено як", fontsize=12)
ax.set_ylabel("справжнє", fontsize=12)
ax.set_title(f"кількість помилок - {TOP_KEY}", fontsize=14)
plt.xticks(rotation=45, ha="right", fontsize=9); plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
save_fig("confused_pairs.png")

pairs = sorted(
    [((t, p), c) for (t, p), c in np.ndenumerate(error_matrix) if t != p and c > 0],
    key=lambda x: x[1], reverse=True,
)
print("\nнайчастіші помилки:")
for (t, p), c in pairs[:10]:
    print(f"  {class_names[t]:<25} → {class_names[p]:<25} {c}x")


# п'ять найважчих і п'ять найлегших художників для моделі
hardest = sorted(class_acc.items(), key=lambda x: x[1])[:5]
easiest = sorted(class_acc.items(), key=lambda x: x[1], reverse=True)[:5]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, data, color, label in [
    (axes[0], hardest, "#e74c3c", "найважчі класи"),
    (axes[1], easiest, "#2ecc71", "найлегші класи"),
]:
    names = [class_names[i] for i, _ in data]
    accs = [a * 100 for _, a in data]
    bars = ax.barh(names, accs, color=color, alpha=0.85)
    ax.set_xlim(0, 105); ax.set_xlabel("точність (%)"); ax.set_title(label)
    ax.axvline(x=acc * 100, color="navy", linestyle="--", linewidth=1.2, label=f"середня {acc*100:.1f}%")
    ax.legend(fontsize=8)
    for bar, a in zip(bars, accs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{a:.1f}%", va="center", fontsize=9)

plt.suptitle(f"найважчі vs найлегші - {TOP_KEY}", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig("hardest_easiest.png")


# підсумок у json
summary = {
    "top_key": TOP_KEY,
    "accuracy": round(acc, 4),
    "per_class": {
        class_names[i]: {
            "accuracy": round(float(class_acc[i]), 4),
            "correct": int(per_class_correct[i]),
            "total": int(per_class_total[i]),
        }
        for i in range(NUM_CLASSES)
    },
    "top10_confused_pairs": [
        {"true": class_names[t], "pred": class_names[p], "count": int(c)}
        for (t, p), c in pairs[:10]
    ],
}
with open(REPORT_DIR / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("saved: summary.json")

print(f"\nзвіт збережено: {REPORT_DIR}")
print(f"точність на тесті: {acc*100:.2f}%")
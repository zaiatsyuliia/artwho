"""
Запуск:
- один раз (потрібен інтернет): завантажити всі моделі в model/transfer_style/base, щоб все працювало офлайн
    py -3.11 style_lora.py prepare
- навчити LoRA для одного художника (або для всіх: --artist all)
    py -3.11 style_lora.py train --artist vincent-van-gogh
- навчити LoRA для всіх художників з top25
    py -3.11 style_lora.py train --artist all --top top25
- стилізувати фото під художника
    py -3.11 style_lora.py stylize --input photo.jpg --artist vincent-van-gogh
- стилізувати фото без підказок про манеру художника (за замовчуванням --hints manual, підказки зі словника HINTS)
    py -3.11 style_lora.py stylize --input photo.jpg --artist vincent-van-gogh --hints none
"""

import os, sys
os.environ.setdefault("HF_HOME", "D:/wikiart/hf_models")

if "prepare" not in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse, json, random, shutil, time, cv2, torch
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from diffusers import (AutoencoderKL, ControlNetModel, DDPMScheduler, StableDiffusionControlNetImg2ImgPipeline,
                       StableDiffusionPipeline, UNet2DConditionModel)
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image, ImageOps
from torch.utils.data import DataLoader
from torchvision import models, transforms
from transformers import (BlipForConditionalGeneration, BlipProcessor, CLIPModel, CLIPProcessor,
                          CLIPTextModel, CLIPTokenizer)

ROOT = Path(__file__).resolve().parent
WORK = Path("D:/wikiart")
UKR_DIR = WORK / "ukrartists"
TOP_JSON = ROOT / "dataset_preparation" / "top_artists.json"
ALL_JSON = ROOT / "dataset_preparation" / "all_artists.json"
TRANSFER_DIR = ROOT / "model" / "transfer_style"
IMG_EXT = {".jpg", ".jpeg", ".png"}
LORA_FILE = "pytorch_lora_weights.safetensors"
HUB = {
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5", # базова модель Stable Diffusion 1.5
    "controlnet": "lllyasviel/sd-controlnet-canny",
    "blip": "Salesforce/blip-image-captioning-base", # модель, що описує зображення словами
    "clip": "openai/clip-vit-base-patch32",
}
BASE_DIR = ROOT / "model" / "transfer_style" / "base"
DINO_REPO = ROOT / "model" / "dinov2_repo"

def local_model(name):
    """Повертає шлях до локальної копії моделі"""
    path = BASE_DIR / name
    return str(path) if path.exists() else HUB[name]

MODEL_ID = local_model("sd15")
CONTROLNET_ID = local_model("controlnet")
BLIP_ID = local_model("blip")
CLIP_ID = local_model("clip")

# навчання
IMG_SIZE = 512
RESIZE = 640
MIN_SIDE = 300
STYLE_N = 200
ACCUM = 4
LR = 1e-4
RANK = 16 # розмір LoRA
DTYPE = torch.bfloat16

# стилізація
SIZE = 512
STRENGTHS = (0.6, 0.75, 0.85, 0.95)
LORA_SCALES = (0.7, 1.0)
MIN_LAYOUT = 0.6 # мінімальна схожість композиції з оригіналом 
LAYOUT_WEIGHT = 0.3

# підказки про манеру/палітру, додаються до промпту тільки під час стилізації
HINTS_JSON = ROOT / "dataset_preparation" / "style_hints.json"
CONTROL_SCALE = 0.6
CONTROL_END = 0.7
CANNY = (100, 200)
STEPS = 30
SEED = 42
NEGATIVE = "photo, photograph, blurry, low quality, noise, dotted texture, repeating pattern, text, signature"

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def prompt_for(slug, caption, hint=""):
    """Складає текстовий промпт: опис зображення + стиль художника (+ підказка про манеру, якщо є)"""
    text = f"{caption}, painting in the style of {slug.replace('-', ' ').title()}"
    return f"{text}, {hint}" if hint else text

def open_rgb(path):
    """Відкриває зображення з урахуванням EXIF-повороту"""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

def lora_path(top, slug):
    """Повертає папку, де лежить LoRA-адаптер художника"""
    return WORK / f"lora_{top}" / slug

def export_dir(top, slug):
    """Повертає папку в model/transfer_style, де лежить готова LoRA художника"""
    return TRANSFER_DIR / top / slug

def export_lora(top, slug):
    """Копіює фінальні ваги LoRA і clip_proto.pt художника"""
    src, dst = lora_path(top, slug), export_dir(top, slug)
    if not (src / LORA_FILE).exists():
        print(f"{slug}: немає навченої LoRA в {src}, пропускаю")
        return
    dst.mkdir(parents=True, exist_ok=True)
    for name in (LORA_FILE, "clip_proto.pt"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    print(f"скопійовано: {dst}")

def weights_dir(top, slug, ckpt=None):
    """Повертає папку з вагами LoRA"""
    if ckpt:
        return lora_path(top, slug) / f"step_{ckpt}"
    ready = export_dir(top, slug)
    return ready if (ready / LORA_FILE).exists() else lora_path(top, slug)

def proto_path(top, slug):
    """Повертає шлях до clip_proto.pt художника"""
    ready = export_dir(top, slug) / "clip_proto.pt"
    return ready if ready.exists() else lora_path(top, slug) / "clip_proto.pt"

def load_slugs(top):
    """Повертає список художників для вибраного режиму"""
    if top == "ukr":
        return sorted(d.name for d in UKR_DIR.iterdir() if d.is_dir()) # назви художників = підпапки датасету
    if top == "all":
        entries = json.load(open(ALL_JSON, encoding="utf-8"))["artists"]
    else:
        entries = json.load(open(TOP_JSON, encoding="utf-8"))[top]
    return list(dict.fromkeys(e["slug"] for e in entries))

def load_paintings(top, slugs):
    """Повертає словник"""
    if top == "ukr":
        return {s: sorted(str(p) for p in (UKR_DIR / s).iterdir() if p.suffix.lower() in IMG_EXT) for s in slugs}
    cache = WORK / f"{top}_cache"
    meta = json.load(open(cache / "meta.json", encoding="utf-8"))
    by_label = defaultdict(list)
    for p, label in zip(meta["paths"], meta["labels"]):
        by_label[label].append(p if Path(p).exists() else str(cache / Path(p).name))
    return {s: by_label[i] for i, s in enumerate(slugs)}

def pick_artists(query, slugs):
    """Повертає список художників за запитом: усіх або одного за slug чи частиною імені"""
    if query == "all":
        return slugs
    if query in slugs:
        return [query]
    found = [s for s in slugs if query.lower() in s]
    if len(found) != 1:
        sys.exit(f"художника '{query}' не знайдено однозначно. Доступні: {', '.join(slugs)}")
    return found

def open_small(path, side=512):
    """Відкриває картину й зменшує її так, щоб довша сторона не перевищувала side"""
    img = open_rgb(path)
    img.thumbnail((side, side))
    return img

def load_photo(path):
    """Відкриває фото й змінює його розмір так, щоб довша сторона дорівнювала SIZE"""
    img = open_rgb(path)
    k = SIZE / max(img.size)
    return img.resize(tuple(max(8, round(s * k / 8) * 8) for s in img.size), Image.LANCZOS)

def layout_similarity(a, b):
    """Рахує, наскільки схожа композиція двох зображень: порівнює їхню яскравість у зменшеному до 32x32 вигляді"""
    x, y = [np.asarray(im.convert("L").resize((32, 32), Image.BOX), dtype=np.float32).ravel() for im in (a, b)]
    x, y = x - x.mean(), y - y.mean()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-8))

class DinoClassifier(nn.Module):
    """Класифікатор художників на основі DINOv2: ознаки зображення + лінійний шар"""

    def __init__(self, num_classes, hub_name):
        super().__init__()
        if DINO_REPO.exists():
            self.features = torch.hub.load(str(DINO_REPO), hub_name, source="local", pretrained=False) # ваги беремо з чекпойнта
        else:
            self.features = torch.hub.load("facebookresearch/dinov2:main", hub_name, pretrained=False, trust_repo=True)
        self.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(self.features.embed_dim, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

def build_classifier(arch, n):
    """Створює порожню модель потрібної архітектури на n художників"""
    if arch == "effnet_b3":
        m = models.efficientnet_b3(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3, inplace=True), nn.Linear(m.classifier[1].in_features, n))
    elif arch == "dinov2_b":
        m = DinoClassifier(n, "dinov2_vitb14")
    else:
        sys.exit(f"архітектура {arch} тут не підтримується")
    return m

def load_classifier(top, device):
    """Завантажує навчений класифікатор художників і повертає модель та список художників у порядку класів"""
    path = ROOT / "model" / top / "best_artist_model.pt"
    if not path.exists():
        sys.exit(f"не знайдено класифікатор: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_classifier(ckpt.get("arch", "effnet_b3"), len(ckpt["artist_slugs"]))
    model.load_state_dict(ckpt["model_state"])
    size = ckpt.get("img_size", 300)
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(ckpt.get("mean", MEAN), ckpt.get("std", STD))])
    return model.to(device).eval(), ckpt["artist_slugs"], tf

def classify(clf, tf, imgs, device):
    """Для кожного зображення зі списку повертає ймовірності всіх художників за передбаченням класифікатора"""
    return torch.softmax(clf(torch.stack([tf(i) for i in imgs]).to(device)), dim=1).cpu()


@torch.no_grad()
def caption_images(imgs, device):
    """Описує словами зміст кожного зображення зі списку й повертає список коротких підписів"""
    proc = BlipProcessor.from_pretrained(BLIP_ID)
    blip = BlipForConditionalGeneration.from_pretrained(BLIP_ID, torch_dtype=torch.float16).to(device).eval()
    caps = []
    for im in imgs:
        inp = proc(images=im, return_tensors="pt").to(device, torch.float16)
        caps.append(proc.decode(blip.generate(**inp, max_new_tokens=30)[0], skip_special_tokens=True).strip())
    del blip
    torch.cuda.empty_cache()
    return caps

def load_clip(device):
    """Завантажує модель CLIP, яка порівнює зображення за змістом і стилем"""
    clip = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).to(device).eval()
    return clip, CLIPProcessor.from_pretrained(CLIP_ID)

@torch.no_grad()
def clip_embed(clip, proc, imgs):
    """Рахує нормовані CLIP-ознаки для списку зображень і повертає їх як таблицю"""
    out = []

    # рахуємо ознаки порціями по 16 зображень
    for i in range(0, len(imgs), 16):
        x = proc(images=imgs[i:i + 16], return_tensors="pt")["pixel_values"].to(clip.device, torch.float16)
        f = clip.get_image_features(pixel_values=x)
        if not torch.is_tensor(f):
            f = f.pooler_output
        out.append(F.normalize(f.float(), dim=-1).cpu())
    return torch.cat(out)


def save_lora(unet, path):
    """Зберігає ваги LoRA з unet у папку path у форматі diffusers"""
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(path),
        unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
    )

def train_artist(slug, paintings, device, args):
    """Навчає LoRA-адаптер одного художника на його картинах і зберігає його"""
    out = lora_path(args.top, slug)
    print(f"\n{slug} ({len(paintings)} картин)")
    if (out / "pytorch_lora_weights.safetensors").exists():
        print("вже навчено, пропускаю")
        export_lora(args.top, slug)
        return
    out.mkdir(parents=True, exist_ok=True)

    good = []

    # перевіряємо кожну картину: беремо лише ті, що не менші за MIN_SIDE
    for p in paintings:
        try:
            if min(Image.open(p).size) >= MIN_SIDE:
                good.append(p)
        except Exception:
            pass
    sample = random.Random(SEED).sample(good, min(STYLE_N, len(good)))
    print(f"відібрано {len(sample)} картин (з {len(paintings)})")

    # підписи BLIP + CLIP-прототип художника
    imgs = [open_small(p) for p in sample]
    caps = caption_images(imgs, device)
    clip, cproc = load_clip(device)
    proto = F.normalize(clip_embed(clip, cproc, imgs).mean(0), dim=0)
    del clip
    torch.cuda.empty_cache()
    del imgs
    torch.save(proto, out / "clip_proto.pt") # прототип потрібен пізніше для вибору найкращого варіанту
    prompts = [prompt_for(slug, c) for c in caps]
    json.dump(dict(zip(map(str, sample), prompts)), open(out / "captions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("приклади підписів:", *prompts[:3], sep="\n  ")

    # текстові ознаки кожного опису
    load = lambda cls, sub: cls.from_pretrained(MODEL_ID, subfolder=sub, torch_dtype=DTYPE).to(device)
    tok = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = load(CLIPTextModel, "text_encoder")
    with torch.no_grad():
        embs = []

        # перетворюємо кожен промпт на числові ознаки, які розуміє unet
        for pr in prompts:
            ids = tok(pr, padding="max_length", max_length=tok.model_max_length,
                      truncation=True, return_tensors="pt").input_ids.to(device)
            embs.append(text_encoder(ids)[0])
    del text_encoder
    torch.cuda.empty_cache()

    # LoRA
    vae, unet = load(AutoencoderKL, "vae"), load(UNet2DConditionModel, "unet") # vae стискає картини, unet вчиться прибирати шум
    scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    unet.enable_gradient_checkpointing()
    unet.train()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-2)

    # перетворення картин: збільшення, випадкова вирізка, віддзеркалення, нормалізація
    tf = transforms.Compose([transforms.Resize(RESIZE), transforms.RandomCrop(IMG_SIZE),
                             transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])
    loader = DataLoader(list(zip(sample, embs)), batch_size=1, shuffle=True,
                        collate_fn=lambda b: (tf(open_rgb(b[0][0])).unsqueeze(0), b[0][1]))

    step, micro, loss_sum, t0 = 0, 0, 0.0, time.time()
    while step < args.steps:
        for x, text_emb in loader:
            with torch.no_grad():
                latents = vae.encode(x.to(device, dtype=DTYPE)).latent_dist.sample() * vae.config.scaling_factor # картина у стисненому вигляді
            noise = torch.randn_like(latents)
            t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device)
            with torch.autocast("cuda", dtype=DTYPE):
                pred = unet(scheduler.add_noise(latents, noise, t), t, text_emb).sample # unet намагається вгадати доданий шум
            loss = F.mse_loss(pred.float(), noise.float()) / ACCUM # помилка між вгаданим і справжнім шумом
            loss.backward()
            loss_sum += loss.item()
            micro += 1
            if micro % ACCUM:
                continue

            torch.nn.utils.clip_grad_norm_(params, 1.0) # обмежуємо градієнти для стабільності
            opt.step() # оновлюємо ваги LoRA
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                speed = step / (time.time() - t0)
                print(f"[{step:>5}/{args.steps}] loss {loss_sum / 50:.4f}  {speed:.2f} step/s  "
                      f"залишилось {int((args.steps - step) / speed // 60)} хв")
                loss_sum = 0.0
            if args.save_every and step % args.save_every == 0 and step < args.steps:
                save_lora(unet, out / f"step_{step}")
            if step >= args.steps:
                break

    save_lora(unet, out)
    print(f"збережено: {out}")
    export_lora(args.top, slug)
    del unet, vae
    torch.cuda.empty_cache()


def cmd_train(args):
    """Команда train: готує списки картин по художниках і навчає LoRA для вибраних"""
    slugs = load_slugs(args.top)
    paintings = load_paintings(args.top, slugs)
    # навчаємо окремий адаптер для кожного вибраного художника
    for slug in pick_artists(args.artist, slugs):
        train_artist(slug, paintings[slug], torch.device("cuda"), args)

def cmd_prepare(args):
    """Команда prepare: один раз зберігає всі потрібні моделі"""
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    print("Stable Diffusion 1.5 (кілька ГБ)...")
    StableDiffusionPipeline.from_pretrained(HUB["sd15"], safety_checker=None, requires_safety_checker=False).save_pretrained(BASE_DIR / "sd15")
    print("ControlNet...")
    ControlNetModel.from_pretrained(HUB["controlnet"]).save_pretrained(BASE_DIR / "controlnet")
    print("BLIP...")
    BlipProcessor.from_pretrained(HUB["blip"]).save_pretrained(BASE_DIR / "blip")
    BlipForConditionalGeneration.from_pretrained(HUB["blip"]).save_pretrained(BASE_DIR / "blip")
    print("CLIP...")
    CLIPProcessor.from_pretrained(HUB["clip"]).save_pretrained(BASE_DIR / "clip")
    CLIPModel.from_pretrained(HUB["clip"]).save_pretrained(BASE_DIR / "clip")
    print("DINOv2 (код для класифікатора)...")
    torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitb14", pretrained=False, trust_repo=True)
    shutil.copytree(Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main", DINO_REPO, dirs_exist_ok=True)
    print(f"готово: {BASE_DIR}")

def cmd_export(args):
    """Команда export: копіює вже навчені LoRA вибраних художників"""
    for slug in pick_artists(args.artist, load_slugs(args.top)):
        export_lora(args.top, slug)

@torch.no_grad()
def cmd_stylize(args):
    """Команда stylize: перемальовує фото під стиль кожного вибраного художника й зберігає найкращий варіант"""
    device = torch.device("cuda")
    artists = pick_artists(args.artist, load_slugs(args.top))
    artists = [a for a in artists if (weights_dir(args.top, a, args.ckpt) / LORA_FILE).exists()] # лише ті, для кого є навчений адаптер
    if not artists:
        sys.exit("немає навченого адаптера: спочатку запустіть train")

    hints = json.load(open(HINTS_JSON, encoding="utf-8")) if HINTS_JSON.exists() else {}
    hint_for = (lambda s: hints.get(s, "")) if args.hints == "manual" else (lambda s: "")

    clf, clf_slugs, clf_tf = load_classifier(args.top, device) # класифікатор лише перевіряє результат
    photo = load_photo(args.input)
    caption = caption_images([photo], device)[0] # опис змісту фото
    print(f"опис фото: {caption}")
    clip, cproc = load_clip(device)
    edges = Image.fromarray(cv2.Canny(np.array(photo), *CANNY)).convert("RGB")
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        MODEL_ID, controlnet=ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=torch.float16),
        torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False,
    ).to(device)

    out_dir = ROOT / "stylized"
    out_dir.mkdir(exist_ok=True)

    # стилізуємо фото окремо під кожного художника
    for slug in artists:
        print(f"\n{slug}")
        hint = hint_for(slug)
        print(f"підказка ({args.hints}): {hint or '-'}")
        weights = weights_dir(args.top, slug, args.ckpt) # фінальні ваги або проміжний чекпойнт
        print(f"LoRA: {weights}")
        pipe.load_lora_weights(str(weights))

        # генеруємо варіанти для всіх комбінацій сили перемальовування та сили LoRA
        combos = [(s, sc) for sc in LORA_SCALES for s in STRENGTHS]
        imgs = [pipe(prompt=prompt_for(slug, caption, hint), negative_prompt=NEGATIVE,
                     image=photo, control_image=edges, controlnet_conditioning_scale=CONTROL_SCALE,
                     control_guidance_end=CONTROL_END, cross_attention_kwargs={"scale": sc},
                     strength=s, num_inference_steps=STEPS, generator=torch.Generator(device).manual_seed(SEED)).images[0]
                for s, sc in combos]
        pipe.unload_lora_weights()

        p_clf = classify(clf, clf_tf, imgs, device)[:, clf_slugs.index(slug)] # ймовірність того, що класифікатор впізнає цього художника
        proto_file = proto_path(args.top, slug)
        proto = torch.load(proto_file) if proto_file.exists() else None
        sims = (clip_embed(clip, cproc, imgs) @ proto).tolist() if proto is not None else [0.0] * len(imgs) # CLIP-схожість на картини художника
        cands = [{"strength": s, "scale": sc, "img": im, "p": p.item(), "clip": cs, "sim": layout_similarity(photo, im)}
                 for (s, sc), im, p, cs in zip(combos, imgs, p_clf, sims)]
        
        key = (lambda c: c["clip"] + LAYOUT_WEIGHT * c["sim"]) if proto is not None else (lambda c: c["p"])
        ok = [c for c in cands if c["sim"] >= MIN_LAYOUT] or [max(cands, key=lambda c: c["sim"])]
        best = max(ok, key=key)

        print(f"{'strength':>9}{'lora':>6}{'CLIP':>7}{'P(цілі)':>9}{'композиція':>12}")
        
        # виводимо таблицю показників усіх варіантів і позначаємо обраний
        for c in cands:
            print(f"{c['strength']:>9g}{c['scale']:>6g}{c['clip']:>7.3f}{c['p'] * 100:>8.1f}%{c['sim']:>12.2f}"
                  f"{'  <- обрано' if c is best else ''}")
        tag = (f"_step{args.ckpt}" if args.ckpt else "") + ("_hints" if args.hints == "manual" else "_nohints")
        file = out_dir / f"{Path(args.input).stem}_{slug}{tag}.jpg"
        best["img"].save(file, quality=95)
        print(f"збережено: {file}")


def main():
    parser = argparse.ArgumentParser(description="Stable Diffusion + LoRA: стилізація під художника")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("stylize", cmd_stylize), ("export", cmd_export)):
        p = sub.add_parser(name)
        p.add_argument("--artist", default="all" if name != "train" else None, required=name == "train")
        p.add_argument("--top", choices=["top10", "top25", "all", "ukr"], default="top10")
        if name == "train":
            p.add_argument("--steps", type=int, default=500)
            p.add_argument("--save-every", type=int, default=100)
        elif name == "stylize":
            p.add_argument("--input", required=True)
            p.add_argument("--ckpt", type=int, default=None)
            p.add_argument("--hints", choices=["manual", "none"], default="manual")
        p.set_defaults(fn=fn)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
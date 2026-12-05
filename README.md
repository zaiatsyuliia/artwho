# ArtWho
Веб-додаток для визначення художника й художнього стилю картин та перенесення стилю художника на фото.

## Вимоги
Windows, Node.js, Python 3.11. Для перенесення стилю потрібна відеокарта NVIDIA з CUDA (визначення художника й стилю працює і на CPU).

## Встановлення
1. Клонуйте репозиторій:
```
git clone https://github.com/zaiatsyuliia/artwho.git
```
2. Встановіть залежності:
```
npm install
pip install -r requirements.txt
```
3. Запустіть сервер:
```
node app.js
```
або
```
npm start
```
4. Відкрийте у браузері: http://localhost:3001

Моделі CLIP, DINOv2, Stable Diffusion, ControlNet і BLIP завантажуються автоматично при першому запуску.

Модель українських художників (~330МБ) потрібно завантажити самостійно:
[модель](https://drive.google.com/file/d/1sc1FqhJjhTb0v-spXmMLXW6qSVTI5vBn/view) та покласти цей файл `best_artist_model.pt` у папку `model/ukr/`.

## Використання

Початковий вигляд сайту:
<img width="1033" height="270" alt="image" src="https://github.com/user-attachments/assets/b256b8ec-6483-4d0f-993c-b272949debc2" />

### Визначення художника і стилю

1. Оберіть вкладку **Художник**, модель (*All* або *Укр*) і завантажте зображення:
<img width="340" height="53" alt="image" src="https://github.com/user-attachments/assets/10d3611b-9af8-4ed7-ab26-7e5cb3907e20" />
<img width="152" height="50" alt="image" src="https://github.com/user-attachments/assets/27a89924-9566-4ffe-b4f6-621978bb9bdf" />

<img width="762" height="560" alt="image" src="https://github.com/user-attachments/assets/8f9233e6-778f-45b9-8816-34a91f74b35d" />

2. Натисніть *Визначити художника і стиль*:
<img width="491" height="413" alt="image" src="https://github.com/user-attachments/assets/64faa272-19d8-4a36-99e9-6ab32ee2906d" />

3. Перегляньте топ-5 художників та топ-5 стилів:
<img width="310" height="411" alt="image" src="https://github.com/user-attachments/assets/b3aad792-725a-4da3-a80f-07d1dc397dc0" />

### Перенесення стилю

1. Оберіть вкладку **Перенесення стилю**, модель (*All* або *Укр*) і завантажте фото:
<img width="752" height="577" alt="image" src="https://github.com/user-attachments/assets/b3665706-dccc-4437-9a1e-928807c0919a" />

2. Виберіть художника зі списку (конкретної моделі):
<img width="548" height="420" alt="image" src="https://github.com/user-attachments/assets/2e5f6b1e-1c0c-4e37-9bb8-89bf3d0625ce" />

3. Натисніть *Перетворити*:
<img width="480" height="450" alt="image" src="https://github.com/user-attachments/assets/e6e329af-d9ab-4cb0-88ea-ed1a99575f8b" />

## Структура проєкту
```
├── dataset_preparation/   # підготовка списків художників і датасету
├── model/
│   ├── all/               # модель для всіх художників
│   ├── styles/            # модель для стилів
│   ├── top10/             # модель для топ-10 художників
│   ├── top25/             # модель для топ-25 художників
│   ├── transfer_style/    # LoRA для перенесення стилю
│   └── ukr/               # модель для українських художників
├── app.js                 # сервер
├── art.js                 # логіка інтерфейсу
├── art_style.css          # стилі
├── evaluate_artists.py    # оцінка моделей
├── index.html             # веб-сторінка
├── package.json           # залежності Node.js
├── requirements.txt       # залежності
├── style_lora.py          # перенесення стилю
├── train_artists.py       # навчання моделі художників
├── train_styles_clip.py   # визначення стилю
├── train_ukr_artists.py   # навчання моделі українських художників
└── translations.json      # переклади назв художників і стилів
```

## Можливості
- Визначення художника за картиною
- Визначення українських художників
- Визначення стилю картини
- Перенесення стилю художника на фото

## Моделі
- EfficientNet-B3 для класифікації художників
- DINOv2 для українських художників
- CLIP для визначення стилю
- Stable Diffusion + ControlNet + LoRA для перенесення стилю

## Примітка
Якщо ви захочете самостійно натренувати моделі, потрібно ~75ГБ вільного місця (датасети WikiArt і Kaggle, кеші й чекпоінти і LoRa) та відеокарта NVIDIA з CUDA. 

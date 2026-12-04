const express = require('express');
const multer = require('multer');
const cors = require('cors');
const path = require('path');
const fs = require('fs');
const os = require('os');
const crypto = require('crypto');
const { spawn } = require('child_process');

const app = express();
const PORT = 3001;
const ROOT = __dirname;

// Python-скрипти, які запускає сервер
const EVALUATE_SCRIPT = path.join(ROOT, 'evaluate_artists.py');
const STYLE_SCRIPT = path.join(ROOT, 'train_styles_clip.py');
const LORA_SCRIPT = path.join(ROOT, 'style_lora.py');
// запускає style_lora із випадковим SEED, не змінюючи сам файл
const SEED_LAUNCHER = 'import sys, style_lora; style_lora.SEED = int(sys.argv.pop(1)); style_lora.main()';

// перенесення стилю працює лише з моделями all та ukr
const TRANSFER_MODELS = ['all', 'ukr'];
const ALLOWED_MODELS = ['top10', 'top25', ...TRANSFER_MODELS];

const WORK_DIR = 'D:/wikiart';
const UKR_DIR = path.join(WORK_DIR, 'ukrartists');
const TRANSFER_DIR = path.join(ROOT, 'model', 'transfer_style');
const STYLIZED_DIR = path.join(ROOT, 'stylized');
const LORA_FILE = 'pytorch_lora_weights.safetensors';

// українські назви художників і стилів беруться лише з цього файлу
const TR_FILE = path.join(ROOT, 'translations.json');

app.use(cors());
// налаштування відкриваються лише за прямою адресою /settings
app.get('/settings', (req, res) => res.sendFile(path.join(ROOT, 'index.html')));
app.use(express.static(ROOT));

const upload = multer({
  dest: os.tmpdir(),
  limits: { fileSize: 20 * 1024 * 1024 },
  fileFilter: (req, file, cb) =>
    file.mimetype.startsWith('image/') ? cb(null, true) : cb(new Error('Only image files are allowed')),
});

const readJson = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const slugToName = slug => slug.split('-').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
const normalize = name => name.toLowerCase().replace(/[\s_-]+/g, ' ').trim();

/** Повертає українську назву з translations.json або саму назву, якщо перекладу немає */
function toUk(name) {
  try {
    const tr = JSON.parse(fs.readFileSync(TR_FILE, 'utf8').replace(/^\uFEFF/, ''));
    const key = Object.keys(tr).find(k => normalize(k) === normalize(name));
    return (key && tr[key]) || name; // немає перекладу: лишаємо як є
  } catch (err) {
    console.warn(`[translations] ${err.message}`);
    return name;
  }
}

/** Повертає slug-и художників моделі */
function loadSlugs(model) {
  if (model === 'ukr') {
    if (!fs.existsSync(UKR_DIR)) return [];
    return fs.readdirSync(UKR_DIR, { withFileTypes: true }).filter(d => d.isDirectory()).map(d => d.name).sort();
  }
  const list = model === 'all'
    ? readJson(path.join(ROOT, 'dataset_preparation', 'all_artists.json')).artists
    : readJson(path.join(ROOT, 'dataset_preparation', 'top_artists.json'))[model];
  return [...new Set(list.map(e => e.slug))];
}

// LoRA готова, якщо лежить у model/transfer_style
const hasLora = (model, slug) =>
  fs.existsSync(path.join(TRANSFER_DIR, model, slug, LORA_FILE)) ||
  fs.existsSync(path.join(WORK_DIR, `lora_${model}`, slug, LORA_FILE));

function runPython(script, args, timeout, seed = null) {
  const pyArgs = seed === null ? [script, ...args] : ['-c', SEED_LAUNCHER, String(seed), ...args];
  console.log(`[python] py -3.11 ${pyArgs.join(' ')}`);
  return new Promise((resolve, reject) => {
    const proc = spawn('py', ['-3.11', ...pyArgs], {
      cwd: ROOT,
      timeout,
      env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
    });
    let stdout = '', stderr = '';
    proc.stdout.setEncoding('utf8').on('data', d => { stdout += d; });
    proc.stderr.setEncoding('utf8').on('data', d => { stderr += d; });
    proc.on('error', err => reject(new Error(`Failed to start Python: ${err.message}`)));
    proc.on('close', (code, signal) => {
      if (stderr) console.warn('[python] stderr:', stderr.slice(-1500));
      resolve({ code, signal, stdout, stderr });
    });
  });
}

async function run(res, ...args) {
  const r = await runPython(...args);
  if (r.code === 0) return r;
  res.status(r.signal ? 504 : 500).json({
    error: r.signal ? 'Перевищено час очікування' : `Python exited with code ${r.code}`,
    detail: r.stderr.slice(-600),
  });
  return null;
}

/** Розбирає вивід Python на передбачення */
function parseOutput(raw) {
  const predictions = raw.split('\n')
    .map(l => l.trim().match(/^\d+\.\s+(.+?)\s+([\d.]+)%\s*$/))
    .filter(Boolean)
    .map(m => ({ artist: toUk(m[1].trim()), confidence: parseFloat(m[2]) / 100 }));
  return { predictions };
}

/** Зберігає завантажене фото з розширенням */
async function withUpload(req, res, handler) {
  if (!req.file) return res.status(400).json({ error: 'No image uploaded.' });
  let tmp;
  try {
    const ext = (req.file.mimetype.split('/')[1] || 'jpg').replace(/[^a-z0-9]/gi, '') || 'jpg';
    tmp = `${req.file.path}.${ext}`;
    await fs.promises.rename(req.file.path, tmp);
    await handler(tmp);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: err.message });
  } finally {
    fs.unlink(tmp || req.file.path, () => {});
  }
}

// художник: top10 / top25 / all / ukr
app.post('/predict', upload.single('image'), (req, res) => withUpload(req, res, async tmp => {
  const model = req.body.model || 'top10';
  if (!ALLOWED_MODELS.includes(model)) return res.status(400).json({ error: `Unknown model: ${model}` });
  const r = await run(res, EVALUATE_SCRIPT, ['--top', model, '--predict', tmp], 120_000);
  if (r) res.json(parseOutput(r.stdout));
}));

// стиль картини
app.post('/predict-style', upload.single('image'), (req, res) => withUpload(req, res, async tmp => {
  const r = await run(res, STYLE_SCRIPT, ['--predict', tmp], 180_000);
  if (r) res.json(parseOutput(r.stdout));
}));

// художники, для яких вже є навчена LoRA
app.get('/artists', (req, res) => {
  const model = req.query.model || 'all';
  if (!TRANSFER_MODELS.includes(model)) return res.status(400).json({ error: `Unknown model: ${model}` });
  try {
    const artists = loadSlugs(model)
      .filter(slug => hasLora(model, slug))
      .map(slug => ({ slug, name: toUk(slugToName(slug)) }))
      .sort((a, b) => a.name.localeCompare(b.name, 'uk'));
    res.json({ artists });
  } catch (err) {
    console.error('[artists]', err);
    res.status(500).json({ error: err.message });
  }
});

let stylizeBusy = false;

// готові зображення живуть у пам'яті недовго й видаляються за таймером
const RESULT_TTL = 20 * 60_000;
const results = new Map();

app.get('/result/:id', (req, res) => {
  const buf = results.get(req.params.id);
  if (!buf) return res.status(404).end();
  res.set('Cache-Control', 'no-store').type('jpeg').send(buf);
});

// перенесення стилю
app.post('/stylize', upload.single('image'), (req, res) => withUpload(req, res, async tmp => {
  const model = req.body.model || 'all';
  const { artist } = req.body;
  const hints = req.body.hints === 'none' ? 'none' : 'manual';

  if (!TRANSFER_MODELS.includes(model)) return res.status(400).json({ error: `Unknown model: ${model}` });
  // художник має бути зі списку моделі, щоб у скрипт не потрапило довільне значення
  if (!artist || !loadSlugs(model).includes(artist) || !hasLora(model, artist)) {
    return res.status(400).json({ error: 'Невідомий художник або LoRA ще не навчена.' });
  }
  if (stylizeBusy) return res.status(429).json({ error: 'Зараз виконується інша стилізація, спробуйте за хвилину.' });

  stylizeBusy = true;
const fileName = `${path.parse(tmp).name}_${artist}_${hints === 'manual' ? 'hints' : 'nohints'}.jpg`;
  const outFile = path.join(STYLIZED_DIR, fileName);
  try {
    // випадковий seed лише на запит користувача, інакше лишається SEED зі style_lora.py
    const seed = req.body.seed === 'random' ? crypto.randomInt(0, 2 ** 32) : null;
    const args = ['stylize', '--input', tmp, '--artist', artist, '--top', model, '--hints', hints];
    const r = await run(res, LORA_SCRIPT, args, 20 * 60_000, seed);
    if (!r) return;

    if (!fs.existsSync(outFile)) {
      return res.status(500).json({ error: 'Результат не знайдено', detail: r.stdout.slice(-600) });
    }
    const buf = await fs.promises.readFile(outFile);
    // результат тримаємо лише в пам'яті сервера, на диск він не потрапляє
    const id = crypto.randomUUID();
    results.set(id, buf);
    setTimeout(() => results.delete(id), RESULT_TTL).unref();
    res.json({ url: `/result/${id}`, artist: toUk(slugToName(artist)) });
  } finally {
    fs.unlink(outFile, () => {}); // видаляємо результат за будь-якого завершення
    stylizeBusy = false;
  }
}));

app.get('/health', (req, res) => res.json({ status: 'ok', port: PORT }));

app.listen(PORT, () => console.log(`\n  Art running at http://localhost:${PORT}\n`));
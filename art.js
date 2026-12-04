const API = '';
const TRANSFER_MODELS = ['all', 'ukr'];

// налаштування зберігаються в браузері й редагуються на /settings
const DEFAULTS = { hints: true, randomSeed: false, top10: false, top25: false };
const loadSettings = () => {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem('artSettings')) }; }
  catch { return { ...DEFAULTS }; }
};

// режими: художник і стиль, перенесення стилю
const MODES = {
  artist: {
    title: 'Ідентифікувати картину за художником та стилем',
    button: 'Визначити художника і стиль',
    busy: 'Визначаємо…',
    endpoint: '/predict',
  },
  transfer: {
    title: 'Перенести стиль художника на зображення',
    button: 'Перетворити',
    busy: 'Стилізуємо (кілька хвилин)…',
    endpoint: '/stylize',
  },
};

const $ = id => document.getElementById(id);
const $$ = sel => [...document.querySelectorAll(sel)];

let file = null, model = 'top10', mode = 'artist', artistsOk = false, settings = loadSettings();

const canRun = () => !!file && (mode !== 'transfer' || artistsOk);
// вкладка доступна, якщо вона підходить режиму й не вимкнена в налаштуваннях
const allowed = m => (mode !== 'transfer' || TRANSFER_MODELS.includes(m)) && settings[m] !== false;
const hide = () => ['results', 'transferResult', 'errorBox'].forEach(id => { $(id).style.display = 'none'; });
const showError = msg => { $('errorMsg').textContent = msg; $('errorBox').style.display = 'block'; };

/** Показує лише доступні вкладки моделей і позначає вибрану */
function refreshTabs() {
  const tabs = $$('.tab');
  tabs.forEach(t => { t.style.display = allowed(t.dataset.model) ? '' : 'none'; });
  // якщо вибрана вкладка зникла, беремо першу доступну
  if (!allowed(model)) model = tabs.find(t => allowed(t.dataset.model)).dataset.model;
  tabs.forEach(t => t.classList.toggle('active', t.dataset.model === model));
  $('modelBadge').style.display = mode === 'transfer' ? 'none' : '';
  $('modelBadge').innerHTML = `Модель: <strong>${model}</strong>`;
}

/** Перемикає режим */
function setMode(m) {
  mode = m;
  $$('.mode').forEach(b => b.classList.toggle('active', b.dataset.mode === m));
  $('pageTitle').textContent = MODES[m].title;
  $('transferOptions').style.display = m === 'transfer' ? 'flex' : 'none';
  setLoading(false);
  refreshTabs();
  hide();
  if (m === 'transfer') loadArtists();
}

/** Вмикає або вимикає стан очікування кнопки */
function setLoading(on) {
  $('predictBtn').disabled = on || !canRun();
  document.querySelector('.btn-text').textContent = on ? MODES[mode].busy : MODES[mode].button;
  $('btnSpinner').style.display = on ? 'inline-block' : 'none';
}

/** Завантажує зі сервера список художників із навченою LoRA для вибраної моделі */
async function loadArtists() {
  const select = $('artistSelect');
  artistsOk = false;
  select.disabled = true;
  select.innerHTML = '<option>Завантаження…</option>';
  $('predictBtn').disabled = true;
  try {
    const res = await fetch(`${API}/artists?model=${model}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Помилка сервера ${res.status}`);
    artistsOk = data.artists.length > 0;
    select.innerHTML = artistsOk
      ? data.artists.map(a => `<option value="${a.slug}">${a.name}</option>`).join('')
      : '<option>Немає навчених LoRA</option>';
    select.disabled = !artistsOk;
  } catch (err) {
    select.innerHTML = '<option>Помилка завантаження</option>';
    showError(err.message);
  }
  $('predictBtn').disabled = !canRun();
}

/** Запам'ятовує вибране фото й показує його попередній перегляд */
function setFile(f) {
  file = f;
  $('previewImg').src = f ? URL.createObjectURL(f) : '';
  $('dropArea').style.display = f ? 'none' : 'flex';
  $('previewArea').style.display = f ? 'flex' : 'none';
  if (!f) $('fileInput').value = '';
  $('predictBtn').disabled = !canRun();
  hide();
}

$$('.mode').forEach(b => { b.onclick = () => setMode(b.dataset.mode); });
$$('.tab').forEach(t => {
  t.onclick = () => {
    model = t.dataset.model;
    refreshTabs();
    hide();
    if (mode === 'transfer') loadArtists(); // у кожної моделі свій список художників
  };
});

const zone = $('uploadZone');
$('dropArea').onclick = () => $('fileInput').click();
$('fileInput').onchange = e => e.target.files[0] && setFile(e.target.files[0]);
$('clearBtn').onclick = () => setFile(null);
zone.ondragover = e => { e.preventDefault(); zone.classList.add('drag-over'); };
zone.ondragleave = () => zone.classList.remove('drag-over');
zone.ondrop = e => {
  e.preventDefault();
  zone.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f?.type.startsWith('image/')) setFile(f);
};

$('toggleBtn').onclick = () => {
  const open = $('resultDetails').style.display === 'none';
  $('resultDetails').style.display = open ? 'flex' : 'none';
  $('toggleBtn').textContent = open ? '▲ Сховати результати' : '▼ Детальні результати';
};

$('predictBtn').onclick = async () => {
  if (!canRun()) return;
  const m = mode;
  const fd = new FormData();
  fd.append('image', file);
  fd.append('model', model);
  if (m === 'transfer') {
    const s = loadSettings();
    fd.append('artist', $('artistSelect').value);
    fd.append('hints', s.hints ? 'manual' : 'none');
    fd.append('seed', s.randomSeed ? 'random' : 'fixed');
  }
  setLoading(true);
  hide();

  try {
    const post = ep => fetch(API + ep, { method: 'POST', body: fd });
    // у режимі художника паралельно визначаємо й стиль
    const style = m === 'artist' ? post('/predict-style').then(r => (r.ok ? r.json() : null)).catch(() => null) : null;
    const res = await post(MODES[m].endpoint);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Помилка сервера ${res.status}`);
    const styleData = await style;
    if (m !== mode) return; 
    if (m === 'transfer') renderTransfer(data);
    else renderResults(data, styleData);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
};

/** Показує головного художника, стиль і таблиці детальних результатів */
function renderResults({ predictions: preds = [] }, styleData) {
  const style = styleData?.predictions?.[0];
  $('topArtist').textContent = preds[0]?.artist ?? '—';
  $('styleRow').style.display = style ? '' : 'none';
  if (style) $('topStyle').textContent = `${style.artist} (${(style.confidence * 100).toFixed(1)}%)`;
  $('resultDetails').style.display = 'none';
  $('toggleBtn').textContent = '▼ Детальні результати';
  fillRows($('resultGrid'), preds);
  fillRows($('styleGrid'), styleData?.predictions ?? []);
  $('styleHeading').style.display = styleData ? '' : 'none';
  $('results').style.display = 'block';
}

/** Показує рядки детальних результатів */
function fillRows(container, items) {
  container.innerHTML = '';
  items.forEach((p, i) => {
    const row = document.createElement('div');
    row.className = `result-row${i === 0 ? ' top' : ''}`;
    row.innerHTML = `
      <span class="result-rank">${i + 1}</span>
      <div class="result-bar-wrap">
        <div class="result-bar" style="width:0%"></div>
        <span class="result-label">${p.artist}</span>
      </div>
      <span class="result-pct">${(p.confidence * 100).toFixed(1)}%</span>`;
    container.appendChild(row);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      row.querySelector('.result-bar').style.width = Math.max(2, p.confidence * 100).toFixed(1) + '%';
    }));
  });
}

/** Показує результат перенесення стилю й посилання на завантаження */
function renderTransfer({ url, artist }) {
  const src = `${API}${url}?t=${Date.now()}`;
  $('transferArtist').textContent = artist;
  $('afterImg').src = src;
  $('downloadLink').href = src;
  $('transferResult').style.display = 'block';
}

/** Сторінка /settings: ховає основний вигляд і показує налаштування */
function initSettingsPage() {
  ['modes', 'modelTabs', 'mainView'].forEach(id => { $(id).style.display = 'none'; });
  $('settingsView').style.display = '';
  $('backLink').style.display = '';

  const keys = Object.keys(DEFAULTS), note = $('savedNote'), saved = loadSettings();
  keys.forEach(k => {
    $(k).checked = saved[k];
    // зміна будь-якого прапорця одразу зберігається в браузері
    $(k).onchange = () => {
      localStorage.setItem('artSettings', JSON.stringify(Object.fromEntries(keys.map(x => [x, $(x).checked]))));
      note.classList.add('show');
      clearTimeout(note.timer);
      note.timer = setTimeout(() => note.classList.remove('show'), 1200);
    };
  });
}

// налаштування змінили в іншій вкладці браузера
addEventListener('storage', e => {
  if (e.key !== 'artSettings') return;
  settings = loadSettings();
  const before = model;
  refreshTabs();
  if (model !== before) {
    hide();
    if (mode === 'transfer') loadArtists();
  }
});

refreshTabs();
if (/^\/settings\/*$/.test(location.pathname)) initSettingsPage();
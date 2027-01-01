import { fetchWaveform } from './request.js?v=1';
import { Plot } from './charts.js';
import { TimeView, decodeFull } from './timeline.js?v=2';
import { orbit } from './orbit.js?v=3';

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const spec = {
  BBH: {
    name: 'Binary black holes|双黑洞',
    tint: '#71e6fa',
    cap: [0.6, 0.6],
    m: [10, 1e9],
    q: [1, 6],
    initial: [60, 4, 0.19, 0.53, -0.2, 0.1, 0.13, 0.22, -0.2, 0, 0, 100, 79, 40, 39, 0],
  },
  BNS: {
    name: 'Binary neutron stars|双中子星',
    tint: '#b8a9ff',
    cap: [0.2, 0.2],
    m: [2, 4],
    q: [1, 1.5],
    initial: [2.795, 1.15, 0.19, -0.16, 0.09, 0.05, -0.14, 0.1, 0.05, 310, 690, 100, 79, 40, 48, 0],
  },
  NSBH: {
    name: 'Neutron star–black hole|中子星与黑洞',
    tint: '#ffbd84',
    cap: [0.6, 0.2],
    m: [3.5, 12],
    q: [1.25, 5],
    initial: [6.3, 3.5, 0.18, 0.46, -0.25, 0.1, 0.12, 0.09, -0.055, 0, 650, 100, 79, 40, 34, 0],
  },
};
const keys = [
  'mass',
  'q',
  'e',
  's1x',
  's1y',
  's1z',
  's2x',
  's2y',
  's2z',
  'lambda1',
  'lambda2',
  'distance',
  'inclination',
  'azimuth',
  'polarization',
  'z',
];
const spins = keys.slice(3, 9);
const draftFor = (source, row = spec[source].initial) => Object.fromEntries(keys.map((k, i) => [k, row[i]]));
// Keep only the last successful result of each family in this tab.
const recent = new Map();
const memory = Object.fromEntries(Object.keys(spec).map((s) => [s, draftFor(s)]));
const pretty = (v, n = 6) => (Number.isFinite(v) ? Number(v.toPrecision(n)).toString() : '—');
const clamp = (n, l, h) => Math.min(h, Math.max(l, n));
const api =
  location.hostname === '127.0.0.1' || location.hostname === 'localhost'
    ? '/v1'
    : 'https://ursa-api.sunmcp.xyz/v1';
const plot = $$('.plot').map((el) => new Plot(el)),
  timeView = new TimeView(),
  setOrbit = orbit($('#sky'), $('#pause'));
const fromLocation = () =>
  Object.hasOwn(spec, location.hash.slice(1).toUpperCase()) ? location.hash.slice(1).toUpperCase() : 'BBH';
let source = fromLocation(),
  parts = false,
  view = 'time',
  request = null,
  pendingParams = null,
  pinned = null,
  shown = null,
  draft = null;
let zh = navigator.language.toLowerCase().startsWith('zh');
try {
  zh = { en: false, zh: true }[localStorage.getItem('ursa.language')] ?? zh;
} catch {}
const t = (str) => str.split('|')[zh ? 1 : 0] ?? str;
const txt = (s, value) => ($(s).textContent = value);
const input = (k) => $('#v-' + k);
const number = (k) => input(k).valueAsNumber;
const fields = new Map();
const title = (k, x) => {
  k.title = x;
  k.setAttribute('aria-label', x);
};
const between = (x, l, h) => Number.isFinite(x) && x >= l && x <= h;
const chi = (p) =>
  Math.max(Math.hypot(p.s1x, p.s1y), ((3 * p.q + 4) / (4 * p.q + 3) / p.q) * Math.hypot(p.s2x, p.s2y));

function field(parent, key, label, unit, value, min, max, opts = {}) {
  const el = document.createElement('div');
  el.className = 'field';
  el.innerHTML =
    '<label for="v-' +
    key +
    '">' +
    t(label) +
    '</label>' +
    '<div class="box"><input id="v-' +
    key +
    '" type="number" step="any" inputmode="decimal" required><span>' +
    unit +
    '</span></div>' +
    '<small></small>';
  parent.append(el);
  const box = input(key);
  box.value = pretty(value, 14);
  const item = { el, box, min, max, opts, label: t(label) };
  fields.set(key, item);
  if (opts.slider) {
    const r = document.createElement('input');
    r.type = 'range';
    r.min = 0;
    r.max = 10000;
    r.step = 1;
    r.setAttribute('aria-label', t(label));
    item.slider = r;
    el.append(r);
    r.oninput = () => {
      const u = r.valueAsNumber / 10000,
        lo = item.min,
        hi = item.max;
      const n = opts.log ? lo * (hi / lo) ** u : lo + (hi - lo) * u;
      box.value = String(u === 0 ? lo : u === 1 ? hi : clamp(Number(n.toPrecision(5)), lo, hi));
      update();
    };
  }
  range(key, min, max);
  box.oninput = update;
}
function range(k, lo, hi) {
  const it = fields.get(k);
  it.min = lo;
  it.max = hi;
  const { box, el, opts, slider } = it;
  if (k !== 'distance' && Number.isFinite(lo)) box.min = lo;
  if (k !== 'distance' && Number.isFinite(hi)) box.max = hi;
  const show = (x) => (x === 1e9 ? '10⁹' : pretty(x, 7));
  el.querySelector('small').textContent = opts.note ?? (lo === hi ? show(lo) : show(lo) + ' – ' + show(hi));
  if (slider) {
    const val = box.valueAsNumber;
    slider.disabled = lo >= hi;
    const progress =
      hi > lo && Number.isFinite(val)
        ? opts.log
          ? Math.log(Math.max(lo, val) / lo) / Math.log(hi / lo)
          : (val - lo) / (hi - lo)
        : 0;
    slider.value = 10000 * clamp(progress, 0, 1);
    slider.style.setProperty('--pct', slider.value / 100 + '%');
    slider.setAttribute('aria-valuetext', show(val));
  }
}
function build() {
  const p = memory[source],
    s = spec[source];
  const bh = source === 'BBH',
    ns = source === 'BNS';
  fields.clear();
  for (const sel of ['#masses', '#common', '#spinFields', '#tidalFields', '#viewFields'])
    $(sel).replaceChildren();
  document.documentElement.style.setProperty('--accent', s.tint);
  $$('[data-source]').forEach((b) => {
    b.setAttribute('aria-pressed', String(b.dataset.source === source));
    title(b, b.dataset.source + ' · ' + t(spec[b.dataset.source].name));
  });
  txt('#swap span', parts ? t('Use M, q|切换到 M、q') : t('Use m₁, m₂|切换到 m₁、m₂'));
  if (parts) {
    field(
      $('#masses'),
      'm1',
      source === 'NSBH' ? 'Black hole m₁|黑洞 m₁' : 'Primary m₁|主星 m₁',
      'M☉',
      (p.mass * p.q) / (1 + p.q),
      0,
      1e9,
      { slider: true, log: bh },
    );
    field(
      $('#masses'),
      'm2',
      source === 'NSBH' ? 'Neutron star m₂|中子星 m₂' : 'Secondary m₂|伴星 m₂',
      'M☉',
      p.mass / (1 + p.q),
      0,
      1e9,
      { slider: true, log: bh },
    );
  } else {
    field($('#masses'), 'mass', 'Total mass M|总质量 M', 'M☉', p.mass, ...s.m, { slider: true, log: bh });
    field($('#masses'), 'q', 'Mass ratio q|质量比 q', '', p.q, ...s.q, { slider: true });
  }
  field($('#common'), 'e', 'Eccentricity e|轨道偏心率 e', '', p.e, 0, 0.2, { slider: true });
  field($('#common'), 'distance', 'Luminosity distance|光度距离', 'Mpc', p.distance, 0.01, 1e5, {
    note: t('Any positive value|任意正值'),
    slider: true,
    log: true,
  });
  for (const [i, cap] of s.cap.entries()) {
    const row = document.createElement('div'),
      head = document.createElement('div');
    head.className = 'spinTitle';
    head.id = 'norm' + i;
    row.className = 'grid';
    $('#spinFields').append(head, row);
    for (const axis of ['x', 'y', 'z']) {
      const key = 's' + (i + 1) + axis;
      field(row, key, 'χ' + (i ? '₂' : '₁') + axis, '', p[key], -cap, cap, { note: '±' + cap });
    }
  }
  $('#tides').hidden = bh;
  if (ns) field($('#tidalFields'), 'lambda1', 'Λ₁', '', p.lambda1, 0, 1000, { slider: true });
  if (!bh) field($('#tidalFields'), 'lambda2', 'Λ₂', '', p.lambda2, 0, 1000, { slider: true });
  $('#postControl').hidden = !ns;
  $('#post').checked = ns && Boolean(p.postmerger);
  for (const [key, name, hi] of [
    ['inclination', 'Inclination ι|倾角 ι', 180],
    ['azimuth', 'Azimuth φ|方位角 φ', 360],
    ['polarization', 'Polarization ψ|偏振角 ψ', 180],
  ]) {
    field($('#viewFields'), key, name, '°', p[key], 0, hi, { slider: true });
  }
  if (bh)
    field($('#viewFields'), 'z', 'Redshift z|红移 z', '', p.z, 0, Infinity, {
      note: t('z ≥ 0 · independent of distance|z ≥ 0 · 与距离独立'),
    });
  txt('#viewLabel', bh ? t('Viewing angles & z|观测角与红移') : t('Viewing angles|观测角'));
  update();
}
function massBounds(s, a, b) {
  const bh = source === 'BBH',
    ns = source === 'BNS';
  const clean = (x) => Number(x.toPrecision(14));
  if (parts) {
    if (!(a > 0 && b > 0)) return;
    let ar, br;
    if (bh) {
      ar = [Math.max(b, 10 - b), Math.min(6 * b, 1e9 - b)];
      br = [Math.max(a / 6, 10 - a), Math.min(a, 1e9 - a)];
    } else if (ns) {
      ar = [Math.max(1, b), Math.min(2, 1.5 * b)];
      br = [Math.max(1, a / 1.5), Math.min(2, a)];
    } else {
      ar = [2.5, Math.min(10, 5 * b)];
      br = [Math.max(1, a / 5), 2];
    }
    range('m1', ...(ar[0] <= ar[1] ? ar.map(clean) : bh ? [5, 6e9 / 7] : ns ? [1, 2] : [2.5, 10]));
    range('m2', ...(br[0] <= br[1] ? br.map(clean) : bh ? [10 / 7, 5e8] : [1, 2]));
  } else {
    let [ml, mh] = s.m,
      [ql, qh] = s.q;
    if (!bh && between(b, ...s.q)) {
      ml = ns ? 1 + b : Math.max(1, 2.5 / b) * (1 + b);
      mh = ns ? (2 * (1 + b)) / b : 2 * (1 + b);
    }
    if (!bh && between(a, ...s.m)) {
      if (ns) qh = Math.min(1.5, a - 1, a > 2 ? 2 / (a - 2) : Infinity);
      else {
        ql = Math.max(1.25, 2.5 / (a - 2.5), a / 2 - 1);
        qh = Math.min(5, a - 1);
      }
    }
    range('mass', clean(ml), clean(mh));
    range('q', clean(ql), clean(qh));
  }
}
function update() {
  const s = spec[source],
    v = draftFor(source),
    problems = [];
  const bh = source === 'BBH',
    ns = source === 'BNS';
  const a = number(parts ? 'm1' : 'mass'),
    b = number(parts ? 'm2' : 'q');
  massBounds(s, a, b);
  for (const [k, it] of fields) {
    const x = it.box.valueAsNumber;
    if (it.slider) range(k, it.min, it.max);
    const massKey = ['mass', 'q', 'm1', 'm2'].includes(k);
    const tol = massKey ? Math.max(1, Math.abs(x)) * 1e-12 : 0;
    const valid = k === 'distance' ? x > 0 && Number.isFinite(x) : between(x, it.min - tol, it.max + tol);
    it.el.classList.toggle('invalid', !valid);
    if (!valid) problems.push(it.label + t(' is out of range|超出可选范围'));
    if (!massKey) v[k] = x;
  }
  v.mass = parts ? Number((a + b).toPrecision(14)) : a;
  v.q = parts ? Number((a / b).toPrecision(14)) : b;
  const m1 = (v.q * v.mass) / (1 + v.q),
    m2 = v.mass / (1 + v.q);
  if (!(
    between(v.mass, ...s.m) &&
    between(v.q, ...s.q) &&
    (bh || (ns ? m2 >= 1 - 1e-10 && m1 <= 2 + 1e-10 : between(m2, 1 - 1e-10, 2 + 1e-10) && m1 >= 2.5 - 1e-10))
  )) {
    problems.unshift(
      t(
        bh
          ? 'M 10–10⁹ M☉, q 1–6'
          : 'BNS' === source
            ? '1 ≤ m₂ ≤ m₁ ≤ 2 M☉, q ≤ 1.5'
            : 'm₁ ≥ 2.5 M☉, m₂ 1–2 M☉, q 1.25–5',
      ),
    );
  }
  txt(
    '#massNote',
    parts
      ? 'M = ' + pretty(v.mass) + ' M☉   ·   q = ' + pretty(v.q)
      : 'm₁ = ' + pretty(m1) + ' M☉   ·   m₂ = ' + pretty(m2) + ' M☉',
  );
  const norms = s.cap.map((cap, j) => {
    const x = Math.hypot(...spins.slice(j * 3, j * 3 + 3).map((k) => v[k]));
    txt(
      '#norm' + j,
      t('Spin ' + (j + 1) + ' · magnitude |自旋 ' + (j + 1) + ' · 模长 ') + pretty(x, 4) + ' / ' + cap,
    );
    if (!(x <= cap + 1e-12))
      problems.push(t('Spin ' + (j + 1) + ' magnitude exceeds |自旋 ' + (j + 1) + ' 模长不能超过 ') + cap);
    return x;
  });
  txt('#spinLabel', norms.map((n) => pretty(n, 3)).join('  /  '));
  txt('#tideLabel', 'Λ ' + v.lambda1 + ' / ' + v.lambda2);
  txt('#angleLabel', [v.inclination, v.azimuth, v.polarization].map((x) => pretty(x, 3) + '°').join(' '));
  txt('#srcMass', bh ? t('Source mass |源系总质量 ') + pretty(v.mass / (1 + v.z)) + ' M☉' : '');
  const kappa = (3 * v.q * (v.q ** 3 * v.lambda1 + v.lambda2)) / (1 + v.q) ** 5;
  const ok =
    ns &&
    !norms.some((n) => n !== 0) &&
    between(v.mass, 2.55, 3.05) &&
    v.q <= 1.36 &&
    v.lambda2 >= 410 &&
    between((v.lambda1 / v.lambda2) * v.q ** 6, 0.88, 1.12) &&
    between(kappa, 73, 458);
  $('#post').disabled = !ok;
  if (!ok) $('#post').checked = false;
  v.postmerger = $('#post').checked;
  txt(
    '#calHint',
    ok
      ? t('Inside the NRPM calibration range.|符合 NRPM 校准条件。')
      : t(
          'Requires zero spins and calibrated masses and tides.|仅适用于无自旋且质量和潮汐符合校准条件的双中子星。',
        ),
  );
  $('#validation').hidden = !problems.length;
  txt('#validation', problems[0] || '');
  if (pendingParams && (problems.length || !sameParameters(pendingParams, { source, ...v }))) {
    request.abort();
    request = pendingParams = null;
    state('ready');
  }
  $('#generate').disabled = !!problems.length || !!request;
  if (problems.length) {
    draft = null;
    state(status);
    return;
  }
  const eNote = fields.get('e').el.querySelector('small');
  eNote.textContent = '0–0.2 @ ' + (bh ? pretty(300 / v.mass, 3) : '70') + ' Hz';
  memory[source] = v;
  draft = { source, ...v };
  if (!shown) brief(draft);
  if (!request) state(shown && !matches() ? 'changed' : shown ? 'ready' : status);
}
function sameParameters(a, b) {
  return !!a && !!b && a.source === b.source && a.postmerger === b.postmerger &&
    keys.every((k) => a[k] === b[k]);
}
function matches() {
  return sameParameters(shown?.p, draft);
}
function brief(v) {
  const m = v.mass / (1 + v.q);
  txt('#source', v.source);
  $('.hero').dataset.binary = v.source;
  txt('#name', t(spec[v.source].name));
  txt('#massText', pretty(m * v.q, 5) + ' + ' + pretty(m, 5) + ' M☉');
  txt('#eccValue', 'e = ' + pretty(v.e, 4));
  txt('#spinValue', 'χₚ = ' + chi(v).toFixed(2));
  txt('#distValue', pretty(v.distance) + ' Mpc');
  setOrbit(v);
}
const messages = {
  loading: 'Computing on NVIDIA A800…|正在调用 A800 计算…',
  warming: 'Loading the model…|正在加载模型…',
  reconnecting: 'Reconnecting…|正在重新连接…',
  cooldown: 'Rate limit reached. Retrying in a minute…|请求较多，1 分钟后自动重试…',
  timeout: 'The request took too long.|等待超时，请重试',
  invalidResponse: 'Incomplete data. Please retry.|波形数据不完整，请重试',
  busy: 'GPU in use · Waiting for a slot|正在排队等待 GPU',
  limit: 'Rate limit · Please retry in one minute|达到调用频率上限，请稍后重试',
  invalid: 'Check the physical parameter ranges|请检查输入参数是否在模型范围内',
  offline: 'Service unavailable · Please retry|暂时无法连接推理服务，请重试',
  preparing: 'Preparing spectra and time windows…|正在打包完整频谱和时域窗口…',
};
let status = 'ready';
function state(value) {
  status = value;
  const error = ['limit', 'offline', 'invalid', 'timeout', 'invalidResponse'].includes(value);
  const active = ['warming', 'busy', 'loading', 'preparing', 'reconnecting', 'cooldown'].includes(value);
  $('.state').dataset.state = error ? 'error' : active ? 'busy' : value;
  $('.state').hidden = !(error || active) || !shown;
  txt('#status', error || active ? t(messages[value]) : '');
  $('#empty').hidden = !!shown;
  $('#empty').dataset.state = active ? 'busy' : error ? 'error' : 'idle';
  txt('#message', error || active
    ? t(messages[value])
    : t('Generate a waveform to see both polarizations.|点击生成，查看两种偏振。'));
  $('#retry').hidden = !error || !draft || value === 'invalid';
  $('#elapsed').hidden = !active;
  if (!active) txt('#elapsed', '');
  const action = shown && draft && !matches() ? 'Update waveform|更新波形' : 'Generate waveform|生成波形';
  txt('#generate span', request ? t('Cancel|取消') : t(action));
  $('#generate').disabled = !request && !draft;
  $('#pin').disabled = !shown || !!request;
  $('#download').disabled = !shown || !!request;
}
function timeText(ms) {
  return ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : ms.toFixed(ms < 100 ? 2 : 0) + ' ms';
}
function plots() {
  const d = shown?.data,
    ref = pinned?.data,
    pm = !!d?.postmerger;
  $('#held').hidden = !pinned;
  if (pinned)
    txt(
      '#held',
      t('Ref.|对照') +
        ' ' +
        pretty(pinned.p.mass, 4) +
        ' M☉ · e ' +
        pretty(pinned.p.e, 3) +
        ' · ' +
        pretty(pinned.p.distance, 4) +
        ' Mpc',
    );
  $('#pin').setAttribute('aria-pressed', String(!!pinned));
  txt('#pin span', pinned ? t('Clear|清除对照') : t('Compare|设为对照'));
  title(
    $('#pin'),
    t('Hold the current signal as a dashed reference for your next run|保留本次曲线，下一次生成后以虚线对照'),
  );
  const fd = view === 'frequency';
  const full = view === 'time' && (!d || !!d.full);
  for (const id of ['time', 'split', 'frequency'])
    $('#' + id).setAttribute('aria-pressed', String(id === view));
  $('#plots').hidden = full || !d;
  $('#amp').hidden = !full || !d;
  $('#units').hidden = full;
  timeView.set(full && !!d, d, ref);
  $('#plots').classList.toggle('single', fd);
  txt('#units', fd ? t('Spectral amplitude|频谱振幅') : t('Strain|应变'));
  const a = fd ? 'spectrum' : 'inspiral',
    b = fd ? null : pm ? 'postmerger' : 'merger';
  if (!full) {
    plot[0].set(d, a, fd ? t('Frequency|频率') : t('Inspiral|旋近'), ref);
    plot[1].set(d, b, pm ? t('Postmerger|并合后') : t('Merger|并合'), ref);
  }
  if (!d) {
    for (const id of ['inferTime', 'tdTime', 'wallTime', 'band']) txt('#' + id, '—');
    return;
  }
  const [lo, hi] = d.band;
  const unit = hi <= 0.1 ? 1e3 : 1;
  txt('#inferTime', timeText(d.inference_ms));
  txt('#tdTime', timeText(d.transform_ms));
  txt('#wallTime', timeText(shown.elapsed));
  txt('#band', pretty(lo * unit, 4) + '–' + pretty(hi * unit, 4) + (unit === 1e3 ? ' mHz' : ' Hz'));
}
async function run(download = false, manual = true) {
  if (request) {
    request.abort();
    return;
  }
  const p = download ? shown?.p : draft;
  if (!p) return;
  const token = new AbortController();
  request = token;
  pendingParams = download ? null : p;
  state(download ? 'preparing' : 'loading');
  const then = performance.now();
  txt('#elapsed', '');
  const timer = setInterval(() => {
    if (!shown && request === token)
      txt('#elapsed', Math.floor((performance.now() - then) / 1000) + ' s');
  }, 1000);
  let ending = 'ready';
  try {
    const { data, blob, error } = await fetchWaveform(
      api + (download ? '/download' : '/generate'), p, download, token.signal, state,
    );
    if (request !== token || token.signal.aborted) return;
    if (error) {
      ending = error;
      return;
    }
    if (download) {
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download =
        'URSA-GW-' + p.source + '-M' + pretty(p.mass) + '-q' + pretty(p.q) + '-e' + pretty(p.e) + '.npz';
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 15000);
      ending = 'saved';
    } else {
      data.full = decodeFull(data.full);
      shown = { data, p, elapsed: performance.now() - then };
      brief(p);
      plots();
      recent.set(p.source, shown);
      if (!matches()) ending = 'changed';
      if (manual && matchMedia('(max-width:960px)').matches)
        $('#scope').scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  } catch (e) {
    ending = token.signal.aborted ? 'ready' : 'invalidResponse';
  } finally {
    clearInterval(timer);
    if (request === token) {
      request = pendingParams = null;
      state(ending);
    }
  }
}
function language() {
  document.documentElement.lang = zh ? 'zh-CN' : 'en';
  document.title = zh ? 'URSA-GW · 引力波生成' : 'URSA-GW · Waveform Lab';
  txt('#language', zh ? 'EN' : '中文');
  $$('[data-lang]').forEach((el) => (el.textContent = t(el.dataset.lang)));
  $$('[data-tip]').forEach((el) => title(el, t(el.dataset.tip)));
  const notes = [
    'URSA-GW predicts the two complex strain spectra. The grid illustrates outgoing quadrupolar radiation with exaggerated displacement and a compressed clock. Drag it to rotate the orbit independently of the observer angles.|URSA-GW 计算两个偏振的复频谱。上方网格示意向外传播的四极辐射，时间经过压缩、起伏经过放大。拖动只改变示意图视角，波形的观测方向由观测角控制。',
    'Masses are in the detector frame. BBH uses the 60 M☉ model scaled to 10–10⁹ M☉. The reference frequency for eccentricity and spins is 300 Hz divided by the mass in solar units for BBH, and 70 Hz for BNS and NSBH. The initial radial anomaly is π.|质量采用探测器系。BBH 使用 60 M☉ 参考模型，缩放范围为 10 至 10⁹ M☉。偏心率和自旋的参考频率在 BBH 下为 300 Hz 除以总质量的太阳质量数值，其他两类为 70 Hz。初始径向近点角固定为 π。',
    'Use either component masses or total mass and mass ratio. Distance accepts any finite positive value. Its slider spans 0.01 to 100,000 Mpc. The total mass and the redshift determine the source mass. No cosmology is assumed.|可选择分量质量，或总质量与质量比。光度距离可输入任意有限正值，滑条覆盖 0.01 至 10 万 Mpc。源系质量由探测器系质量和红移换算，距离与红移独立输入。',
    'Drag across the waveforms to zoom in. Scroll or pinch to scale, and drag the lower selection or its edges to move or resize it. Double-click to reset. Both polarizations and the pinned reference share the same scale.|在波形上拖动框选，滚轮或双指缩放。拖动底部选区可平移，拖动两端可改变范围。双击恢复全长。两个偏振和对照波形共用同一标度。',
    'The time series is reconstructed from the model band after carrier removal, interpolation, carrier restoration and inverse Fourier transform. The start is estimated from the joint envelope. BNS stops at the peak unless NRPM is enabled. The display uses 16-bit amplitudes and preserves extrema. NPZ includes the unquantized reconstruction.|时域信号由模型频带内的复频谱去除载波、插值、恢复载波并逆傅里叶变换得到。起点由双偏振联合包络估计。普通双中子星截至峰值，启用 NRPM 后延伸至峰值后 0.5 秒。显示使用 16 位振幅并保留极值，NPZ 包含未量化的重建结果。',
    'Inference includes projection and amplitude scaling. Total elapsed includes conversion, transfer and any wait. Download NPZ reruns the displayed parameters and returns the native spectra and the displayed time windows. Requests are rate limited.|推理耗时含投影和振幅缩放。请求总耗时包括时域转换、传输和等待。下载会用图中参数重新计算，保存完整原生频谱与展示的时域窗口。每个地址每分钟最多 12 次请求。',
  ];
  $('#methods').replaceChildren(
    ...notes.map((s) => {
      const p = document.createElement('p');
      p.textContent = t(s);
      return p;
    }),
  );
  const prev = status;
  build();
  if (shown) brief(shown.p);
  plots();
  state(prev);
}
function choose(s) {
  if (s === source) return;
  if (request) {
    request.abort();
    request = pendingParams = null;
  }
  shown = pinned = null;
  source = s;
  history.replaceState(null, '', '#' + source.toLowerCase());
  build();
  const previous = recent.get(source);
  if (sameParameters(previous?.p, draft)) shown = previous;
  plots();
  state('ready');
  if (!shown) run(false, false);
}
$('#parameters').onsubmit = (e) => {
  e.preventDefault();
  run();
};
$('#retry').onclick = () => run();
$('#post').onchange = update;
$('#cal').onclick = () => {
  memory.BNS = {
    ...draftFor('BNS', [2.7, 1, 0.03, 0, 0, 0, 0, 0, 0, 500, 500, 100, 45, 40, 39, 0]),
    postmerger: true,
  };
  build();
};
$('#swap').onclick = () => {
  if (draft) {
    parts = !parts;
    build();
  }
};
$('#defaults').onclick = () => {
  memory[source] = draftFor(source);
  parts = false;
  build();
};
$$('[data-source]').forEach((b) => (b.onclick = () => choose(b.dataset.source)));
$('#language').onclick = () => {
  zh = !zh;
  try {
    localStorage.setItem('ursa.language', zh ? 'zh' : 'en');
  } catch {}
  language();
};
$('#time').onclick = () => {
  view = 'time';
  plots();
};
$('#split').onclick = () => {
  view = 'split';
  plots();
};
$('#frequency').onclick = () => {
  view = 'frequency';
  plots();
};
$('#pin').onclick = () => {
  pinned = pinned ? null : shown;
  plots();
};
$('#download').onclick = () => run(true);
$('#about').onclick = () => {
  const n = shown?.data.nodes;
  $('#nodeInfo').hidden = !n;
  if (n) {
    txt(
      '#nodeInfo',
      n.toLocaleString('en-US') +
        t(
          ' native frequency nodes. Time zero is the peak of the joint polarization envelope.| 个原生频率点。时间零点取两个偏振联合包络的峰值。',
        ),
    );
  }
  $('#guide').showModal();
};
$('#close').onclick = () => $('#guide').close();
$('#full').hidden = !document.fullscreenEnabled;
$('#full').onclick = () =>
  document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
window.onhashchange = () => choose(fromLocation());
if (matchMedia('(min-width:1200px) and (min-height:1160px)').matches) $('#spins').open = true;
language();
run(false, false);

const colors = ['#65ddff', '#ffb472'];
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const bound = (x) => clamp(x, 0, 1);
const seconds = (span) =>
  span < 0.001
    ? [1e6, 'µs']
    : span < 0.3
      ? [1000, 'ms']
      : span < 180
        ? [1, 's']
        : span < 7200
          ? [1 / 60, 'min']
          : span < 172800
            ? [1 / 3600, 'h']
            : span < 6.32e7
              ? [1 / 86400, 'd']
              : [1 / 31557600, 'yr'];
const sci = (x) => x.toExponential(2).replace('e-', 'e−');
function format(x, n) {
  const s = x.toFixed(n);
  return (Number(s) === 0 ? '0' : String(Number(s))).replace('-', '−');
}
function surface(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    dpi = Math.min(2, devicePixelRatio || 1);
  const ctx = canvas.getContext('2d');
  if (canvas.width !== Math.round(w * dpi) || canvas.height !== Math.round(h * dpi)) {
    canvas.width = Math.round(w * dpi);
    canvas.height = Math.round(h * dpi);
  }
  ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

// Decode the fixed grid once. All subsequent zooming and panning is local.
export function decodeFull(payload) {
  const { t0, t1, count, scale, delta2_i16le } = payload;
  if (
    !(t1 > t0) ||
    !Number.isSafeInteger(count) ||
    count < 2 ||
    count > 1100000 ||
    delta2_i16le.length !== Math.ceil((4 * count) / 3) * 4
  )
    throw Error('Invalid time grid');
  const bytes = atob(delta2_i16le);
  if (bytes.length !== count * 4) throw Error('Incomplete time series');
  const samples = scale.map((max, j) => {
    const y = new Float64Array(count);
    for (let i = 0, k = j * 2 * count, diff = 0, value = 0; i < count; i++, k += 2) {
      const delta = bytes.charCodeAt(k) | (bytes.charCodeAt(k + 1) << 8);
      diff = ((diff + delta) << 16) >> 16;
      value = ((value + diff) << 16) >> 16;
      y[i] = (value * max) / 32767;
    }
    return y;
  });
  return { t0, t1, count, dt: (t1 - t0) / (count - 1), samples };
}

// Emit extrema in their original order within each screen column. At high
// magnification every original sample is a point on the polyline.
function tracePoints(signal, channel, start, end, columns) {
  const { dt, t0, t1, count, samples } = signal;
  if (t1 < start || t0 > end) return [];
  const y = samples[channel];
  let i = clamp(Math.floor((start - t0) / dt), 0, count - 1);
  const last = clamp(Math.ceil((end - t0) / dt), 0, count - 1);
  const step = Math.max(1, Math.floor((end - start) / (columns * dt)));
  const out = [];
  function add(n) {
    out.push(t0 + n * dt, y[n]);
  }
  if (step <= 3) {
    for (; i <= last; i++) add(i);
    return out;
  }
  add(i);
  for (++i; i < last; i += step) {
    const stop = Math.min(last, i + step);
    let low = i,
      high = i;
    for (let j = i + 1; j < stop; j++) {
      if (y[j] < y[low]) low = j;
      if (y[j] > y[high]) high = j;
    }
    add(Math.min(low, high));
    if (low !== high) add(Math.max(low, high));
  }
  add(last);
  return out;
}
function tickSize(range, count) {
  const unit = 10 ** Math.floor(Math.log10(range / count));
  return [1, 2, 2.5, 5, 10].find((n) => n * unit >= range / count) * unit;
}

export class TimeView {
  constructor() {
    this.panel = document.getElementById('timeline');
    this.cv = document.getElementById('strain');
    this.overlay = document.getElementById('markers');
    this.tip = this.panel.querySelector('.cursor');
    this.overview = document.getElementById('overview');
    this.brush = document.getElementById('brush');
    this.pan = document.getElementById('pan');
    this.input = new Map();
    this.tools = document.getElementById('time-tools');
    this.shortcuts = [...this.tools.querySelectorAll('[data-window]')];
    for (const button of this.shortcuts) button.onclick = () => this.preset(button.dataset.window);
    this.zoomIn = document.getElementById('zoom-in');
    this.zoomOut = document.getElementById('zoom-out');
    this.zoomIn.onclick = () => this.zoom(0.5);
    this.zoomOut.onclick = () => this.zoom(2);
    this.pan.onclick = () => this.setPan(!this.panning);
    this.cv.addEventListener(
      'wheel',
      (e) => {
        if (!this.signal) return;
        e.preventDefault();
        const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 240 : 1);
        this.zoom(Math.exp(clamp(delta * 0.0028, -1, 1)), this.u(e));
      },
      { passive: false },
    );
    this.cv.onkeydown = (e) => {
      const step = (this.b - this.a) * 0.18;
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        const dx = e.key === 'ArrowLeft' ? -step : step;
        this.range(this.a + dx, this.b + dx);
      } else if (e.key === '+' || e.key === '=') this.zoom(0.5);
      else if (e.key === '-') this.zoom(2);
      else if (e.key === 'Home' || e.key === '0' || e.key === 'Escape') this.preset('full');
      else return;
      e.preventDefault();
    };
    this.cv.onpointerdown = (e) => this.begin(e);
    this.cv.onpointermove = (e) => this.move(e);
    this.cv.onpointerup = (e) => this.finish(e, false);
    this.cv.onlostpointercapture = this.cv.onpointercancel = (e) => this.finish(e, true);
    this.cv.onpointerleave = () => {
      if (!this.input.size) this.clear();
    };
    for (const el of [this.cv, this.overview]) el.ondblclick = () => this.preset('full');
    this.bindBrush();
    new ResizeObserver(() => {
      this.drawMini = true;
      this.schedule();
    }).observe(this.cv);
  }
  set(active, data, ref) {
    this.panel.hidden = this.tools.hidden = !active;
    if (!active) {
      this.input.clear();
      this.drag = null;
      return;
    }
    const signal = data?.full;
    if (!signal) return;
    const reference = ref?.full;

    this.data = data;
    this.tools.querySelector('[data-window=postmerger]').hidden = !data.postmerger;
    const changed = signal !== this.signal;
    const previous = [this.a, this.b];
    this.signal = signal;
    this.reference = reference;
    this.left = Math.min(signal.t0, reference?.t0 ?? Infinity);
    this.right = Math.max(signal.t1, reference?.t1 ?? -Infinity);
    this.duration = this.right - this.left;
    this.minSpan = Math.min(
      this.duration,
      Math.max(12 * signal.dt, Number.EPSILON * Math.max(Math.abs(this.left), Math.abs(this.right)) * 64),
    );
    this.drawMini = true;
    if (!this.selection || this.selection === 'full' || (changed && !ref)) {
      this.preset('full');
    } else if (this.selection === 'free') this.range(...previous);
    else this.preset(this.selection);
  }
  setPan(value) {
    this.panning = value;
    this.pan.setAttribute('aria-pressed', String(value));
    this.cv.classList.toggle('panning', value);
  }
  preset(key) {
    if (!this.signal) return;
    if (key === 'full' || !this.data[key]) this.range(this.left, this.right, 'full');
    else this.range(...this.data[key][0], key);
  }
  range(a, b, key = 'free') {
    if (!this.signal) return;
    const span = clamp(b - a, this.minSpan, this.duration);
    this.a = clamp(a + (b - a - span) / 2, this.left, this.right - span);
    this.b = this.a + span;
    if (span > this.duration * (1 - 1e-9)) {
      this.a = this.left;
      this.b = this.right;
      key = 'full';
      this.setPan(false);
    }
    this.selection = key;
    this.schedule();
  }
  zoom(factor, u = 0.5) {
    if (!this.signal) return;
    const end = this.b - this.a,
      pivot = this.a + end * u,
      n = clamp(end * factor, this.minSpan, this.duration);
    this.range(pivot - n * u, pivot + n * (1 - u));
  }
  schedule() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => {
      this.pending = 0;
      if (!this.panel.hidden && this.signal) this.draw();
    });
  }
  u(e) {
    return bound((e.clientX - this.cv.getBoundingClientRect().left - this.pad) / this.dx);
  }
  begin(e) {
    if (!this.signal || !this.dx || e.button > 1) return;
    e.preventDefault();
    this.cv.focus({ preventScroll: true });
    this.cv.setPointerCapture(e.pointerId);
    const u = this.u(e);
    this.input.set(e.pointerId, u);
    this.clear();
    if (this.input.size === 2) {
      const [x, y] = this.input.values();
      this.drag = {
        kind: 'pinch',
        length: Math.max(0.01, Math.abs(x - y)),
        span: this.b - this.a,
        pivot: this.a + ((x + y) / 2) * (this.b - this.a),
      };
    } else if (this.input.size === 1) {
      const pan =
        this.panning ||
        e.shiftKey ||
        e.button === 1 ||
        (e.pointerType === 'touch' && this.selection !== 'full');
      this.drag = { kind: pan ? 'pan' : 'select', u, a: this.a, b: this.b };
    }
  }
  move(e) {
    if (!this.signal || !this.dx) return;
    const u = this.u(e);
    if (!this.input.has(e.pointerId)) {
      if (!this.input.size && e.pointerType !== 'touch') this.hover(u);
      return;
    }
    this.input.set(e.pointerId, u);
    const d = this.drag;
    if (!d) return;
    if (d.kind === 'pinch' && this.input.size === 2) {
      const [x, y] = this.input.values(),
        center = (x + y) / 2;
      const s = clamp((d.span * d.length) / Math.max(0.01, Math.abs(x - y)), this.minSpan, this.duration);
      this.range(d.pivot - s * center, d.pivot + s * (1 - center));
    } else if (d.kind === 'pan') {
      const shift = (d.u - u) * (d.b - d.a);
      this.range(d.a + shift, d.b + shift);
    } else if (d.kind === 'select') {
      const { ctx, h } = surface(this.overlay),
        start = this.pad + this.dx * Math.min(u, d.u),
        width = this.dx * Math.abs(u - d.u);
      ctx.fillStyle = '#6ddfff2a';
      ctx.fillRect(start, 3, width, h - 30);
      ctx.fillStyle = '#9ae9ff';
      ctx.fillRect(start, 3, 1, h - 30);
      ctx.fillRect(start + width, 3, 1, h - 30);
      const dt = Math.abs(u - d.u) * (d.b - d.a),
        [m, unit] = seconds(dt);
      this.popup('Δt  ' + format(dt * m, 4) + ' ' + unit, start + width / 2, 5);
    }
  }
  finish(e, cancel) {
    if (!this.input.delete(e.pointerId)) return;
    const d = this.drag,
      u = this.u(e);
    if (d?.kind === 'select' && !cancel) {
      if (this.dx * Math.abs(u - d.u) >= 6)
        this.range(d.a + Math.min(u, d.u) * (d.b - d.a), d.a + Math.max(u, d.u) * (d.b - d.a));
      else if (e.pointerType === 'touch') {
        this.hover(u);
        this.drag = null;
        return;
      }
    }
    this.clear();
    this.drag = null;
    if (this.input.size === 1)
      this.drag = { kind: 'pan', a: this.a, b: this.b, u: this.input.values().next().value };
  }
  bindBrush() {
    const nav = this.overview;
    const fraction = (e) => {
      const rect = nav.getBoundingClientRect();
      return bound((e.clientX - rect.left) / rect.width);
    };
    let drag;
    nav.onpointerdown = (e) => {
      if (!e.isPrimary || !this.signal || e.button !== 0) return;
      nav.setPointerCapture(e.pointerId);
      e.preventDefault();
      const u = fraction(e),
        t = this.left + u * this.duration;
      const inside = t >= this.a && t <= this.b;
      // Keep both grips usable on narrow selections and leave the middle for panning.
      const reach = (10 * this.duration) / nav.clientWidth;
      const gap = inside ? Math.min(reach, (this.b - this.a) / 3) : reach;
      const l = Math.abs(this.a - t),
        r = Math.abs(this.b - t);
      let side = 'new';
      if (Math.min(l, r) <= gap) {
        side = l < r ? 'left' : 'right';
      } else if (inside && this.selection !== 'full') side = 'move';
      drag = { u, side, a: this.a, b: this.b, t };
    };
    nav.onpointermove = (e) => {
      if (!drag || !nav.hasPointerCapture(e.pointerId)) return;
      const { u, side, a, b, t } = drag,
        pos = fraction(e),
        du = pos - u,
        dx = du * this.duration;
      if (side === 'move') this.range(a + dx, b + dx);
      if (side === 'left' || side === 'right') {
        let edge = (side === 'left' ? a : b) + dx;
        if (pos * nav.clientWidth <= 1) edge = this.left;
        if ((1 - pos) * nav.clientWidth <= 1) edge = this.right;
        if (side === 'left') this.range(clamp(edge, this.left, b - this.minSpan), b);
        else this.range(a, clamp(edge, a + this.minSpan, this.right));
      }
      if (side === 'new' && Math.abs(du) * nav.clientWidth >= 3)
        this.range(Math.min(t, t + dx), Math.max(t, t + dx));
    };
    nav.onpointerup = (e) => {
      if (drag?.side === 'new' && Math.abs(fraction(e) - drag.u) * nav.clientWidth < 3) {
        const width = Math.min(this.b - this.a, this.duration * 0.18);
        this.range(drag.t - width / 2, drag.t + width / 2);
      }
      drag = null;
    };
    nav.onpointercancel = nav.onlostpointercapture = () => (drag = null);
  }
  clear() {
    this.tip.hidden = true;
    const c = this.overlay;
    if (c.width) c.getContext('2d').clearRect(0, 0, c.width, c.height);
  }
  popup(label, x, y) {
    this.tip.hidden = false;
    this.tip.textContent = label;
    const width = this.tip.offsetWidth;
    this.tip.style.left =
      clamp(x + width + 16 > this.cv.clientWidth ? x - width - 12 : x + 12, 0, this.cv.clientWidth - width) +
      'px';
    this.tip.style.top = y + 'px';
  }
  hover(u) {
    const { a, b, signal, overlay, pad, dx, ys } = this;
    if (!ys) return;
    const t = a + (b - a) * u;
    const { ctx } = surface(overlay);
    const x = pad + u * dx;
    ctx.strokeStyle = '#b7d2eb99';
    ctx.beginPath();
    ctx.moveTo(x, 2);
    ctx.lineTo(x, overlay.clientHeight - 25);
    ctx.stroke();
    const [m, unit] = seconds(b - a);
    const lines = [format(t * m, this.decimals + 2) + ' ' + unit];
    for (const [j, s] of [signal, this.reference].entries()) {
      if (!s || t < s.t0 || t > s.t1) continue;
      const n = clamp(Math.round((t - s.t0) / s.dt), 0, s.count - 1);
      if (j) lines.push('┄┄┄┄┄┄┄┄┄');
      else lines[0] = format((s.t0 + n * s.dt) * m, this.decimals + 2) + ' ' + unit;
      for (let k = 0; k < 2; k++) {
        const v = s.samples[k][n];
        ctx.beginPath();
        ctx.arc(x, ys(v, k), j ? 2.3 : 3.4, 0, 2 * Math.PI);
        ctx.fillStyle = j ? '#cadaee' : colors[k];
        ctx.fill();
        lines.push((k ? 'h×   ' : 'h+   ') + sci(v));
      }
    }
    this.popup(lines.join(String.fromCharCode(10)), x, 6);
  }
  mini() {
    const { ctx, w, h } = surface(this.overview.querySelector('canvas'));
    const pts = [0, 1].map((k) => tracePoints(this.signal, k, this.left, this.right, w));
    let max = 0;
    for (const a of pts) for (let i = 1; i < a.length; i += 2) max = Math.max(max, Math.abs(a[i]));
    if (!max) return;
    for (const a of pts) {
      ctx.beginPath();
      for (let i = 0; i < a.length; i += 2) {
        const x = ((a[i] - this.left) / this.duration) * w;
        const y = (h * 0.45 * a[i + 1]) / max;
        ctx.moveTo(x, h / 2);
        ctx.lineTo(x, h / 2 - y);
      }
      ctx.strokeStyle = '#7dbacf8c';
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
  draw() {
    const { ctx, w, h } = surface(this.cv);
    if (w < 20 || h < 30) return;
    this.clear();
    const { a, b, signal, reference } = this,
      span = b - a;
    const pad = (this.pad = 5),
      dx = (this.dx = w - 2 * pad);
    const center = (t) => pad + ((t - a) * dx) / span;
    const bottom = h - 26,
      half = (bottom - 6) / 2;
    const lines = [];
    let max = 0;
    for (const s of [reference, signal]) {
      if (!s || s.t1 < a || s.t0 > b) continue;
      for (let k = 0; k < 2; k++) {
        const pts = tracePoints(s, k, a, b, Math.ceil(dx * 1.55));
        let crossings = 0;
        for (let i = 1; i < pts.length; i += 2) {
          max = Math.max(max, Math.abs(pts[i]));
          if (i > 1 && pts[i] < 0 !== pts[i - 2] < 0) crossings++;
        }
        const dense = crossings > dx / 5;
        lines.push({ k, pts, dense, ref: s !== signal });
      }
    }
    const limit = max || 1;
    const y = (this.ys = (v, k) => 3 + half * (k + 0.5) - (0.457 * half * v) / limit);
    const [mult, unit] = seconds(span);
    const step = tickSize(span * mult, Math.max(2, Math.floor(w / 108)));
    this.decimals = clamp(1 - Math.floor(Math.log10(step)), 0, 8);
    ctx.font = '12px Consolas, monospace';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#adc1d9';
    const grid = (x1, y1, x2, y2, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    const first = format(a * mult, this.decimals + 1),
      last = format(b * mult, this.decimals + 1) + ' ' + unit;
    const lo = ctx.measureText(first).width + 16,
      hi = w - ctx.measureText(last).width - 16;
    ctx.fillText(first, 0, h - 11);
    ctx.fillText(last, w - ctx.measureText(last).width, h - 11);
    let lastX = lo;
    const i0 = Math.ceil((a * mult) / step),
      i1 = Math.floor((b * mult) / step);
    for (let j = i0; j <= i1 && j < i0 + 50; j++) {
      const x = center((j * step) / mult);
      const label = format(j * step, this.decimals),
        size = ctx.measureText(label).width;
      if (x > pad + 3 && x < w - pad - 3) grid(x, 1, x, bottom, '#203249');
      if (x - size / 2 < lastX || x + size / 2 > hi) continue;
      ctx.fillText(label, x - size / 2, h - 11);
      lastX = x + size / 2 + 12;
    }
    if (a < 0 && b > 0) {
      ctx.setLineDash([3, 5]);
      grid(center(0), 2, center(0), bottom, '#93adc8');
      ctx.setLineDash([]);
    }
    for (const k of [0, 1]) grid(pad, y(0, k), w - pad, y(0, k), '#354762');
    ctx.save();
    ctx.beginPath();
    ctx.rect(pad, 0, dx, bottom + 1);
    ctx.clip();
    for (const { k, pts, dense, ref } of lines) {
      const path = new Path2D();
      for (let i = 0; i < pts.length; i += 2) path.lineTo(center(pts[i]), y(pts[i + 1], k));
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      if (ref) {
        ctx.setLineDash([3, 4]);
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = '#bbd0e494';
        ctx.stroke(path);
        ctx.setLineDash([]);
      } else {
        if (!dense) {
          ctx.strokeStyle = colors[k] + '20';
          ctx.lineWidth = 5;
          ctx.stroke(path);
        }
        ctx.strokeStyle = colors[k];
        ctx.lineWidth = dense ? 1.18 : 1.95;
        ctx.stroke(path);
      }
    }
    ctx.restore();
    if (this.drawMini) {
      this.mini();
      this.drawMini = false;
    }
    this.brush.style.left = (100 * (a - this.left)) / this.duration + '%';
    this.brush.style.width = (100 * span) / this.duration + '%';
    this.overview.classList.toggle('full', this.selection === 'full');
    for (const btn of this.shortcuts)
      btn.setAttribute('aria-pressed', String(btn.dataset.window === this.selection));
    this.zoomIn.disabled = span <= this.minSpan * 1.00001;
    this.zoomOut.disabled = this.pan.disabled = this.selection === 'full';
    this.cv.setAttribute('aria-label', 'h+, h× · ' + first + ' – ' + last);
    document.getElementById('amp').textContent = max ? '±' + sci(max) : '';
  }
}

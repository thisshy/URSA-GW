const colors = ['#65ddff', '#ffb472'];
const digits = (x, n = 3) =>
  Number((Math.abs(x) < 1e-11 ? 0 : x).toPrecision(n))
    .toString()
    .replace('-', '−');
const sci = (x) => x.toExponential(2).replace('e-', 'e−');
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const spanOf = (obj, key) => [obj[key][0][0], obj[key][0].at(-1)];
const seconds = (t) =>
  t < 0.2
    ? [1000, 'ms']
    : t < 180
      ? [1, 's']
      : t < 7200
        ? [1 / 60, 'min']
        : t < 172800
          ? [1 / 3600, 'h']
          : t < 6.32e7
            ? [1 / 86400, 'd']
            : [1 / 31557600, 'yr'];

export class Plot {
  constructor(element) {
    this.root = element;
    this.canvas = element.querySelector('canvas');
    this.tip = element.querySelector('.cursor');
    this.canvas.onpointermove = this.canvas.onpointerdown = (e) => {
      this.pointer = e.clientX - this.canvas.getBoundingClientRect().left;
      this.draw();
    };
    this.canvas.onpointerleave = this.canvas.onpointercancel = () => {
      this.pointer = null;
      this.draw();
    };
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }
  set(data, key, caption, ref) {
    this.pointer = null;
    this.tip.hidden = true;
    this.root.hidden = !key;
    if (!key) {
      this.data = null;
      return;
    }
    this.root.querySelector('h3').textContent = caption;
    this.data = data;
    this.key = key;
    this.ref = ref?.[key] ? ref : null;
    this.draw();
  }
  draw() {
    const { canvas: cv, data: d, key: k, ref, root } = this;
    const ctx = cv.getContext('2d'),
      w = cv.clientWidth,
      h = cv.clientHeight,
      r = Math.min(devicePixelRatio || 1, 2.5);
    if (w < 20 || h < 40) return;
    if (cv.width !== Math.round(w * r) || cv.height !== Math.round(h * r)) {
      cv.width = Math.round(w * r);
      cv.height = Math.round(h * r);
    }
    ctx.setTransform(r, 0, 0, r, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const ann = root.querySelector('.row span');
    if (!d) {
      ann.textContent = '';
      return;
    }
    const fd = k === 'spectrum',
      log = Math.log10;
    const [start, end] = spanOf(d, k);
    const [mult, unit] = fd ? (end < 0.01 ? [1000, 'mHz'] : [1, 'Hz']) : seconds(end - start);
    const left = fd ? 45 : 5,
      right = w - 5,
      top = 7,
      bottom = h - 31,
      height = bottom - top;
    const dx = right - left,
      xpos = (x) => left + dx * (fd ? log(x / start) / log(end / start) : (x - start) / (end - start));
    const overlap = ref && spanOf(ref, k)[0] <= end && spanOf(ref, k)[1] >= start;
    const interval = (bottom - top - 8) / 2;
    const series = overlap ? [ref, d] : [d];
    let max = 0,
      min = Infinity;
    for (const a of series)
      for (const j of [1, 2]) {
        for (const sample of a[k][j]) {
          max = Math.max(max, Math.abs(sample));
          if (sample > 0) min = Math.min(min, sample);
        }
      }
    if (!Number.isFinite(max) || max <= 0) return;
    const high = Math.ceil(log(max)),
      low = Math.max(high - 9, Math.floor(log(min)));
    const waveY = (y, j) =>
      fd
        ? top + (height * (high - log(Math.max(y, 10 ** low)))) / (high - low)
        : top + (j - 0.5) * interval + (j === 2 ? 8 : 0) - (y / max) * interval * 0.454;
    const freqAt = (arr, i) =>
      fd ? arr[0][i] : arr[0][0] + (i / (arr[1].length - 1)) * (arr[0][1] - arr[0][0]);
    ann.textContent = fd ? 'Hz⁻¹' : '±' + sci(max);
    const line = (x1, y1, x2, y2, stroke) => {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    ctx.font = '12px Consolas, monospace';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#9fb5d0';
    const peak = !fd && start < 0 && end > 0;
    const count = peak ? 4 : w < 300 ? 2 : w < 460 ? 3 : 4;
    for (let i = 0; i <= count; i++) {
      const frac = i / count,
        t = fd ? start * (end / start) ** frac : start + (end - start) * frac,
        x = left + frac * dx;
      if (peak && w < 250 && (i === 1 || i === 2)) continue;
      const label = digits(t * mult, fd && i !== 0 && i !== count ? 2 : 4) + (i === count ? ' ' + unit : '');
      const tw = ctx.measureText(label).width;
      line(x, top, x, bottom, '#1e2d42');
      ctx.textAlign = 'left';
      ctx.fillText(label, clamp(x - tw / 2, 0, w - tw), h - 14);
    }
    if (fd) {
      ctx.textAlign = 'right';
      for (let v = low; v <= high; v += Math.max(1, Math.ceil((high - low) / 5))) {
        const y = waveY(10 ** v, 1);
        line(left, y, right, y, '#22334c');
        ctx.fillText('1e' + v, left - 6, y);
      }
    } else {
      if (start < 0 && end > 0) {
        ctx.setLineDash([3, 5]);
        line(xpos(0), top, xpos(0), bottom, '#57728c');
        ctx.setLineDash([]);
      }
      for (const j of [1, 2]) {
        const y = waveY(0, j);
        line(left, y, right, y, '#334761');
      }
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top - 1, dx, height + 2);
    ctx.clip();
    for (const a of series) {
      const arr = a[k],
        faint = a !== d;
      for (const j of [1, 2]) {
        const points = new Path2D();
        for (let i = 0; i < arr[j].length; i++) {
          const x = xpos(freqAt(arr, i)),
            y = waveY(arr[j][i], j);
          if (i === 0) points.moveTo(x, y);
          else points.lineTo(x, y);
        }
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        if (faint) {
          ctx.setLineDash([3.6, 4.4]);
          ctx.lineWidth = 1.35;
          ctx.strokeStyle = '#c6d1e998';
          ctx.stroke(points);
          ctx.setLineDash([]);
        } else {
          ctx.strokeStyle = colors[j - 1] + '1c';
          ctx.lineWidth = fd ? 3.5 : 5;
          ctx.stroke(points);
          ctx.strokeStyle = colors[j - 1];
          ctx.lineWidth = fd ? 1.35 : w < 320 ? 1.65 : 1.95;
          ctx.globalAlpha = fd ? 0.81 : 1;
          ctx.stroke(points);
          ctx.globalAlpha = 1;
        }
      }
    }
    ctx.restore();
    cv.setAttribute(
      'aria-label',
      root.querySelector('h3').textContent +
        ' · h+, h× · ' +
        digits(start * mult) +
        ' – ' +
        digits(end * mult) +
        ' ' +
        unit,
    );
    this.tip.hidden = this.pointer == null;
    if (this.pointer == null) return;
    const a = d[k],
      u = clamp((this.pointer - left) / dx, 0, 1);
    let idx = Math.round(u * (a[1].length - 1));
    if (fd) {
      const f = start * (end / start) ** u;
      idx = a[0].findIndex((x) => x >= f);
      if (idx < 0) idx = a[0].length - 1;
      if (idx && f - a[0][idx - 1] < a[0][idx] - f) idx--;
    }
    const t = freqAt(a, idx),
      x = xpos(t);
    line(x, top, x, bottom, '#e2eff699');
    for (const j of [1, 2]) {
      ctx.beginPath();
      ctx.arc(x, waveY(a[j][idx], j), 3.6, 0, Math.PI * 2);
      ctx.fillStyle = colors[j - 1];
      ctx.fill();
    }
    this.tip.textContent = [
      digits(t * mult, 5) + ' ' + unit,
      'h+  ' + sci(a[1][idx]),
      'h×  ' + sci(a[2][idx]),
    ].join('\n');
    const tw = this.tip.offsetWidth;
    this.tip.style.left = clamp(x + tw + 14 > w ? x - tw - 10 : x + 10, 0, w - tw) + 'px';
    this.tip.style.top = '32px';
  }
}

// A viewing aid, independent of the computed gravitational strain.
export function orbit(canvas, button) {
  const c = canvas.getContext('2d'),
    tau = 2 * Math.PI,
    { cos, sin } = Math;
  const images = ['bh-blue', 'bh-gold', 'ns-blue', 'ns-purple', 'sky'].map((name) => {
    const im = new Image();
    im.src = 'assets/' + name + '.webp';
    im.onload = () => (dirty = true);
    return im;
  });
  const quiet = matchMedia('(prefers-reduced-motion:reduce)');
  let w,
    h,
    phi = 0.02,
    rot = 0,
    pitch = 0.48,
    params,
    drag,
    dirty = true,
    running = !quiet.matches;
  function resize() {
    const scale = Math.min(devicePixelRatio, 2);
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    c.setTransform(scale, 0, 0, scale, 0, 0);
    dirty = true;
  }
  new ResizeObserver(resize).observe(canvas);
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, rot, pitch };
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    rot = drag.rot + (4 * (e.clientX - drag.x)) / w;
    pitch = Math.min(1.23, Math.max(-1.23, drag.pitch - (3 * (e.clientY - drag.y)) / h));
    dirty = true;
  };
  canvas.onlostpointercapture = () => (drag = null);
  canvas.ondblclick = () => {
    rot = 0;
    pitch = 0.48;
    dirty = true;
  };
  const icon = () => {
    button.lastElementChild.textContent = running ? 'Ⅱ' : '▶';
    button.setAttribute('aria-pressed', String(running));
  };
  button.onclick = () => {
    running = !running;
    icon();
  };
  quiet.onchange = (e) => {
    if (e.matches) {
      running = false;
      icon();
    }
  };
  icon();
  function draw() {
    if (!params || !w || !h) return;
    const p = params,
      bns = p.source === 'BNS',
      bh = p.source === 'BBH';
    const tex = bns ? [2, 3] : bh ? [0, 1] : [0, 3];
    const rgb = bh ? ['101,220,255', '255,167,70'] : ['101,220,255', '184,148,255'];
    const size = Math.min(w, 2.3 * h),
      a = 0.47 * size;
    const midX = w * 0.58,
      midY = h * 0.49,
      share = 1 / (1 + p.q);
    const precession = Math.hypot(p.s1x, p.s1y, p.s2x, p.s2y);
    const node = 0.36 * phi + rot - 0.5,
      tilt = 0.59 * precession;
    const inclination = pitch + tilt * sin(node);
    const az = rot - 0.24 + tilt * cos(node) * 0.4;
    const pa = -0.1 + tilt * 0.34 * sin(node);
    c.clearRect(0, 0, w, h);
    if (images[4].naturalWidth) c.drawImage(images[4], 0, 0, w, h);
    function point(phase, i) {
      let E = phase;
      for (let n = 0; n < 4; n++) E -= (E - p.e * sin(E) - phase) / (1 - p.e * cos(E));
      const radius = i ? 1 - share : -share;
      const x = radius * (cos(E) - p.e),
        y = radius * Math.sqrt(1 - p.e * p.e) * sin(E);
      const u = cos(az) * x - sin(az) * y,
        v = sin(az) * x + cos(az) * y;
      const depth = v * cos(inclination),
        f = 1 / (1 - 0.22 * depth);
      return { i, x: a * f * u, y: a * f * (v * sin(inclination) + pa * u), depth, f };
    }
    const stars = [point(phi, 0), point(phi, 1)];
    const cx = (stars[0].x + stars[1].x) * 0.34,
      cy = (stars[0].y + stars[1].y) * 0.42;
    const radii = bns ? [0.073, 0.07] : bh ? [0.092, 0.058] : [0.093, 0.059];
    let scale = 1;
    for (const { x, y, i, f } of stars) {
      const r = radii[i] * size * f;
      scale = Math.min(scale, (h * 0.407) / (Math.abs(y - cy) + r), (w * 0.351) / (Math.abs(x - cx) + r));
    }
    c.save();
    c.translate(midX, midY);
    c.scale(scale, scale);
    c.translate(-cx, -cy);
    for (let i = 0; i < 2; i++) {
      for (let n = 0; n < 40; n++) {
        const s = (1 - n / 40) ** 3;
        c.beginPath();
        for (let j = 0; j <= 4; j++) {
          const p = point(phi - (tau * (n + j * 0.25)) / 40, i);
          if (j) c.lineTo(p.x, p.y);
          else c.moveTo(p.x, p.y);
        }
        c.lineCap = 'round';
        c.lineWidth = 0.85 + 1.35 * s;
        c.strokeStyle = 'rgba(' + rgb[i] + ',' + (0.19 + 0.55 * s) + ')';
        c.stroke();
        c.lineWidth = 4 + 5 * s;
        c.strokeStyle = 'rgba(' + rgb[i] + ',' + (0.025 + 0.055 * s) + ')';
        c.stroke();
      }
    }
    for (const { i, x, y, f } of stars.sort((p, q) => p.depth - q.depth)) {
      const map = images[tex[i]];
      if (!map.naturalWidth) continue;
      c.save();
      c.translate(x, y);
      const r = radii[i] * size * f;
      const dir = i ? 1 : -1;
      if (tex[i] > 1) {
        const t = 1 + (i ? p.lambda2 : p.lambda1) * 0.000045;
        c.rotate(Math.atan2(stars[0].y - stars[1].y, stars[0].x - stars[1].x));
        c.scale(t, 1 / t);
      } else c.rotate(-0.13 + dir * 0.11 + 0.19 * precession * sin(node + dir));
      c.drawImage(map, -r * 6.29, -r * 3.62, r * 12.58, r * 7.24);
      c.restore();
    }
    c.restore();
  }
  let prev = performance.now();
  function frame(now) {
    if (running && !drag) phi += Math.min(0.068, (now - prev) / 1000) * 0.69;
    if (dirty || running) {
      draw();
      dirty = false;
    }
    prev = now;
    requestAnimationFrame(frame);
  }
  resize();
  requestAnimationFrame(frame);
  return (p) => {
    params = p;
    phi = 0.02;
    dirty = true;
  };
}

import { binaryScene } from './scene.js?v=1';

export function orbit(canvas, button) {
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let params,
    last = 0,
    time = 0,
    playing = !motion.matches,
    dirty = true;
  const scene = binaryScene(canvas, true, () => {
    dirty = true;
  });
  function updateButton() {
    button.lastElementChild.textContent = playing ? 'Ⅱ' : '▶';
    button.setAttribute('aria-pressed', String(playing));
  }
  button.onclick = () => {
    playing = !playing;
    updateButton();
  };
  motion.onchange = (e) => {
    if (e.matches) {
      playing = false;
      updateButton();
    }
  };
  updateButton();
  function tick(now) {
    requestAnimationFrame(tick);
    if (!dirty && (!playing || scene.dragging() || now - last < 15)) return;
    const step = Math.min(0.075, (now - last) / 1000);
    last = now;
    if (playing && !scene.dragging()) time += step;
    if (params && (playing || dirty)) {
      scene.render(params, time);
      dirty = false;
    }
  }
  requestAnimationFrame(tick);
  return (p) => {
    if (p.source !== params?.source) {
      time = 0;
      scene.reset();
    }
    params = p;
    dirty = true;
  };
}

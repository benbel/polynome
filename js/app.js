const TICK_MS = 25;
const AHEAD = 0.1;
const HIDDEN_AHEAD = 2;
const FADE = 0.04;
const SLICE_LEAD = 0.02;
const SLICE_TAIL = 0.15;

const s = {
  manifest: null,
  settings: null,
  bank: '',
  scale: '',
  bpm: 0,
  rows: [],
  focus: 0,
  banks: {},
  edited: {},
  ctx: null,
  input: null,
  output: null,
  tones: {},
  live: new Set(),
  playing: false,
  step: 0,
  shown: 0,
  nextTime: 0,
  queue: [],
  timer: null,
  cells: [],
  steps: [],
  ink: '',
  font: '',
  light: '',
  labels: [],
  };

function el(id) {
  return document.getElementById(id);
}

function status(text) {
  el('status').textContent = text;
}

function copy(value) {
  return JSON.parse(JSON.stringify(value));
}

function pattern(column) {
  return s.banks[s.bank][column];
}

function level(p, step) {
  return p[step % p.length];
}

function activeRows() {
  return (
    s.rows
    .map((column, row) => ({ row, column }))
    .filter(entry => entry.column >= 0)
    );
}

function gcd(a, b) {
  return b === 0 ? a : gcd(b, a % b);
}

function cycle() {
  return (
    activeRows()
    .map(entry => pattern(entry.column).length)
    .reduce((acc, n) => (acc * n) / gcd(acc, n), 1)
    );
}

function decode(data) {
  return new Promise((resolve, reject) => {
    const result = s.ctx.decodeAudioData(data, resolve, reject);
    if (result && result.then) {
      result.then(resolve, reject);
    }
  });
}

async function fetchAudio(name) {
  const response = await fetch('assets/' + name);
  if (!response.ok) {
    throw new Error(name + ' ' + response.status);
  }
  return decode(await response.arrayBuffer());
}

function slice(sprite, start, duration) {
  const rate = sprite.sampleRate;
  const from = Math.max(0, Math.round((start - SLICE_LEAD) * rate));
  const to = Math.min(sprite.length, Math.round((start + duration + SLICE_TAIL) * rate));
  const out = s.ctx.createBuffer(sprite.numberOfChannels, to - from, rate);
  for (let ch = 0; ch < sprite.numberOfChannels; ch++) {
    out.copyToChannel(sprite.getChannelData(ch).subarray(from, to), ch);
  }
  return out;
}

async function loadScale(name) {
  if (s.tones[name]) {
    return;
  }
  const entry = s.manifest.scales.find(x => x.name === name);
  const sprite = await fetchAudio(entry.sprite);
  s.tones[name] = entry.offsets.map(o => slice(sprite, o[0], o[1]));
}

async function buildAudio() {
  const Ctor = window.AudioContext || window.webkitAudioContext;
  s.ctx = new Ctor();
  if (navigator.audioSession) {
    navigator.audioSession.type = 'playback';
  }
  const ctx = s.ctx;
  const set = s.settings;

  s.output = ctx.createGain();
  s.output.connect(ctx.destination);
  const comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -14;
  comp.ratio.value = 4;
  comp.connect(s.output);

  s.input = ctx.createGain();
  s.input.gain.value = set.gain;
  s.input.connect(comp);

  const reverb = ctx.createConvolver();
  reverb.buffer = await fetchAudio(s.manifest.reverb);
  const reverbSend = ctx.createGain();
  reverbSend.gain.value = set.reverbSend;
  s.input.connect(reverbSend).connect(reverb).connect(comp);

  const left = ctx.createDelay(2);
  const right = ctx.createDelay(2);
  left.delayTime.value = set.delayTimes[0];
  right.delayTime.value = set.delayTimes[1];
  const feedback = ctx.createGain();
  feedback.gain.value = set.delayFeedback;
  const dark = ctx.createBiquadFilter();
  dark.frequency.value = set.delayTone;
  const delaySend = ctx.createGain();
  delaySend.gain.value = set.delaySend;
  s.input.connect(delaySend).connect(left).connect(right).connect(dark).connect(feedback).connect(left);
  const panLeft = ctx.createStereoPanner();
  const panRight = ctx.createStereoPanner();
  panLeft.pan.value = -0.75;
  panRight.pan.value = 0.75;
  left.connect(panLeft).connect(comp);
  right.connect(panRight).connect(comp);

  const unlock = () => {
    if (ctx.state !== 'running') {
      ctx.resume();
    }
    const src = ctx.createBufferSource();
    src.buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
    src.connect(ctx.destination);
    src.start(0);
  };
  for (const name of ['pointerdown', 'touchstart', 'keydown']) {
    window.addEventListener(name, unlock, { capture: true, passive: true });
  }
}

function play(row, gain, time) {
  const src = s.ctx.createBufferSource();
  src.buffer = s.tones[s.scale][row];
  const amp = s.ctx.createGain();
  amp.gain.value = gain;
  src.connect(amp).connect(s.input);
  src.start(time);
  s.live.add(src);
  src.onended = () => {
    s.live.delete(src);
    amp.disconnect();
  };
}

function scheduleStep(step, time) {
  for (const entry of activeRows()) {
    const gain = level(pattern(entry.column), step);
    if (gain > 0) {
      play(entry.row, gain, time);
    }
  }
}

function scheduler() {
  const now = s.ctx.currentTime;
  const horizon = now + (document.hidden ? HIDDEN_AHEAD : AHEAD);
  const stepSeconds = 60 / (s.bpm * s.settings.stepsPerBeat);
  if (s.nextTime < now - 0.5) {
    s.nextTime = now;
  }
  while (s.nextTime < horizon) {
    scheduleStep(s.step, s.nextTime);
    s.queue.push({ step: s.step, time: s.nextTime });
    s.nextTime += stepSeconds;
    s.step += 1;
  }
}

function start() {
  if (s.playing) {
    return;
  }
  s.ctx.resume();
  const t = s.ctx.currentTime;
  s.output.gain.cancelScheduledValues(t);
  s.output.gain.setValueAtTime(1, t);
  s.playing = true;
  s.step = 0;
  s.queue = [];
  s.nextTime = t + 0.05;
  s.timer = setInterval(scheduler, TICK_MS);
  scheduler();
  requestAnimationFrame(frame);
  paintControls();
}

function stop() {
  clearInterval(s.timer);
  s.playing = false;
  const t = s.ctx.currentTime;
  s.output.gain.setValueAtTime(s.output.gain.value, t);
  s.output.gain.linearRampToValueAtTime(0, t + FADE);
  for (const src of s.live) {
    src.stop(t + FADE);
  }
  s.live.clear();
  s.shown = 0;
  paint();
  paintControls();
}

function frame() {
  if (!s.playing) {
    return;
  }
  const now = s.ctx.currentTime;
  let changed = false;
  while (s.queue.length > 0 && s.queue[0].time <= now) {
    s.shown = s.queue.shift().step;
    changed = true;
  }
  if (changed) {
    paint();
  }
  requestAnimationFrame(frame);
}

function cellClass(row, col) {
  const column = s.rows[row];
  if (column < 0) {
    return 'cell';
  }
  const last = s.manifest.columns - 1;
  const lit = level(pattern(column), s.shown + last - col) > 0;
  if (s.playing && lit && col === last) {
    return 'cell trig';
  }
  if (col === column) {
    return 'cell on';
  }
  return lit ? 'cell lit' : 'cell';
}

function stepClass(i) {
  const p = pattern(s.focus);
  if (i >= p.length) {
    return 'cell out';
  }
  const used = s.rows.includes(s.focus);
  const here = s.playing && used && s.shown % p.length === i;
  if (here) {
    return p[i] > 0 ? 'cell trig' : 'cell lit';
  }
  return p[i] > 0 ? 'cell on' : 'cell';
}

function setClass(node, name) {
  if (node.className !== name) {
    node.className = name;
  }
}

function paint() {
  s.cells.forEach((line, row) => line.forEach((node, col) => setClass(node, cellClass(row, col))));
  s.steps.forEach((node, i) => setClass(node, stepClass(i)));
  paintPlot();
}

function paintPlot() {
  const canvas = el('plot');
  const active = activeRows();
  const n = cycle();
  const span = Math.min(n, s.settings.plotSpan);
  const first = n <= span ? 0 : Math.floor(s.shown / span) * span;
  const where = n <= span ? s.shown % n : s.shown - first;
  const lane = 12;
  const box = el('grid').getBoundingClientRect();
  const inset = s.cells[0][0].getBoundingClientRect().left - box.left;
  const width = box.width - inset;
  const height = (active.length + 2) * lane + 26;
  const ratio = window.devicePixelRatio || 1;

  canvas.style.marginLeft = inset + 'px';
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.visibility = active.length > 0 ? 'visible' : 'hidden';
  const g = canvas.getContext('2d');
  g.scale(ratio, ratio);

  const dx = width / span;
  const bar = Math.max(1, Math.min(2, dx - 1));
  const counts = new Array(span).fill(0);
  g.fillStyle = s.ink;
  active.forEach((entry, k) => {
    const p = pattern(entry.column);
    for (let i = 0; i < span; i++) {
      const v = level(p, first + i);
      if (v > 0) {
        counts[i] += 1;
        g.fillRect(i * dx, (k + 1) * lane - v * (lane - 3), bar, v * (lane - 3));
      }
    }
  });

  const base = (active.length + 2) * lane;
  counts.forEach((count, i) => {
    if (count > 1) {
      const h = (count / active.length) * (lane - 2);
      g.fillRect(i * dx, base - h, bar, h);
    }
  });

  if (s.playing) {
    g.fillStyle = s.light;
    g.fillRect(where * dx, 0, 1, base);
  }

  g.fillStyle = s.ink;
  g.font = '13px ' + s.font;
  const label = n <= span ? `Repeats every ${n} steps` : `Repeats every ${n} steps, showing ${first} to ${first + span}`;
  g.fillText(label, 0, base + 18);
}

function paintControls() {
  el('play').textContent = s.playing ? 'Stop' : 'Play';
  el('bpm').textContent = s.bpm + ' BPM';
  for (const node of document.querySelectorAll('[data-bank]')) {
    node.classList.toggle('sel', node.dataset.bank === s.bank);
  }
  for (const node of document.querySelectorAll('[data-scale]')) {
    node.classList.toggle('sel', node.dataset.scale === s.scale);
  }
  const p = pattern(s.focus);
  const hits = p.filter(v => v > 0).length;
  el('focus').textContent = `Pattern ${s.focus + 1}`;
  el('hits').textContent = `${hits} ${hits === 1 ? 'hit' : 'hits'}`;
  el('length').textContent = `${p.length} ${p.length === 1 ? 'step' : 'steps'}`;
  const notes = s.manifest.scales.find(x => x.name === s.scale).notes;
  s.labels.forEach((node, row) => {
    node.textContent = notes[row].toUpperCase();
  });
}

function save() {
  const state = { b: s.bank, s: s.scale, t: s.bpm, r: s.rows, f: s.focus, p: {} };
  for (const name of Object.keys(s.edited)) {
    state.p[name] = s.banks[name];
  }
  history.replaceState(null, '', '#' + encodeURIComponent(JSON.stringify(state)));
}

function validRows(rows) {
  const m = s.manifest;
  return (
    Array.isArray(rows)
    && rows.length === m.rows
    && rows.every(c => Number.isInteger(c) && c >= -1 && c < m.columns)
    );
}

function validBank(bank) {
  const m = s.manifest;
  return (
    Array.isArray(bank)
    && bank.length === m.columns
    && bank.every(p => Array.isArray(p) && p.length >= 1 && p.length <= m.columns)
    && bank.every(p => p.every(v => typeof v === 'number' && v >= 0 && v <= 1))
    );
}

function restore() {
  const d = s.manifest.defaults;
  let state = {};
  try {
    state = JSON.parse(decodeURIComponent(location.hash.slice(1)) || '{}');
  } catch (e) {
    status('Could not read the link, starting fresh.');
  }
  const names = s.manifest.banks.map(b => b.name);
  const scales = s.manifest.scales.map(x => x.name);
  for (const bank of s.manifest.banks) {
    s.banks[bank.name] = copy(bank.patterns);
  }
  for (const name of Object.keys(state.p || {})) {
    if (names.includes(name) && validBank(state.p[name])) {
      s.banks[name] = state.p[name];
      s.edited[name] = true;
    }
  }
  s.bank = names.includes(state.b) ? state.b : d.bank;
  s.scale = scales.includes(state.s) ? state.s : d.scale;
  s.bpm = Math.min(s.settings.tempo[1], Math.max(s.settings.tempo[0], Number(state.t) || d.bpm));
  s.rows = validRows(state.r) ? state.r : copy(d.rows);
  s.focus = Number.isInteger(state.f) && state.f >= 0 && state.f < s.manifest.columns ? state.f : 0;
}

function changed() {
  save();
  paint();
  paintControls();
}

function press(row, col) {
  s.rows[row] = s.rows[row] === col ? -1 : col;
  s.focus = col;
  if (!s.playing) {
    start();
  }
  changed();
}

function toggleStep(i) {
  const p = pattern(s.focus);
  if (i >= p.length) {
    return;
  }
  p[i] = p[i] > 0 ? 0 : (i === 0 ? s.settings.accent : s.settings.offbeat);
  s.edited[s.bank] = true;
  changed();
}

function setTempo(bpm) {
  s.bpm = Math.min(s.settings.tempo[1], Math.max(s.settings.tempo[0], bpm));
  changed();
}

function setLength(n) {
  if (n < 1 || n > s.manifest.columns) {
    return;
  }
  const p = pattern(s.focus);
  const next = [];
  for (let i = 0; i < n; i++) {
    next.push(i < p.length ? p[i] : 0);
  }
  s.banks[s.bank][s.focus] = next;
  s.edited[s.bank] = true;
  changed();
}

function setHits(k) {
  const p = pattern(s.focus);
  if (k < 0 || k > p.length) {
    return;
  }
  s.banks[s.bank][s.focus] = copy(s.manifest.euclid[p.length][k]);
  s.edited[s.bank] = true;
  changed();
}

function rotate(by) {
  const p = pattern(s.focus);
  const n = p.length;
  s.banks[s.bank][s.focus] = p.map((v, i) => p[(((i - by) % n) + n) % n]);
  s.edited[s.bank] = true;
  changed();
}

function hitCount() {
  return pattern(s.focus).filter(v => v > 0).length;
}

function randomize() {
  const cols = s.manifest.columns;
  s.rows = s.rows.map(() => (Math.random() < 0.5 ? Math.floor(Math.random() * cols) : -1));
  changed();
}

function revert() {
  s.banks[s.bank] = copy(s.manifest.banks.find(b => b.name === s.bank).patterns);
  delete s.edited[s.bank];
  changed();
}

function button(text, onClick, data) {
  const node = document.createElement('button');
  node.textContent = text;
  node.addEventListener('click', onClick);
  Object.assign(node.dataset, data || {});
  return node;
}

function cellNode(onClick) {
  const node = document.createElement('div');
  node.className = 'cell';
  node.addEventListener('pointerdown', onClick);
  return node;
}

function buildUI() {
  const m = s.manifest;
  for (const bank of m.banks) {
    el('banks').append(button(bank.label, () => {
      s.bank = bank.name;
      changed();
    }, { bank: bank.name }));
  }
  for (const scale of m.scales) {
    el('scales').append(button(scale.label, async () => {
      await loadScale(scale.name);
      s.scale = scale.name;
      changed();
    }, { scale: scale.name }));
  }

  const grid = el('grid');
  for (let r = 0; r < m.rows; r++) {
    const label = document.createElement('span');
    label.className = 'label';
    grid.append(label);
    s.labels.push(label);
    s.cells.push([]);
    for (let c = 0; c < m.columns; c++) {
      const node = cellNode(() => press(r, c));
      grid.append(node);
      s.cells[r].push(node);
    }
  }
  const spacer = document.createElement('span');
  spacer.className = 'label';
  el('steps').append(spacer);
  for (let i = 0; i < m.columns; i++) {
    const node = cellNode(() => toggleStep(i));
    el('steps').append(node);
    s.steps.push(node);
  }

  el('slower').addEventListener('click', () => setTempo(s.bpm - s.settings.tempoStep));
  el('faster').addEventListener('click', () => setTempo(s.bpm + s.settings.tempoStep));
  el('shorter').addEventListener('click', () => setLength(pattern(s.focus).length - 1));
  el('longer').addEventListener('click', () => setLength(pattern(s.focus).length + 1));
  el('fewer').addEventListener('click', () => setHits(hitCount() - 1));
  el('more').addEventListener('click', () => setHits(hitCount() + 1));
  el('left').addEventListener('click', () => rotate(-1));
  el('right').addEventListener('click', () => rotate(1));
  el('play').addEventListener('click', () => (s.playing ? stop() : start()));
  el('restart').addEventListener('click', () => {
    stop();
    start();
  });
  el('random').addEventListener('click', randomize);
  el('clear').addEventListener('click', () => {
    s.rows = s.rows.map(() => -1);
    changed();
  });
  el('revert').addEventListener('click', revert);
  window.addEventListener('keydown', e => {
    if (e.code === 'Space') {
      e.preventDefault();
      el('play').click();
    }
  });
  window.addEventListener('resize', paint);

  const css = getComputedStyle(document.documentElement);
  s.ink = css.getPropertyValue('--ink').trim();
  s.font = css.getPropertyValue('--font').trim();
  s.light = css.getPropertyValue('--light').trim();
}

async function init() {
  try {
    const response = await fetch('assets/manifest.json');
    if (!response.ok) {
      throw new Error('Assets missing. Run python build/build.py first.');
    }
    s.manifest = await response.json();
    s.settings = s.manifest.settings;
    restore();
    await buildAudio();
    await loadScale(s.scale);
  } catch (e) {
    status(e.message);
    return;
  }
  buildUI();
  el('main').hidden = false;
  changed();
}

init();

// Transformer X-ray front end. No framework, no build step: nginx serves this as is.

const API = new URLSearchParams(location.search).get("api") ?? ""; // e.g. ?api=http://localhost:8000
const SVG = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

const state = {
  data: null,
  layer: 0,       // 0-based
  head: -1,       // -1 = average of all heads
  skipSpecial: true,
  focus: null,    // token index being traced
  embLayer: 0,
  ready: false,
  playing: null,
};

/* ---------------- API ---------------- */

async function checkHealth() {
  try {
    const res = await fetch(`${API}/api/health`);
    const body = await res.json();
    $("model-name").textContent = body.model;
    if (res.ok) return setStatus("ready", "Model ready");
    if (body.status === "error") return setStatus("error", "Model failed to load");
    setStatus("loading", "Model loading (first run downloads it)");
  } catch {
    setStatus("error", "Can't reach the API");
  }
  setTimeout(checkHealth, 3000);
}

function setStatus(kind, text) {
  $("status").dataset.state = kind;
  $("status-text").textContent = text;
  const firstTime = kind === "ready" && !state.ready;
  state.ready = kind === "ready";
  if (firstTime && !state.data) scan();
}

async function scan() {
  const text = $("text").value.trim();
  if (!text) return showError("Type a sentence to scan.");
  showError(null);
  $("scan-btn").disabled = true;
  $("scan-btn").textContent = "Scanning";
  try {
    const res = await fetch(`${API}/api/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(body.detail) ? "Sentences can be up to 500 characters." : body.detail;
      throw new Error(detail || `The API returned ${res.status}.`);
    }
    load(body);
  } catch (err) {
    showError(err instanceof TypeError ? "Can't reach the API. Is the api container running?" : err.message);
  } finally {
    $("scan-btn").disabled = false;
    $("scan-btn").textContent = "Scan";
  }
}

function showError(msg) {
  $("error").hidden = !msg;
  $("error").textContent = msg ?? "";
}

/* ---------------- data helpers ---------------- */

let scanCount = 0;
const scanKey = () => String(scanCount);
const label = (t) => t.replace(/^##/, "").replace(/^[Ġ▁]/, "");
const isPiece = (t) => t.startsWith("##");

function visible() {
  const { tokens, special } = state.data;
  return tokens.map((_, i) => i).filter((i) => !(state.skipSpecial && special[i]));
}

// Attention for the chosen layer/head, limited to visible tokens, rows renormalised.
function matrix() {
  const heads = state.data.attention[state.layer];
  const idx = visible();
  const pick = state.head === -1 ? heads : [heads[state.head]];
  return idx.map((i) => {
    const row = idx.map((j) => pick.reduce((s, h) => s + h[i][j], 0) / pick.length);
    const sum = row.reduce((a, b) => a + b, 0) || 1;
    return row.map((v) => v / sum);
  });
}

/* ---------------- rendering ---------------- */

function load(data) {
  scanCount += 1;
  state.data = data;
  state.layer = Math.min(state.layer, data.num_layers - 1);
  state.head = state.head >= data.num_heads ? -1 : state.head;
  state.embLayer = data.num_layers;
  state.focus = null;

  $("layer").max = data.num_layers;
  $("layer").value = state.layer + 1;
  $("emb-layer").max = data.num_layers;
  $("emb-layer").value = state.embLayer;
  $("truncated").hidden = !data.truncated;
  $("model-name").textContent = data.model;
  $("results").hidden = false;
  $("empty").hidden = true;

  renderHeads();
  renderAll();
  renderMasks();
}

function renderAll() {
  $("layer-out").textContent = state.layer + 1;
  $("emb-out").textContent = state.embLayer;
  renderTokens();
  renderLines();
  renderGrid();
  renderMap();
}

// Built once per scan; hovering only toggles a class, so the element under
// the mouse is never swapped out mid-hover.
function renderTokens() {
  const ol = $("tokens");
  if (ol.dataset.scan === scanKey()) {
    ol.querySelectorAll("li").forEach((li, i) => li.classList.toggle("focus", state.focus === i));
    return;
  }
  ol.dataset.scan = scanKey();
  const { tokens, special } = state.data;
  ol.replaceChildren(
    ...tokens.map((t, i) => {
      const li = document.createElement("li");
      li.textContent = label(t);
      const n = document.createElement("small");
      n.textContent = i;
      li.append(n);
      li.classList.toggle("special", special[i]);
      li.classList.toggle("piece", isPiece(t));
      li.classList.toggle("focus", state.focus === i);
      if (isPiece(t)) li.title = "Part of the word before it";
      li.addEventListener("mouseenter", () => setFocus(i));
      li.addEventListener("mouseleave", () => setFocus(null));
      return li;
    }),
  );
}

function renderHeads() {
  const wrap = $("heads");
  const make = (h, text) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.textContent = text;
    b.setAttribute("aria-checked", String(state.head === h));
    b.title = h === -1 ? "Average of every head in this layer" : `Head ${h + 1}`;
    b.addEventListener("click", () => {
      state.head = h;
      renderHeads();
      renderAll();
    });
    return b;
  };
  wrap.replaceChildren(
    make(-1, "All heads"),
    ...Array.from({ length: state.data.num_heads }, (_, h) => make(h, h + 1)),
  );
}

function renderLines() {
  const svg = $("lines");
  const idx = visible();
  const m = matrix();
  const rowH = 24, top = 14, W = 420, lx = 150, rx = 270;
  const H = top * 2 + rowH * (idx.length - 1);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const y = (k) => top + k * rowH;
  const f = idx.indexOf(state.focus);
  const nodes = [];

  m.forEach((row, a) =>
    row.forEach((w, b) => {
      if (w < 0.02) return;
      const on = f === -1 || f === a;
      const ln = document.createElementNS(SVG, "line");
      ln.setAttribute("x1", lx); ln.setAttribute("y1", y(a));
      ln.setAttribute("x2", rx); ln.setAttribute("y2", y(b));
      ln.setAttribute("stroke-width", (0.6 + w * 4).toFixed(2));
      ln.setAttribute("stroke-opacity", on ? Math.min(1, 0.15 + w * 1.2).toFixed(2) : 0.04);
      if (f === a) ln.classList.add("focus");
      nodes.push(ln);
    }),
  );

  idx.forEach((i, k) => {
    for (const side of ["left", "right"]) {
      const t = document.createElementNS(SVG, "text");
      t.textContent = label(state.data.tokens[i]);
      t.setAttribute("x", side === "left" ? lx - 10 : rx + 10);
      t.setAttribute("y", y(k));
      t.setAttribute("dominant-baseline", "middle");
      t.setAttribute("text-anchor", side === "left" ? "end" : "start");
      if (side === "left" && f === k) t.classList.add("focus");
      if (side === "right" && f !== -1) {
        const w = m[f][k];
        t.style.fillOpacity = Math.min(1, 0.35 + w * 1.5).toFixed(2);
      }
      nodes.push(t);
    }
  });
  svg.replaceChildren(...nodes);
  linesGeom = { top, rowH, rx, idx };
}

// One listener on the whole SVG: work out which row the pointer is on.
let linesGeom = null;
$("lines").addEventListener("mousemove", (e) => {
  if (!linesGeom) return;
  const svg = e.currentTarget;
  const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const { top, rowH, rx, idx } = linesGeom;
  if (pt.x > rx) return;
  const k = Math.round((pt.y - top) / rowH);
  setFocus(k >= 0 && k < idx.length ? idx[k] : null);
});
$("lines").addEventListener("mouseleave", () => setFocus(null));

// film -> teal -> bone -> marker
const STOPS = [[16, 34, 45], [43, 90, 110], [216, 241, 242], [244, 185, 66]];
function color(v) {
  const x = Math.pow(Math.max(0, Math.min(1, v)), 0.6) * (STOPS.length - 1);
  const i = Math.min(Math.floor(x), STOPS.length - 2), t = x - i;
  const c = STOPS[i].map((a, k) => Math.round(a + (STOPS[i + 1][k] - a) * t));
  return `rgb(${c})`;
}

let gridGeom = null;
function renderGrid() {
  const canvas = $("grid");
  const idx = visible();
  const m = matrix();
  const n = idx.length;
  const css = canvas.parentElement.clientWidth;
  const pad = 84;
  const cell = Math.max(6, (css - pad) / n);
  const size = pad + cell * n;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = size * dpr;
  canvas.height = size * dpr;
  canvas.style.height = `${size}px`;
  canvas.style.width = `${size}px`;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, size, size);

  const max = Math.max(...m.flat()) || 1;
  m.forEach((row, a) =>
    row.forEach((w, b) => {
      ctx.fillStyle = color(w / max);
      ctx.fillRect(pad + b * cell, pad + a * cell, Math.ceil(cell), Math.ceil(cell));
    }),
  );

  const font = getComputedStyle(document.body).fontFamily;
  ctx.font = `${Math.min(13, cell * 0.8)}px ${font}`;
  ctx.fillStyle = "#86a9b6";
  ctx.textBaseline = "middle";
  const f = idx.indexOf(state.focus);
  idx.forEach((i, k) => {
    const text = label(state.data.tokens[i]).slice(0, 10);
    ctx.fillStyle = k === f ? "#f4b942" : "#86a9b6";
    ctx.textAlign = "right";
    ctx.fillText(text, pad - 6, pad + (k + 0.5) * cell);
    ctx.save();
    ctx.translate(pad + (k + 0.5) * cell, pad - 6);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "left";
    ctx.fillText(text, 0, 0);
    ctx.restore();
  });

  if (f !== -1) {
    ctx.strokeStyle = "#f4b942";
    ctx.lineWidth = 2;
    ctx.strokeRect(pad, pad + f * cell, cell * n, cell);
  }
  gridGeom = { pad, cell, idx, m };
}

function renderMap() {
  const svg = $("map");
  const pts = state.data.embeddings[state.embLayer];
  const idx = visible();
  // Match the drawing size to the real width so labels stay readable on phones.
  const W = Math.round(Math.min(960, Math.max(320, svg.clientWidth || 960)));
  const H = Math.round(Math.max(320, W * 0.44));
  const px = ([x, y]) => [W / 2 + x * (W / 2 - 60), H / 2 - y * (H / 2 - 30)];

  // Build the points once per scan (and size) so CSS can animate them between layers.
  const key = `${scanKey()}:${W}`;
  if (svg.dataset.scan !== key) {
    svg.dataset.scan = key;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const axes = [
      ["line", { x1: 20, y1: H / 2, x2: W - 20, y2: H / 2, class: "axis" }],
      ["line", { x1: W / 2, y1: 14, x2: W / 2, y2: H - 14, class: "axis" }],
    ].map(([tag, attrs]) => {
      const el = document.createElementNS(SVG, tag);
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      return el;
    });
    const groups = state.data.tokens.map((t, i) => {
      const g = document.createElementNS(SVG, "g");
      g.classList.add("pt");
      g.dataset.i = i;
      const c = document.createElementNS(SVG, "circle");
      c.setAttribute("r", 4.5);
      const tx = document.createElementNS(SVG, "text");
      tx.textContent = label(t);
      tx.setAttribute("x", 8);
      tx.setAttribute("y", -7);
      g.append(c, tx);
      g.addEventListener("mouseenter", () => setFocus(i));
      g.addEventListener("mouseleave", () => setFocus(null));
      return g;
    });
    svg.replaceChildren(...axes, ...groups);
  }

  svg.querySelectorAll(".pt").forEach((g) => {
    const i = Number(g.dataset.i);
    const [x, y] = px(pts[i]);
    g.style.transform = `translate(${x}px, ${y}px)`;
    g.style.display = idx.includes(i) ? "" : "none";
    g.classList.toggle("special", state.data.special[i]);
    g.classList.toggle("focus", state.focus === i);
  });
}

function renderMasks() {
  const masks = state.data.masks;
  $("mask-block").hidden = masks.length === 0;
  $("masks").replaceChildren(
    ...masks.map((mk) => {
      const wrap = document.createElement("div");
      wrap.className = "guesses";
      const top = mk.guesses[0]?.score || 1;
      mk.guesses.forEach((g) => {
        const row = document.createElement("div");
        row.className = "guess";
        const word = document.createElement("span");
        word.className = "word";
        word.textContent = label(g.token);
        const bar = document.createElement("div");
        bar.className = "bar";
        const fill = document.createElement("span");
        fill.style.transform = `scaleX(${g.score / top})`;
        bar.append(fill);
        const pct = document.createElement("span");
        pct.className = "pct";
        pct.textContent = `${(g.score * 100).toFixed(1)}%`;
        row.append(word, bar, pct);
        wrap.append(row);
      });
      return wrap;
    }),
  );
}

function setFocus(i) {
  if (i !== null && !visible().includes(i)) i = null;
  if (state.focus === i) return;
  state.focus = i;
  renderTokens();
  renderLines();
  renderGrid();
  renderMap();
}

/* ---------------- events ---------------- */

$("scan-form").addEventListener("submit", (e) => {
  e.preventDefault();
  scan();
});

document.querySelectorAll("[data-sample]").forEach((b) =>
  b.addEventListener("click", () => {
    $("text").value = b.dataset.sample;
    scan();
  }),
);

$("layer").addEventListener("input", (e) => {
  state.layer = Number(e.target.value) - 1;
  renderAll();
});

$("emb-layer").addEventListener("input", (e) => {
  stopPlay();
  state.embLayer = Number(e.target.value);
  renderAll();
});

$("skip-special").addEventListener("change", (e) => {
  state.skipSpecial = e.target.checked;
  state.focus = null;
  renderAll();
});

function stopPlay() {
  clearInterval(state.playing);
  state.playing = null;
  $("play").textContent = "Play";
}

$("play").addEventListener("click", () => {
  if (state.playing) return stopPlay();
  $("play").textContent = "Pause";
  state.embLayer = 0;
  renderAll();
  $("emb-layer").value = 0;
  state.playing = setInterval(() => {
    if (state.embLayer >= state.data.num_layers) return stopPlay();
    state.embLayer += 1;
    $("emb-layer").value = state.embLayer;
    renderAll();
  }, 900);
});

$("grid").addEventListener("mousemove", (e) => {
  if (!gridGeom) return;
  const { pad, cell, idx, m } = gridGeom;
  const r = e.currentTarget.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  const a = Math.floor((y - pad) / cell), b = Math.floor((x - pad) / cell);
  const tip = $("tip");
  if (a < 0 || b < 0 || a >= idx.length || b >= idx.length) return (tip.hidden = true);
  const from = label(state.data.tokens[idx[a]]), to = label(state.data.tokens[idx[b]]);
  tip.textContent = `${from} → ${to}: ${(m[a][b] * 100).toFixed(0)}%`;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
  tip.hidden = false;
});
$("grid").addEventListener("mouseleave", () => ($("tip").hidden = true));

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (!state.data) return;
    renderGrid();
    renderMap();
  }, 150);
});

checkHealth();

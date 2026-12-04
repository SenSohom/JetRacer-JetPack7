"use strict";

const $ = (id) => document.getElementById(id);
const MODES = ["drive", "collect", "train", "selfdrive", "obstacles"];
const GOAL = 200; // images to aim for
let state = null;
let mode = "drive";
let lastToast = null;
let lastSnapshot = null;
let epochs = 25;
let trainSettings = null;
let lastRunsKey = null;
let networksFilled = false;

async function api(path, body = {}) {
  try {
    const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    return await res.json();
  } catch (e) {
    toast("Simulator not responding: is start_simulator.py still running?", "error");
    return null;
  }
}

/* ---------------- modes ---------------- */
const HINTS = {  // [keys, description]; plain text instead of keys when the first entry starts with "~"
  drive: [[["↑", "↓", "←", "→"], "drive"], [["Space"], "stop"], [["~Click the map"], "to move the car"]],
  collect: [[["~Click"], "save image"], [["W", "S"], "move"], [["A", "D"], "slide"], [["Q", "E"], "turn"],
            [["R"], "random"], [["F"], "recovery"], [["U"], "undo"], [["?"], "more"]],
  train: [[["Enter"], "train"], [["?"], "all shortcuts"]],
  selfdrive: [[["Space"], "start / stop"], [["Backspace"], "back to start"]],
  obstacles: [[["~Click the map"], "move the car"], [["N"], "new layout"], [["L"], "lighting"], [["O"], "in front of one"]],
};
const OBS_HINTS = {
  course: [[["~Click the map"], "move the car"], [["W", "S"], "move"], [["A", "D"], "slide"], [["O"], "in front of one"], [["N"], "new layout"], [["B"], "labels"]],
  photos: [[["~Click the camera"], "take a picture"], [["W", "S"], "move"], [["A", "D"], "slide"], [["Q", "E"], "turn"], [["O"], "in front of one"], [["U"], "undo"]],
  detector: [[["Enter"], "train"], [["N"], "new layout"]],
  teach: [[["~Click"], "where to drive"], [["W", "S"], "move"], [["A", "D"], "slide"], [["Q", "E"], "turn"], [["O"], "in front of one"], [["G"], "guide"], [["U"], "undo"]],
  drive: [[["Space"], "start / stop"], [["Backspace"], "back to start"], [["N"], "new layout"]],
};
const hintHtml = (list) => list.map(([keys, t]) => `<span>${keys.map((x) => x.startsWith("~") ? `<b>${x.slice(1)}</b>` : `<kbd>${x}</kbd>`).join("")} ${t}</span>`).join("");
const CAPTIONS = { drive: "Camera", collect: "Click where the car should drive", train: "Camera", selfdrive: "Model's view",
                   obstacles: "Detector's view (448 × 252)" };

function setMode(m, tell = true) {
  if (!MODES.includes(m)) return;
  mode = m;
  document.body.dataset.mode = m;
  document.querySelectorAll("#modes button").forEach((b, i) => {
    const on = b.dataset.mode === m;
    b.classList.toggle("active", on);
    if (on) document.querySelector(".segment-thumb").style.transform = `translateX(${i * 100}%)`;
  });
  $("camera-caption").textContent = CAPTIONS[m];
  $("hints").innerHTML = hintHtml(m === "obstacles" && typeof obsSub !== "undefined" ? OBS_HINTS[obsSub] : HINTS[m]);
  $("map-hint").textContent = m === "drive" || m === "collect" || m === "obstacles" ? "Click to move the car" : "";
  if (tell) api("/api/mode", { mode: m });
  keys.clear();
  sendDrive();
}
document.querySelectorAll("#modes button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

/* ---------------- toasts & sheets ---------------- */
let toastTimer = null;
function toast(text, kind = "info") {
  const t = $("toast");
  t.textContent = text;
  t.className = `toast show ${kind}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = "toast"), 2200);
}
function confirmSheet(title, text, ok) {
  $("confirm-title").textContent = title;
  $("confirm-text").textContent = text;
  $("confirm-sheet").classList.remove("hidden");
  $("confirm-ok").onclick = () => { $("confirm-sheet").classList.add("hidden"); ok(); };
}
$("confirm-cancel").onclick = () => $("confirm-sheet").classList.add("hidden");
$("help-button").onclick = () => $("help-sheet").classList.remove("hidden");
$("help-close").onclick = () => $("help-sheet").classList.add("hidden");
document.querySelectorAll(".sheet-backdrop").forEach((s) => s.addEventListener("click", (e) => { if (e.target === s) s.classList.add("hidden"); }));

/* ---------------- camera: click to label ---------------- */
const cam = $("camera");
const ring = $("ring");
const ringMode = () => mode === "collect" || (mode === "obstacles" && obsSub === "teach");
$("camera-card").addEventListener("mousemove", (e) => {
  if (!ringMode()) return;
  const r = cam.getBoundingClientRect();
  ring.style.left = `${e.clientX - r.left}px`;
  ring.style.top = `${e.clientY - r.top}px`;
  ring.classList.add("visible");
});
$("camera-card").addEventListener("mouseleave", () => ring.classList.remove("visible"));
function flash() { $("flash").classList.remove("on"); void $("flash").offsetWidth; $("flash").classList.add("on"); }
cam.addEventListener("click", async (e) => {
  const r = cam.getBoundingClientRect();
  const u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
  if (mode === "obstacles") {
    if (state && state.obstacles.drive.running) return;
    if (obsSub === "photos") { flash(); await api("/api/obstacles/photo"); refresh(); }
    if (obsSub === "teach") {
      flash(); ring.classList.add("pulse"); setTimeout(() => ring.classList.remove("pulse"), 120);
      await api("/api/obstacles/teach/click", { u, v }); refresh();
    }
    return;
  }
  if (mode !== "collect") return;
  $("flash").classList.remove("on"); void $("flash").offsetWidth; $("flash").classList.add("on");
  ring.classList.add("pulse"); setTimeout(() => ring.classList.remove("pulse"), 120);
  await api("/api/collect/click", { u, v });
  refresh();
});

/* ---------------- map: click to place ---------------- */
$("map").addEventListener("click", (e) => {
  if (mode !== "drive" && mode !== "collect" && mode !== "obstacles") return;
  if (mode === "obstacles" && state && state.obstacles.drive.running) return;
  const img = $("map"), r = img.getBoundingClientRect();
  api("/api/car/place", { u: (e.clientX - r.left) / r.width, v: (e.clientY - r.top) / r.height, w: img.naturalWidth, h: img.naturalHeight });
});

/* ---------------- manual driving ---------------- */
const keys = new Set();
let sent = { throttle: 0, steering: 0 };
function sendDrive() {
  const throttle = (keys.has("ArrowUp") ? 1 : 0) - (keys.has("ArrowDown") ? 1 : 0);
  const steering = (keys.has("ArrowRight") ? 1 : 0) - (keys.has("ArrowLeft") ? 1 : 0);
  document.querySelectorAll("#dpad button").forEach((b) => b.classList.toggle("pressed", keys.has(b.dataset.key)));
  if (throttle === sent.throttle && steering === sent.steering) return;
  sent = { throttle, steering };
  api("/api/drive", { throttle, steering: steering * 0.9 });
}
document.querySelectorAll("#dpad button").forEach((b) => {
  const down = (e) => { e.preventDefault(); keys.add(b.dataset.key); sendDrive(); };
  const up = () => { keys.delete(b.dataset.key); sendDrive(); };
  b.addEventListener("pointerdown", down);
  b.addEventListener("pointerup", up);
  b.addEventListener("pointerleave", up);
});
window.addEventListener("blur", () => { keys.clear(); sendDrive(); });

/* ---------------- keyboard ---------------- */
const DRIVE_KEYS = { ArrowUp: "ArrowUp", ArrowDown: "ArrowDown", ArrowLeft: "ArrowLeft", ArrowRight: "ArrowRight",
                     w: "ArrowUp", s: "ArrowDown", a: "ArrowLeft", d: "ArrowRight" };
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target.type !== "range") return;
  if (e.target.tagName === "SELECT") return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (k === "?" || (k === "/" && e.shiftKey)) { $("help-sheet").classList.toggle("hidden"); return; }
  if (k === "Escape") { document.querySelectorAll(".sheet-backdrop").forEach((s) => s.classList.add("hidden")); return; }
  if (["1", "2", "3", "4", "5"].includes(k)) { setMode(MODES[Number(k) - 1]); return; }
  const big = e.shiftKey;
  if (mode === "drive") {
    if (DRIVE_KEYS[k]) { e.preventDefault(); keys.add(DRIVE_KEYS[k]); sendDrive(); }
    if (k === " ") { e.preventDefault(); keys.clear(); sendDrive(); }
  } else if (mode === "collect") {
    const step = big ? 3 : 1;
    const moves = { w: { forward: 0.1 * step }, ArrowUp: { forward: 0.1 * step }, s: { forward: -0.1 * step }, ArrowDown: { forward: -0.1 * step },
                    a: { slide: 0.05 * step }, ArrowLeft: { slide: 0.05 * step }, d: { slide: -0.05 * step }, ArrowRight: { slide: -0.05 * step },
                    q: { turn: 5 * step }, e: { turn: -5 * step } };
    if (moves[k]) { e.preventDefault(); api("/api/car/move", moves[k]); }
    else if (k === "r") api("/api/car/random", { recovery: false });
    else if (k === "f") api("/api/car/random", { recovery: true });
    else if (k === "l") { api("/api/lighting"); toast("New lighting"); }
    else if (k === "u" || k === "Backspace") { e.preventDefault(); api("/api/collect/undo").then(refresh); }
    else if (k === "g") setOption("show_guide", !state.show_guide);
    else if (k === "p") setOption("preview", !state.preview);
  } else if (mode === "train") {
    if (k === "Enter") trainToggle();
  } else if (mode === "selfdrive") {
    if (k === " ") { e.preventDefault(); goToggle(); }
    if (k === "Backspace") { e.preventDefault(); api("/api/car/reset"); }
  } else if (mode === "obstacles") {
    const driving = state && state.obstacles.drive.running;
    const step = big ? 3 : 1;
    const moves = { w: { forward: 0.1 * step }, ArrowUp: { forward: 0.1 * step }, s: { forward: -0.1 * step }, ArrowDown: { forward: -0.1 * step },
                    a: { slide: 0.05 * step }, ArrowLeft: { slide: 0.05 * step }, d: { slide: -0.05 * step }, ArrowRight: { slide: -0.05 * step },
                    q: { turn: 5 * step }, e: { turn: -5 * step } };
    if (k === " ") { e.preventDefault(); if (obsSub === "drive") obsGoToggle(); }
    else if (k === "Backspace") { e.preventDefault(); api("/api/car/reset"); }
    else if (k === "n") obsShuffle();
    else if (k === "l") { api("/api/lighting"); toast("New lighting"); }
    else if (driving) { /* the car is driving itself */ }
    else if (moves[k] && obsSub !== "drive") { e.preventDefault(); api("/api/car/move", moves[k]); }
    else if (k === "o") api("/api/obstacles/spot");
    else if (k === "r") api("/api/car/random", { recovery: false });
    else if (k === "b") obsOption("show_labels", !state.obstacles.options.show_labels);
    else if (k === "c" && obsSub === "photos") { flash(); api("/api/obstacles/photo").then(refresh); }
    else if (k === "u" && obsSub === "photos") api("/api/obstacles/photo/undo").then(refresh);
    else if (k === "u" && obsSub === "teach") api("/api/obstacles/teach/undo").then(refresh);
    else if (k === "g" && obsSub === "teach") obsOption("show_guide", !state.obstacles.options.show_guide);
    else if (k === "p" && obsSub === "teach") obsOption("show_avoid", !state.obstacles.options.show_avoid);
    else if (k === "Enter" && obsSub === "detector") obsTrainToggle();
  }
});
document.addEventListener("keyup", (e) => {
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (DRIVE_KEYS[k]) { keys.delete(DRIVE_KEYS[k]); sendDrive(); }
});

/* ---------------- buttons ---------------- */
document.querySelectorAll("[data-action]").forEach((b) => b.addEventListener("click", () => {
  const a = b.dataset.action;
  if (a === "reset") api("/api/car/reset");
  if (a === "random") api("/api/car/random", { recovery: false });
  if (a === "recovery") api("/api/car/random", { recovery: true });
  if (a === "lighting") { api("/api/lighting"); toast("New lighting"); }
  if (a === "undo") api("/api/collect/undo").then(refresh);
  if (a === "clear") confirmSheet(`Delete all ${state ? state.images : ""} images?`,
    `Every image in dataset ${state ? state.dataset : ""} will be removed. This can't be undone.`,
    () => api("/api/collect/clear").then(refresh));
}));

function setOption(key, value) { api("/api/collect/options", { [key]: value }).then(refresh); }
$("opt-auto").addEventListener("change", (e) => setOption("auto_advance", e.target.checked));
$("opt-guide").addEventListener("change", (e) => setOption("show_guide", e.target.checked));
$("opt-preview").addEventListener("change", (e) => setOption("preview", e.target.checked));
document.querySelectorAll("#dataset button").forEach((b) => b.addEventListener("click", () => setOption("dataset", b.dataset.value)));

$("speed-limit").addEventListener("input", (e) => { $("speed-limit-value").textContent = Number(e.target.value).toFixed(2); api("/api/speed_limit", { value: Number(e.target.value) }); });

/* training */
const NET_HINTS = { resnet18: "fastest on the car (JetRacer default)", resnet34: "fast on the car",
                    resnet50: "a bit slower on the car", resnet101: "may lag on the car at speed",
                    resnet152: "slowest; may lag on the car" };
const OPT_LABELS = { adam: "Adam", adamw: "AdamW", sgd: "SGD", rmsprop: "RMSprop" };
const SHORT = { pretrained: (v) => (v ? "pretrained" : "from scratch"), train_layers: (v) => `train ${v === "all" ? "all" : v === "fc" ? "output only" : "from " + v}`,
                dropout: (v) => `dropout ${v}`, weight_decay: (v) => `decay ${v}`, schedule: (v) => `${v} LR`, loss: (v) => `${v} loss`,
                val_split: (v) => `${Math.round(v * 100)}% val`, keep_best: (v) => (v ? "keep best" : "keep last"),
                hflip: (v) => (v ? "mirror" : "no mirror"), brightness: (v) => `bright ${v}`, contrast: (v) => `contrast ${v}`,
                saturation: (v) => `sat ${v}`, hue: (v) => `hue ${v}`, mixed_precision: (v) => (v ? "mixed precision" : "fp32"),
                momentum: (v) => `momentum ${v}` };
const NUMERIC = new Set(["lr", "weight_decay"]);

function sendSetting(key, value) {
  api("/api/train/settings", { [key]: value }).then((r) => { if (r && r.error) toast(r.error, "error"); refresh(); });
}
let settingTimer = null;
document.querySelectorAll('[data-panel="train"] [data-setting]').forEach((el) => {
  const key = el.dataset.setting;
  if (el.classList.contains("mini-segmented")) {
    el.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => sendSetting(key, Number(b.dataset.value))));
  } else if (el.type === "checkbox") {
    el.addEventListener("change", () => sendSetting(key, el.checked));
  } else if (el.type === "range") {
    el.addEventListener("input", () => {
      document.querySelector(`[data-value-of="${key}"]`).textContent = Number(el.value).toFixed(2);
      clearTimeout(settingTimer);
      settingTimer = setTimeout(() => sendSetting(key, Number(el.value)), 150);
    });
  } else if (el.tagName === "SELECT") {
    el.addEventListener("change", () => sendSetting(key, NUMERIC.has(key) ? Number(el.value) : el.value));
  }
});
$("hp-defaults").onclick = () => api("/api/train/defaults").then(refresh);
$("epochs-minus").onclick = () => sendSetting("epochs", Math.max(5, epochs - 5));
$("epochs-plus").onclick = () => sendSetting("epochs", Math.min(200, epochs + 5));
$("runs").addEventListener("click", (e) => {
  const b = e.target.closest("[data-use-run]");
  if (b) api("/api/train/use_run", { id: Number(b.dataset.useRun) }).then(() => { $("hp").open = true; refresh(); });
});
function trainToggle() {
  if (state && state.train.state === "running") { api("/api/train/stop"); return; }
  const datasets = [...document.querySelectorAll("#train-datasets input:checked")].map((i) => i.value);
  if (!datasets.length) { toast("Pick at least one dataset", "error"); return; }
  api("/api/train/start", { datasets }).then(refresh);
}
$("train-button").onclick = trainToggle;
$("go-selfdrive").onclick = () => setMode("selfdrive");

function setSelect(el, v) {
  let opt = [...el.options].find((o) => o.value === String(v) || (NUMERIC.has(el.dataset.setting) && Number(o.value) === Number(v)));
  if (!opt) { opt = new Option(String(v), String(v)); el.add(opt); }
  el.value = opt.value;
}

function renderSettings(s, running) {
  const ts = s.train_settings, def = s.train_defaults;
  trainSettings = ts;
  if (!networksFilled) {
    $("network").innerHTML = Object.entries(s.networks).map(([k, n]) => `<option value="${k}">${n.label} · ${Math.round(n.params)} M weights</option>`).join("");
    networksFilled = true;
  }
  document.querySelectorAll('[data-panel="train"] [data-setting]').forEach((el) => {
    const key = el.dataset.setting, v = ts[key];
    if (el.classList.contains("mini-segmented")) {
      el.querySelectorAll("button").forEach((b) => { b.classList.toggle("active", Number(b.dataset.value) === v); b.disabled = running; });
    } else if (el.type === "checkbox") {
      el.checked = !!v; el.disabled = running;
    } else if (el.type === "range") {
      if (document.activeElement !== el) { el.value = v; document.querySelector(`[data-value-of="${key}"]`).textContent = Number(v).toFixed(2); }
      el.disabled = running;
    } else if (el.tagName === "SELECT") {
      if (document.activeElement !== el) setSelect(el, v);
      el.disabled = running;
    }
  });
  epochs = ts.epochs;
  $("epochs").textContent = epochs;
  $("epochs-minus").disabled = $("epochs-plus").disabled = running;
  $("net-hint").textContent = `${s.networks[ts.network].gflops} GFLOPs per image · ${NET_HINTS[ts.network]}`;
  document.querySelector('[data-row="momentum"]').classList.toggle("hidden", !["sgd", "rmsprop"].includes(ts.optimizer));
  const keepBest = document.querySelector('[data-setting="keep_best"]');
  keepBest.disabled = running || ts.val_split === 0;
  keepBest.closest(".row").classList.toggle("dim", ts.val_split === 0);
  const changed = Object.keys(def).filter((k) => k !== "epochs" && k !== "network" && ts[k] !== def[k]).length;
  $("hp-changed").textContent = `${changed} changed`;
  $("hp-changed").classList.toggle("hidden", !changed);
  $("hp-defaults").disabled = running;
}

function runSummary(st, def) {
  return Object.keys(SHORT).filter((k) => st[k] !== undefined && st[k] !== def[k] && (k !== "momentum" || ["sgd", "rmsprop"].includes(st.optimizer)))
    .map((k) => SHORT[k](st[k])).join(" · ");
}
function renderRuns(s) {
  const runs = s.runs, current = s.model && s.model.run;
  const key = JSON.stringify(runs) + current;
  if (key === lastRunsKey) return;
  lastRunsKey = key;
  $("runs-count").textContent = runs.length ? `${runs.length}` : "";
  const laps = runs.filter((r) => r.best_lap).map((r) => r.best_lap);
  const fastest = laps.length ? Math.min(...laps) : null;
  $("runs").innerHTML = runs.length ? runs.map((r) => {
    const st = r.settings || {}, net = s.networks[r.network];
    const tags = (r.id === current ? '<span class="tag blue">in use</span>' : "") + (r.best_lap && r.best_lap === fastest ? '<span class="tag green">fastest</span>' : "");
    const extra = runSummary(st, s.train_defaults);
    return `<div class="run${r.id === current ? " current" : ""}">
      <div class="run-head"><b>#${r.id} ${net ? net.label : r.network}</b>${tags}<span class="run-time">${r.time || ""}</span>
        <button class="button text small-button" data-use-run="${r.id}">Use settings</button></div>
      <div class="run-detail">${st.epochs} epochs · ${OPT_LABELS[st.optimizer] || st.optimizer} ${st.lr} · batch ${st.batch_size}${extra ? " · " + extra : ""}</div>
      <div class="run-detail">loss ${fmt(r.train_loss, 4)}${r.val_loss !== null && r.val_loss !== undefined ? ` · val ${fmt(r.val_loss, 4)}` : ""} · ${r.images} images · ${Math.round(r.seconds)} s${r.stopped_early ? " · stopped" : ""}</div>
      ${r.best_lap ? `<div class="run-lap">Best lap ${fmt(r.best_lap)} s <span class="muted">at speed ${fmt(r.lap_speed, 2)}</span></div>` : ""}
    </div>`;
  }).join("") : '<p class="muted small">No runs yet: train a model.</p>';
}

/* self-drive */
function goToggle() { api(state && state.drive.running ? "/api/selfdrive/stop" : "/api/selfdrive/start").then(refresh); }
$("go-button").onclick = goToggle;
const SLIDERS = { throttle: ["v-throttle", (v) => v.toFixed(2)], corner_slowdown: ["v-corner", (v) => (v ? `${Math.round(v * 100)}%` : "off")],
                  steering_gain: ["v-gain", (v) => v.toFixed(2)], smoothing: ["v-smoothing", (v) => v.toFixed(2)],
                  max_steer: ["v-max", (v) => v.toFixed(2)] };
let sliderTimer = null;
Object.entries(SLIDERS).forEach(([key, [label, fmt]]) => {
  $(key).addEventListener("input", (e) => {
    $(label).textContent = fmt(Number(e.target.value));
    clearTimeout(sliderTimer);
    sliderTimer = setTimeout(() => api("/api/selfdrive/settings", { [key]: Number(e.target.value) }), 80);
  });
});
$("fault-camera").addEventListener("change", (e) => api("/api/faults", { camera: e.target.checked }));
$("fault-i2c").addEventListener("change", (e) => api("/api/faults", { i2c: e.target.checked }));
$("track").addEventListener("change", (e) => api("/api/track", { track: e.target.value }));

/* ---------------- live state ---------------- */
const fmt = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
function render(s) {
  if (s.mode !== mode) setMode(s.mode, false);
  // track menu
  const sel = $("track");
  if (sel.options.length !== s.tracks.length) {
    sel.innerHTML = s.tracks.map(([t, label]) => `<option value="${t}">${label}</option>`).join("");
  }
  if (document.activeElement !== sel) sel.value = s.track;

  // drive
  $("t-speed").textContent = fmt(s.car.speed, 2);
  $("t-steer").textContent = fmt(s.car.steering, 2);
  $("t-throttle").textContent = fmt(s.car.throttle, 2);
  $("t-esc").textContent = s.car.esc.replace(" (throttle too low)", "");
  if (document.activeElement !== $("speed-limit")) { $("speed-limit").value = s.speed_limit; $("speed-limit-value").textContent = fmt(s.speed_limit, 2); }

  // collect
  $("collect-count").textContent = s.images;
  $("collect-ring").querySelector(".bar").style.strokeDashoffset = 119.4 * (1 - Math.min(1, s.images / GOAL));
  $("recovery-count").textContent = s.recovery;
  const share = s.images ? Math.round((100 * s.recovery) / s.images) : 0;
  $("collect-sub").textContent = s.images === 0 ? "Click the camera where the car should drive."
    : s.images < GOAL ? `${GOAL - s.images} more to go · ${share}% recovery (aim for about a third)`
    : `Great set · ${share}% recovery. Train it in step 3.`;
  $("opt-auto").checked = s.auto_advance;
  $("opt-guide").checked = s.show_guide;
  $("opt-preview").checked = s.preview;
  document.querySelectorAll("#dataset button").forEach((b) => b.classList.toggle("active", b.dataset.value === s.dataset));
  if (s.snapshot_id !== lastSnapshot) {
    lastSnapshot = s.snapshot_id;
    $("snapshot").innerHTML = s.snapshot_id ? `<img src="/api/snapshot.jpg?${Date.now()}" alt="last saved image">`
      : '<span class="muted small">Your last click appears here</span>';
  }

  // train
  $("count-A").textContent = s.datasets.A;
  $("count-B").textContent = s.datasets.B;
  const t = s.train, running = t.state === "running";
  $("train-button").textContent = running ? "Stop training" : t.state === "done" ? "Train again" : "Train model";
  $("train-button").classList.toggle("primary", !running);
  $("train-button").classList.toggle("secondary", running);
  $("train-bar").style.width = `${100 * t.progress}%`;
  const eta = t.eta === null ? "" : t.eta > 90 ? ` · about ${Math.round(t.eta / 60)} min left` : ` · ${Math.max(1, Math.round(t.eta))} s left`;
  $("train-status").textContent = running ? `Epoch ${Math.min(t.epochs, Math.floor(t.progress * t.epochs) + 1)} of ${t.epochs}${eta}` : (t.message || "Not trained yet");
  $("train-loss").textContent = t.loss !== null ? `loss ${t.loss.toFixed(4)}${t.val_loss !== null ? ` · val ${t.val_loss.toFixed(4)}` : ""}` : "";
  renderSettings(s, running);
  renderRuns(s);
  drawLoss("loss-chart", t.losses, t.val_losses, t.epochs, s.train_settings.loss === "mse");
  $("legend-val").classList.toggle("hidden", !t.val_losses.length);
  $("legend-goal").classList.toggle("hidden", s.train_settings.loss !== "mse");
  $("model-callout").classList.toggle("ready", !!s.model);
  $("model-text").textContent = s.model ? `${s.model.label}${s.model.run ? ` (run #${s.model.run})` : ""} saved at ${s.model.saved}` : "No model yet";
  $("go-selfdrive").style.visibility = s.model ? "visible" : "hidden";

  // self-drive
  const d = s.drive;
  $("go-button").classList.toggle("running", d.running);
  $("go-label").textContent = d.running ? "Stop" : "Start";
  $("s-laps").textContent = s.stats.laps;
  $("s-last").textContent = s.stats.last_lap ? `${fmt(s.stats.last_lap)}s` : "–";
  $("s-best").textContent = s.stats.best_lap ? `${fmt(s.stats.best_lap)}s` : "–";
  $("s-hits").textContent = s.stats.collisions;
  $("s-offset").textContent = s.stats.mean_offset_cm ? fmt(s.stats.mean_offset_cm) : "–";
  $("drive-sub").innerHTML = d.running ? `${cap(d.mode)}${d.recoveries ? ` · ${d.recoveries} back-up${d.recoveries > 1 ? "s" : ""}` : ""}`
    : d.reason && d.reason !== "stopped" && d.reason !== "stopped by you" ? `Stopped: ${d.reason}`
    : s.model ? "Your model steers. Press <kbd>Space</kbd> to start or stop." : "Train a model first (step 3).";
  $("drive-model").innerHTML = !s.model ? "" : `Model: <b>${s.model.label}</b>${s.model.run ? ` (run #${s.model.run})` : ""}`
    + (d.running && d.infer_ms ? ` · ${d.infer_ms.toFixed(1)} ms per image · ${Math.round(d.fps)} fps` : " · laps are timed from where you press Start");
  Object.entries(SLIDERS).forEach(([key, [label, f]]) => {
    if (document.activeElement !== $(key)) { $(key).value = s.settings[key]; $(label).textContent = f(s.settings[key]); }
  });
  $("fault-camera").checked = s.faults.camera;
  $("fault-i2c").checked = s.faults.i2c;
  const pill = $("drive-pill");
  pill.classList.toggle("hidden", s.mode !== "selfdrive");
  pill.textContent = d.running ? cap(d.mode.split(":")[0]) : "Stopped";
  pill.className = `status-pill${s.mode !== "selfdrive" ? " hidden" : ""}${d.running && d.mode !== "driving" ? " warn" : ""}${d.running ? "" : " stopped"}`;

  renderObstacles(s);

  // toasts from the simulator
  if (s.toast && s.toast.id !== lastToast) {
    if (lastToast !== null) toast(s.toast.text, s.toast.kind);
    lastToast = s.toast.id;
  }
}
const cap = (x) => x.charAt(0).toUpperCase() + x.slice(1);

function drawLoss(canvasId, losses, vals, epochs, goal) {
  const c = $(canvasId);
  if (!c.clientWidth) return;
  const dpr = devicePixelRatio;
  const w = (c.width = c.clientWidth * dpr), h = (c.height = 110 * dpr);
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  if (!losses || losses.length < 2) return;
  const sm = []; let acc = losses[0][1];
  losses.forEach(([x, v]) => { acc = 0.85 * acc + 0.15 * v; sm.push([x, acc]); });
  const trainMax = Math.max(...sm.map((p) => p[1]));  // a single validation spike shouldn't flatten the chart
  const max = Math.max(trainMax, Math.min(3 * trainMax, Math.max(0, ...(vals || []).map((p) => p[1])))) * 1.1;
  const X = (e) => (e / epochs) * w;
  const Y = (v) => h - 6 * dpr - (Math.min(v, max) / max) * (h - 12 * dpr);
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "rgba(0,113,227,0.25)"); grad.addColorStop(1, "rgba(0,113,227,0)");
  ctx.beginPath();
  sm.forEach(([x, v], i) => (i ? ctx.lineTo(X(x), Y(v)) : ctx.moveTo(X(x), Y(v))));
  ctx.lineWidth = 2 * dpr; ctx.strokeStyle = "#0a84ff"; ctx.stroke();
  ctx.lineTo(X(sm[sm.length - 1][0]), h); ctx.lineTo(X(sm[0][0]), h); ctx.closePath(); ctx.fillStyle = grad; ctx.fill();
  if (vals && vals.length) {
    ctx.strokeStyle = "#ff9f0a"; ctx.fillStyle = "#ff9f0a"; ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    vals.forEach(([x, v], i) => (i ? ctx.lineTo(X(x), Y(v)) : ctx.moveTo(X(x), Y(v))));
    ctx.stroke();
    vals.forEach(([x, v]) => { ctx.beginPath(); ctx.arc(X(x), Y(v), 2.5 * dpr, 0, 2 * Math.PI); ctx.fill(); });
  }
  if (goal && 0.02 < max) {
    const target = Y(0.02);
    ctx.setLineDash([4 * dpr, 4 * dpr]); ctx.strokeStyle = "rgba(52,199,89,0.8)"; ctx.lineWidth = dpr;
    ctx.beginPath(); ctx.moveTo(0, target); ctx.lineTo(w, target); ctx.stroke(); ctx.setLineDash([]);
  }
}

async function refresh() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    state = await res.json();
    render(state);
  } catch (e) { /* server restarting */ }
}

/* ---------------- 5 · obstacles ---------------- */
const OBS_SUBS = ["course", "photos", "detector", "teach", "drive"];
let obsSub = "course";
try { obsSub = localStorage.getItem("jetracer-obs-sub") || "course"; } catch (e) {}
if (!OBS_SUBS.includes(obsSub)) obsSub = "course";
let obsArchFilled = false;
function setObsSub(sub, tell = true) {
  obsSub = sub;
  try { localStorage.setItem("jetracer-obs-sub", sub); } catch (e) {}
  document.body.dataset.obsSub = sub;
  document.querySelectorAll("#obs-steps button").forEach((b) => b.classList.toggle("active", b.dataset.sub === sub));
  document.querySelectorAll('[data-panel="obstacles"] .sub').forEach((el) => el.classList.toggle("active", el.dataset.sub === sub));
  if (mode === "obstacles") $("hints").innerHTML = hintHtml(OBS_HINTS[sub]);
  ring.classList.remove("visible");
  if (tell) api("/api/obstacles/options", { sub });
}
document.querySelectorAll("#obs-steps button").forEach((b) => b.addEventListener("click", () => setObsSub(b.dataset.sub)));
document.querySelectorAll("[data-go-sub]").forEach((b) => b.addEventListener("click", () => setObsSub(b.dataset.goSub)));
setObsSub(obsSub, false);

function obsOption(key, value) {
  return api("/api/obstacles/options", { [key]: value }).then((r) => { if (r && r.error) toast(r.error, "error"); refresh(); });
}
function obsShuffle() { api("/api/obstacles/shuffle").then(refresh); }
const OBS_ACTIONS = { shuffle: obsShuffle, spot: () => api("/api/obstacles/spot"), stats: () => api("/api/obstacles/stats/reset").then(refresh),
                      "photo-undo": () => api("/api/obstacles/photo/undo").then(refresh), "teach-undo": () => api("/api/obstacles/teach/undo").then(refresh) };
document.querySelectorAll("[data-obs]").forEach((b) => b.addEventListener("click", () => OBS_ACTIONS[b.dataset.obs]()));
$("obs-count-minus").onclick = () => obsOption("count", Math.max(1, state.obstacles.count - 1));
$("obs-count-plus").onclick = () => obsOption("count", Math.min(state.obstacles.max, state.obstacles.count + 1));
$("obs-reshuffle").addEventListener("change", (e) => obsOption("reshuffle", e.target.checked));
$("obs-bends").addEventListener("change", (e) => obsOption("bends", e.target.checked));
$("obs-labels").addEventListener("change", (e) => obsOption("show_labels", e.target.checked));
$("obs-labels-2").addEventListener("change", (e) => obsOption("show_labels", e.target.checked));
$("obs-preview").addEventListener("change", (e) => obsOption("show_detections", e.target.checked));
$("obs-guide").addEventListener("change", (e) => obsOption("show_guide", e.target.checked));
$("obs-show-avoid").addEventListener("change", (e) => obsOption("show_avoid", e.target.checked));
document.querySelectorAll(".obs-auto").forEach((el) => el.addEventListener("change", (e) => obsOption("auto_advance", e.target.checked)));
function chipsChanged(box, key) {
  const chosen = [...document.querySelectorAll(`#${box} input:checked`)].map((i) => i.value);
  if (!chosen.length) { toast("Pick at least one", "error"); refresh(); return; }
  obsOption(key, chosen);
}
$("obs-kinds").addEventListener("change", () => chipsChanged("obs-kinds", "kinds"));
$("obs-patterns").addEventListener("change", () => chipsChanged("obs-patterns", "patterns"));

$("obs-clear").onclick = () => confirmSheet(`Delete all ${state.obstacles.dataset.images} pictures?`,
  "The detector's pictures will be removed. Your road-following images and your clicks stay. This can't be undone.",
  () => api("/api/obstacles/clear").then(refresh));
$("obs-teach-clear").onclick = () => confirmSheet(`Delete all ${state.obstacles.teach.examples} clicks?`,
  "Everything you taught for avoiding will be removed. This can't be undone.",
  () => api("/api/obstacles/teach/clear").then(refresh));

$("obs-arch").addEventListener("change", (e) => api("/api/obstacles/detector_settings", { arch: e.target.value }).then(refresh));
function obsTrainToggle() {
  const o = state.obstacles;
  if (o.train.state === "running") { api("/api/obstacles/train/stop"); return; }
  api("/api/obstacles/train", { arch: $("obs-arch").value, epochs: o.settings.epochs }).then((r) => { if (r && r.error) toast(r.error, "error"); refresh(); });
}
$("obs-train").onclick = obsTrainToggle;
function obsEpochs(delta) {
  const o = state.obstacles;
  if (o.train.state === "running") return;
  api("/api/obstacles/detector_settings", { epochs: Math.max(2, Math.min(60, o.settings.epochs + delta)) }).then(refresh);
}
$("obs-epochs-minus").onclick = () => obsEpochs(-2);
$("obs-epochs-plus").onclick = () => obsEpochs(2);
$("obs-teach-train").onclick = () => api("/api/obstacles/teach/train").then((r) => { if (r && r.error) toast(r.error, "error"); refresh(); });

function obsGoToggle() {
  const o = state && state.obstacles;
  if (!o) return;
  api(o.drive.running ? "/api/obstacles/drive/stop" : "/api/obstacles/drive/start").then(refresh);
}
$("obs-go").onclick = obsGoToggle;
document.querySelectorAll("#obs-use-detector button").forEach((b) => b.addEventListener("click", () => {
  if (state.obstacles.drive.running) { toast("Stop the car first", "error"); return; }
  obsOption("use_detector", b.dataset.value === "1");
}));
const OBS_FMT = { throttle: (v) => v.toFixed(2), trigger: (v) => `${v.toFixed(2)} m`, avoid_speed: (v) => `${Math.round(v * 100)}%`,
                  threshold: (v) => v.toFixed(2), confirm: (v) => `${v}`, hold: (v) => `${Math.round(v * 100)} cm`,
                  blend: (v) => `${v.toFixed(2)} s`, lane_width: (v) => `${v.toFixed(2)} m` };
let obsTimer = null;
document.querySelectorAll("[data-obs-setting]").forEach((el) => {
  const key = el.dataset.obsSetting;
  el.addEventListener("input", () => {
    $(`obs-v-${key}`).textContent = OBS_FMT[key](Number(el.value));
    clearTimeout(obsTimer);
    obsTimer = setTimeout(() => api("/api/obstacles/settings", { [key]: Number(el.value) }), 80);
  });
});

const PHASES = { cruise: "Following the lane", avoid: "Avoiding", pass: "Passing", return: "Back to the lane" };
function chips(box, items, chosen) {
  const el = $(box);
  if (!el.children.length) el.innerHTML = items.map(([k, label]) => `<label class="chip"><input type="checkbox" value="${k}"><span>${label}</span></label>`).join("");
  el.querySelectorAll("input").forEach((i) => { i.checked = chosen.includes(i.value); });
}
function renderObstacles(s) {
  if (!s || !s.obstacles) return;
  const o = s.obstacles, d = o.drive, opt = o.options;
  if (s.mode === "obstacles" && document.body.dataset.obsSub !== obsSub) setObsSub(obsSub, false);
  // course
  $("obs-count").textContent = o.count;
  $("obs-count-minus").disabled = o.count <= 1;
  $("obs-count-plus").disabled = o.count >= o.max;
  $("obs-placed").textContent = `${o.placed} placed${o.placed < o.count ? " (no more room)" : ""} · ${o.pieces} obstacles`;
  chips("obs-kinds", o.classes, o.kinds);
  chips("obs-patterns", o.pattern_names, o.patterns);
  $("obs-bends").checked = opt.bends;
  $("obs-reshuffle").checked = opt.reshuffle;
  $("obs-labels").checked = $("obs-labels-2").checked = opt.show_labels;
  document.querySelectorAll(".obs-auto").forEach((el) => { el.checked = opt.auto_advance; });
  // photos
  const ds = o.dataset;
  $("obs-n-images").textContent = ds.images;
  ["cone", "box", "barrel"].forEach((k) => { $(`obs-n-${k}`).textContent = ds.per_class[k] || 0; });
  $("obs-n-empty").textContent = ds.empty;
  $("obs-photos-sub").textContent = ds.images < 200 ? `Aim for about 200–300 pictures (${200 - ds.images} more for 200).` : "Good set. Train the detector in step 3.";
  // detector
  if (!obsArchFilled) {
    $("obs-arch").innerHTML = Object.entries(o.archs).map(([k, a]) => `<option value="${k}">${a.label}</option>`).join("");
    obsArchFilled = true;
  }
  const t = o.train, training = t.state === "running";
  if (document.activeElement !== $("obs-arch")) $("obs-arch").value = o.settings.arch;
  $("obs-arch").disabled = training;
  $("obs-arch-hint").textContent = o.archs[$("obs-arch").value].hint;
  $("obs-epochs").textContent = o.settings.epochs;
  $("obs-epochs-minus").disabled = $("obs-epochs-plus").disabled = training;
  $("obs-train").textContent = training ? "Stop training" : t.state === "done" ? "Train again" : "Train detector";
  $("obs-train").classList.toggle("primary", !training);
  $("obs-train").classList.toggle("secondary", training);
  $("obs-train-bar").style.width = `${100 * t.progress}%`;
  const eta = t.eta === null ? "" : t.eta > 90 ? ` · about ${Math.round(t.eta / 60)} min left` : ` · ${Math.max(1, Math.round(t.eta))} s left`;
  $("obs-train-status").textContent = training ? `Epoch ${Math.min(t.epochs, Math.floor(t.progress * t.epochs) + 1)} of ${t.epochs}${eta}` : (t.message || (o.detector ? "" : "Not trained yet"));
  $("obs-train-loss").textContent = t.loss !== null ? `loss ${t.loss.toFixed(3)}` : "";
  if (mode === "obstacles" && obsSub === "detector") drawLoss("obs-loss-chart", t.losses, [], t.epochs, false);
  const det = o.detector;
  $("obs-det-callout").classList.toggle("ready", !!det);
  $("obs-det-text").innerHTML = det ? `${det.label} · saved ${det.saved}${det.map50 !== null && det.map50 !== undefined ? ` · <b>mAP ${det.map50.toFixed(2)}</b>` : ""}` : "No detector yet";
  $("obs-preview").checked = opt.show_detections;
  // teach
  const te = o.teach, tm = te.model, tt = te.train, teaching = tt.state === "running";
  $("obs-n-clicks").textContent = te.examples;
  $("obs-agree").textContent = tm && tm.val_agreement !== null && tm.val_agreement !== undefined ? `${Math.round(100 * tm.val_agreement)}%` : "–";
  $("obs-agree-cm").textContent = tm && tm.val_median_cm !== null && tm.val_median_cm !== undefined ? `${Math.round(tm.val_median_cm)} cm` : "–";
  $("obs-teach-sub").textContent = !s.model ? "First train a road-following model (steps 2–3, empty track)."
    : !det ? "First train the detector (step 3): the car learns from what it sees."
    : te.examples < 150 ? `Aim for about 150–300 clicks (${150 - te.examples} more for 150).` : "Good set. Train the avoidance below.";
  $("obs-guide").checked = opt.show_guide;
  $("obs-show-avoid").checked = opt.show_avoid;
  $("obs-teach-train").textContent = teaching ? "Learning…" : tm ? "Train again" : "Train avoidance";
  $("obs-teach-train").disabled = teaching;
  $("obs-teach-bar").style.width = `${100 * (tt.progress || 0)}%`;
  $("obs-teach-status").textContent = tt.message || "";
  $("obs-avoid-callout").classList.toggle("ready", !!tm);
  $("obs-avoid-text").innerHTML = tm ? `Avoidance model · ${tm.examples} clicks · saved ${tm.saved}` : "No avoidance model yet";
  // drive
  $("obs-go").classList.toggle("running", d.running);
  $("obs-go-label").textContent = d.running ? "Stop" : "Start";
  document.querySelectorAll("#obs-use-detector button").forEach((b) => b.classList.toggle("active", (b.dataset.value === "1") === opt.use_detector));
  const st = o.stats, total = st.passed + st.hit;
  $("obs-passed").textContent = st.passed;
  $("obs-hit").textContent = st.hit;
  $("obs-rate").textContent = total ? `${Math.round((100 * st.passed) / total)}%` : "–";
  $("obs-laps").textContent = s.stats.laps;
  $("obs-walls").textContent = Math.max(0, s.stats.collisions - st.hit);
  const full = d.running ? d.detector : opt.use_detector;
  $("obs-drive-sub").innerHTML = d.running
    ? `${full ? PHASES[d.phase] || cap(d.mode) : "Lane model only"}${d.phase === "avoid" && d.side ? `: steering ${d.side}` : ""}${d.mode && d.mode.startsWith("recovering") ? " · backing up" : ""}`
    : d.reason && !["stopped", "stopped by you"].includes(d.reason) ? `Stopped: ${d.reason}`
    : !s.model ? "Train a road-following model first (steps 2 and 3, empty track)."
    : full && !(det && tm) ? "Train the detector (3) and teach the avoidance (4) first."
    : "Press <kbd>Space</kbd> to start or stop.";
  $("obs-drive-models").innerHTML = (s.model ? `Lane: <b>${s.model.label}</b>` : "Lane: none")
    + (full ? ` · Detector: <b>${det ? det.label : "none"}</b> · Avoidance: <b>${tm ? `${tm.examples} clicks` : "none"}</b>` : " · no detector")
    + (d.running && d.fps ? ` · ${Math.round(d.fps)} fps${d.det_ms ? ` · detector ${d.det_ms.toFixed(1)} ms` : ""}` : "");
  const vals = { ...o.avoid, throttle: o.throttle };
  document.querySelectorAll("[data-obs-setting]").forEach((el) => {
    const key = el.dataset.obsSetting;
    if (document.activeElement !== el) { el.value = vals[key]; $(`obs-v-${key}`).textContent = OBS_FMT[key](Number(vals[key])); }
  });
  $("obs-lane-hint").textContent = `measured on this track: ${o.lane_width_measured.toFixed(2)} m`;
  const done = { course: true, photos: ds.images >= 100, detector: !!det, teach: !!tm, drive: total > 0 };
  document.querySelectorAll("#obs-steps button").forEach((b) => b.classList.toggle("done", done[b.dataset.sub] && b.dataset.sub !== obsSub));
  if (s.mode === "obstacles") {
    const pill = $("drive-pill");
    pill.className = `status-pill${d.running ? "" : " stopped"}${d.running && d.phase && d.phase !== "cruise" ? " warn" : ""}`;
    pill.textContent = d.running ? (full ? PHASES[d.phase] || "Driving" : "Lane model only") : "Stopped";
  }
}

/* ---------------- welcome ---------------- */
function showWelcome(show) { $("welcome-sheet").classList.toggle("hidden", !show); }
$("welcome-start").onclick = () => { showWelcome(false); try { localStorage.setItem("jetracer-welcome", "1"); } catch (e) {} };
$("welcome-again").onclick = () => { $("help-sheet").classList.add("hidden"); showWelcome(true); };
try { if (!localStorage.getItem("jetracer-welcome")) showWelcome(true); } catch (e) { showWelcome(true); }

setMode("drive", false);
refresh();
setInterval(refresh, 250);

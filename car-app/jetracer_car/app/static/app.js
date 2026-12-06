"use strict";

const $ = (id) => document.getElementById(id);
const MODES = ["drive", "collect", "train", "selfdrive", "obstacles"];
const GOAL = 200; // images to aim for
let state = null;
let mode = "drive";
let lastToast = null;
let lastSnapshot = null;
let epochs = 25;
let lastRunsKey = null;

async function api(path, body = {}) {
  try {
    const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const out = await res.json();
    if (out && out.error) toast(out.error.charAt(0).toUpperCase() + out.error.slice(1), "error");
    return out;
  } catch (e) {
    toast("The car is not responding: is jetracer-car still running?", "error");
    return null;
  }
}

/* ---------------- modes ---------------- */
const HINTS = {  // [keys, description]; plain text instead of keys when the first entry starts with "~"
  drive: [[["W", "A", "S", "D"], "hold to drive"], [["Space"], "stop"], [["Esc"], "stop the car"]],
  collect: [[["W", "A", "S", "D"], "drive"], [["~Click"], "save image"], [["U"], "undo"], [["P"], "prediction"], [["?"], "more"]],
  train: [[["Enter"], "train"], [["?"], "all shortcuts"]],
  selfdrive: [[["Space"], "start / stop"], [["L"], "lap"], [["Esc"], "stop the car"]],
};
const OBS_HINTS = {
  setup: [[["W", "A", "S", "D"], "drive"], [["~Box 1 m ahead"], "then move Camera tilt"]],
  photos: [[["W", "A", "S", "D"], "drive"], [["~Click the camera", "C"], "take a picture"], [["U"], "undo"]],
  detector: [[["Enter"], "train"]],
  teach: [[["W", "A", "S", "D"], "drive"], [["~Click"], "where to drive"], [["U"], "undo"], [["P"], "preview"]],
  drive: [[["Space"], "start / stop"], [["L"], "lap"], [["Esc"], "stop the car"]],
};
const EDIT_HINTS = [[["~Drag"], "draw a box"], [["~Click a box"], "remove it"], [["Enter"], "save"], [["Esc"], "discard"]];
const hintHtml = (list) => list.map(([keys, t]) => `<span>${keys.map((x) => x.startsWith("~") ? `<b>${x.slice(1)}</b>` : `<kbd>${x}</kbd>`).join("")} ${t}</span>`).join("");
const CAPTIONS = { drive: "Camera", collect: "Click where the car should drive", train: "Camera", selfdrive: "Model's view",
                   obstacles: "Camera" };
const OBS_CAPTIONS = { setup: "Distance lines from the bumper", photos: "Click to take a picture", detector: "Detector's view",
                       teach: "Click where the car should drive", drive: "Detector's view" };

function updateHints() {
  if (editing()) { $("hints").innerHTML = hintHtml(EDIT_HINTS); return; }
  $("hints").innerHTML = hintHtml(mode === "obstacles" ? OBS_HINTS[obsSub] : HINTS[mode]);
  $("camera-caption").textContent = mode === "obstacles" ? OBS_CAPTIONS[obsSub] : CAPTIONS[mode];
}

function setMode(m, tell = true) {
  if (!MODES.includes(m)) return;
  if (editing()) closeEditor(false);
  mode = m;
  document.body.dataset.mode = m;
  document.querySelectorAll("#modes button").forEach((b, i) => {
    const on = b.dataset.mode === m;
    b.classList.toggle("active", on);
    if (on) document.querySelector(".segment-thumb").style.transform = `translateX(${i * 100}%)`;
  });
  keys.clear();
  updateHints();
  if (tell) api("/api/mode", { mode: m });
  sendDrive(true);
}
document.querySelectorAll("#modes button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

/* ---------------- toasts & sheets ---------------- */
let toastTimer = null;
function toast(text, kind = "info") {
  const t = $("toast");
  t.textContent = text;
  t.className = `toast show ${kind}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.className = "toast"), kind === "error" ? 4000 : 2200);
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

/* ---------------- stop ---------------- */
function stopCar() {
  keys.clear();
  sendDrive(true);
  if (editing()) closeEditor(false);
  api("/api/stop").then(refresh);
}
$("stop-button").onclick = stopCar;

/* ---------------- camera: click to label ---------------- */
const cam = $("camera");
const ring = $("ring");
const ringMode = () => !editing() && (mode === "collect" || (mode === "obstacles" && obsSub === "teach"));
const steerText = (v) => (Math.abs(v) < 0.005 ? "0.00" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(2));
// Collect: the steering scale over the camera (centre 0, edges -1 / +1 = full lock), lines every 0.2
for (let i = -5; i <= 5; i++) {
  const v = i / 5, left = `${(v + 1) * 50}%`;
  if (i > -5 && i < 5) {
    const t = document.createElement("div");
    t.className = `tick${i === 0 ? " zero" : ""}`;
    t.style.left = left;
    $("steer-scale").appendChild(t);
  }
  const l = document.createElement("span");
  l.className = `tick-label${i === -5 ? " edge-left" : i === 5 ? " edge-right" : ""}`;
  l.style.left = left;
  l.textContent = i === 0 ? "0" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(1);
  $("steer-scale").appendChild(l);
}
const ringValue = document.createElement("span");
ringValue.className = "ring-value";
ring.appendChild(ringValue);
$("camera-card").addEventListener("mousemove", (e) => {
  if (!ringMode()) { ring.classList.remove("visible"); return; }
  const r = cam.getBoundingClientRect();
  ring.style.left = `${e.clientX - r.left}px`;
  ring.style.top = `${e.clientY - r.top}px`;
  ringValue.textContent = mode === "collect" || (mode === "obstacles" && obsSub === "teach") ? steerText(Math.max(-1, Math.min(1, 2 * (e.clientX - r.left) / r.width - 1))) : "";
  ring.classList.add("visible");
});
$("camera-card").addEventListener("mouseleave", () => ring.classList.remove("visible"));
function flash() { $("flash").classList.remove("on"); void $("flash").offsetWidth; $("flash").classList.add("on"); }
cam.addEventListener("click", async (e) => {
  const r = cam.getBoundingClientRect();
  const u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
  if (mode === "obstacles") {
    if (state && state.obstacles.drive.running) return;
    if (obsSub === "photos") takePhoto();
    if (obsSub === "teach") {
      if (state && state.stepping) return;  // the car is still moving toward the last click
      flash(); ring.classList.add("pulse"); setTimeout(() => ring.classList.remove("pulse"), 120);
      await api("/api/obstacles/teach/click", { u, v }); refresh();
    }
    return;
  }
  if (mode !== "collect") return;
  if (state && state.stepping) return;  // the car is still moving toward the last click
  flash();
  ring.classList.add("pulse"); setTimeout(() => ring.classList.remove("pulse"), 120);
  await api("/api/collect/click", { u, v });
  refresh();
});

/* ---------------- manual driving (keys are re-sent while held: the car stops if they stop coming) ---------------- */
const keys = new Set();
let sent = { throttle: 0, steering: 0 };
const manualMode = () => !editing() && (mode === "drive" || mode === "collect" || (mode === "obstacles" && obsSub !== "drive"));
function sendDrive(force = false) {
  const on = manualMode();
  const throttle = on ? (keys.has("ArrowUp") ? 1 : 0) - (keys.has("ArrowDown") ? 1 : 0) : 0;
  const steering = on ? (keys.has("ArrowRight") ? 1 : 0) - (keys.has("ArrowLeft") ? 1 : 0) : 0;
  document.querySelectorAll("#dpad button").forEach((b) => b.classList.toggle("pressed", keys.has(b.dataset.key)));
  const moving = throttle !== 0 || steering !== 0;
  if (!force && !moving && throttle === sent.throttle && steering === sent.steering) return;
  sent = { throttle, steering };
  fetch("/api/drive", { method: "POST", headers: { "Content-Type": "application/json" },
                         body: JSON.stringify({ throttle, steering: steering * 0.9 }) }).catch(() => {});
}
setInterval(() => { if (keys.size) sendDrive(); }, 150);
document.querySelectorAll("#dpad button").forEach((b) => {
  const down = (e) => { e.preventDefault(); keys.add(b.dataset.key); sendDrive(); };
  const up = () => { keys.delete(b.dataset.key); sendDrive(true); };
  b.addEventListener("pointerdown", down);
  b.addEventListener("pointerup", up);
  b.addEventListener("pointerleave", up);
});
window.addEventListener("blur", () => { keys.clear(); sendDrive(true); });
document.addEventListener("visibilitychange", () => { if (document.hidden) { keys.clear(); sendDrive(true); } });

/* ---------------- keyboard ---------------- */
const DRIVE_KEYS = { ArrowUp: "ArrowUp", ArrowDown: "ArrowDown", ArrowLeft: "ArrowLeft", ArrowRight: "ArrowRight",
                     w: "ArrowUp", s: "ArrowDown", a: "ArrowLeft", d: "ArrowRight" };
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" && e.target.type !== "checkbox" && e.target.type !== "range") return;
  if (e.target.tagName === "SELECT") return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (k === "Escape") {
    document.querySelectorAll(".sheet-backdrop").forEach((s) => s.classList.add("hidden"));
    stopCar();
    return;
  }
  if (editing()) {
    if (k === "Enter") { e.preventDefault(); closeEditor(true); }
    if (k === "Backspace" || k === "u") { e.preventDefault(); removeLastBox(); }
    return;
  }
  if (k === "?" || (k === "/" && e.shiftKey)) { $("help-sheet").classList.toggle("hidden"); return; }
  if (["1", "2", "3", "4", "5"].includes(k)) { setMode(MODES[Number(k) - 1]); return; }
  if (DRIVE_KEYS[k] && manualMode()) {
    e.preventDefault();
    if (!keys.has(DRIVE_KEYS[k])) { keys.add(DRIVE_KEYS[k]); sendDrive(); }
    return;
  }
  if (k === " " && manualMode()) { e.preventDefault(); keys.clear(); sendDrive(true); return; }
  if (mode === "collect") {
    if (k === "u" || k === "Backspace") { e.preventDefault(); api("/api/collect/undo").then(refresh); }
    else if (k === "p") setOption("preview", !state.preview);
  } else if (mode === "train") {
    if (k === "Enter") trainToggle();
  } else if (mode === "selfdrive") {
    if (k === " ") { e.preventDefault(); goToggle(); }
    if (k === "l") lap();
  } else if (mode === "obstacles") {
    if (obsSub === "drive") {
      if (k === " ") { e.preventDefault(); obsGoToggle(); }
      if (k === "l") lap();
    } else if (k === "c" && obsSub === "photos") takePhoto();
    else if (k === "u" && obsSub === "photos") api("/api/obstacles/photo/undo").then(refresh);
    else if (k === "u" && obsSub === "teach") api("/api/obstacles/teach/undo").then(refresh);
    else if (k === "p" && obsSub === "teach") obsOption("show_avoid", !state.obstacles.options.show_avoid);
    else if (k === "Enter" && obsSub === "detector") obsTrainToggle();
  }
});
document.addEventListener("keyup", (e) => {
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (DRIVE_KEYS[k]) { keys.delete(DRIVE_KEYS[k]); sendDrive(true); }
});

/* ---------------- buttons ---------------- */
document.querySelectorAll("[data-action]").forEach((b) => b.addEventListener("click", () => {
  const a = b.dataset.action;
  if (a === "undo") api("/api/collect/undo").then(refresh);
  if (a === "clear") confirmSheet(`Delete all ${state ? state.images : ""} images?`,
    `Every image in dataset ${state ? state.dataset : ""} will be removed. This can't be undone.`,
    () => api("/api/collect/clear").then(refresh));
}));

function setOption(key, value) { api("/api/collect/options", { [key]: value }).then(refresh); }
$("opt-preview").addEventListener("change", (e) => setOption("preview", e.target.checked));
$("opt-auto").addEventListener("change", (e) => setOption("auto_step", e.target.checked));
$("step_seconds").addEventListener("input", (e) => {
  $("v-step").textContent = `${Number(e.target.value).toFixed(2)} s`;
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => setOption("step_seconds", Number(e.target.value)), 120);
});
document.querySelectorAll("#dataset button").forEach((b) => b.addEventListener("click", () => setOption("dataset", b.dataset.value)));

$("speed-limit").addEventListener("input", (e) => { $("speed-limit-value").textContent = Number(e.target.value).toFixed(2); api("/api/speed_limit", { value: Number(e.target.value) }); });

/* training */
const OPT_LABELS = { adam: "Adam", adamw: "AdamW", sgd: "SGD", rmsprop: "RMSprop" };
const SHORT = { pretrained: (v) => (v ? "pretrained" : "from scratch"), train_layers: (v) => `train ${v === "all" ? "all" : v === "fc" ? "output only" : "from " + v}`,
                dropout: (v) => `dropout ${v}`, weight_decay: (v) => `decay ${v}`, schedule: (v) => `${v} LR`, loss: (v) => `${v} loss`,
                val_split: (v) => `${Math.round(v * 100)}% val`, keep_best: (v) => (v ? "keep best" : "keep last"),
                hflip: (v) => (v ? "mirror" : "no mirror"), brightness: (v) => `bright ${v}`, contrast: (v) => `contrast ${v}`,
                saturation: (v) => `sat ${v}`, hue: (v) => `hue ${v}`, mixed_precision: (v) => (v ? "mixed precision" : "fp32"),
                momentum: (v) => `momentum ${v}` };
const NUMERIC = new Set(["lr", "weight_decay"]);

function sendSetting(key, value) { api("/api/train/settings", { [key]: value }).then(refresh); }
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
  $("net-hint").textContent = `${s.networks.resnet18.gflops} GFLOPs per image · the JetRacer's network`;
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
    const st = r.settings || {};
    const tags = (r.id === current ? '<span class="tag blue">in use</span>' : "") + (r.best_lap && r.best_lap === fastest ? '<span class="tag green">fastest</span>' : "");
    const extra = runSummary(st, s.train_defaults);
    return `<div class="run${r.id === current ? " current" : ""}">
      <div class="run-head"><b>#${r.id} ResNet-18</b>${tags}<span class="run-time">${r.time || ""}</span>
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
function lap() { api("/api/lap").then(refresh); }
$("lap-button").onclick = lap;
$("obs-lap-button").onclick = lap;
const SLIDERS = { throttle: ["v-throttle", (v) => v.toFixed(2)], reverse_speed: ["v-reverse", (v) => v.toFixed(2)],
                  reverse_seconds: ["v-reverse-time", (v) => `${v.toFixed(1)} s`],
                  corner_slowdown: ["v-corner", (v) => (v ? `${Math.round(v * 100)}%` : "off")],
                  min_speed: ["v-min-speed", (v) => v.toFixed(2)],
                  steering_gain: ["v-gain", (v) => v.toFixed(2)],
                  delay_comp: ["v-delay", (v) => (v ? `${v.toFixed(2)} s` : "off")],
                  smoothing: ["v-smoothing", (v) => v.toFixed(2)],
                  max_steer: ["v-max", (v) => v.toFixed(2)], steering_bias: ["v-bias", (v) => (v > 0 ? "+" : "") + v.toFixed(2)] };
let sliderTimer = null;
Object.entries(SLIDERS).forEach(([key, [label, f]]) => {
  $(key).addEventListener("input", (e) => {
    $(label).textContent = f(Number(e.target.value));
    clearTimeout(sliderTimer);
    sliderTimer = setTimeout(() => api("/api/selfdrive/settings", { [key]: Number(e.target.value) }), 80);
  });
});

/* ---------------- live state ---------------- */
const fmt = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
function render(s) {
  if (s.mode !== mode) setMode(s.mode, false);
  document.title = `JetRacer · ${s.name}`;
  $("car-name").textContent = s.name;
  $("car-name-2").textContent = s.name;

  // car card
  const hw = s.hardware;
  $("cam-dot").className = `status-dot ${hw.camera_ok ? "ok" : "bad"}`;
  $("cam-text").textContent = hw.camera_ok ? hw.camera : (hw.camera_error || "No picture from the camera");
  $("servo-dot").className = `status-dot ${hw.car_ok ? "ok" : "bad"}`;
  $("servo-text").textContent = hw.car_ok ? "Servo driver connected" : hw.car_error;
  $("gpu-text").textContent = hw.gpu;
  $("car-fps").textContent = hw.camera_ok ? `${Math.round(hw.fps)} fps` : "";

  // drive
  $("t-steer").textContent = fmt(s.car.steering, 2);
  $("t-throttle").textContent = fmt(s.car.throttle, 2);
  $("t-fps").textContent = hw.camera_ok ? Math.round(hw.fps) : "–";
  if (document.activeElement !== $("speed-limit")) { $("speed-limit").value = s.speed_limit; $("speed-limit-value").textContent = fmt(s.speed_limit, 2); }

  // collect
  $("collect-count").textContent = s.images;
  $("collect-ring").querySelector(".bar").style.strokeDashoffset = 119.4 * (1 - Math.min(1, s.images / GOAL));
  $("collect-sub").textContent = s.stepping ? "Moving toward your click…"
    : s.images === 0 ? (s.auto_step ? "Click the camera where the car should drive: it then drives a short step there."
                                    : "Drive with W A S D, stop, then click the camera where the car should drive.")
    : s.images < GOAL ? `${GOAL - s.images} more to go. Cover the whole track, corners too.`
    : "Great set. Train it in step 3.";
  $("opt-preview").checked = s.preview;
  $("opt-auto").checked = s.auto_step;
  $("step-field").classList.toggle("hidden", !s.auto_step);
  if (document.activeElement !== $("step_seconds")) { $("step_seconds").value = s.step_seconds; $("v-step").textContent = `${s.step_seconds.toFixed(2)} s`; }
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
  const d = s.drive, L = s.laps;
  $("go-button").classList.toggle("running", d.running);
  $("go-label").textContent = d.running ? "Stop" : "Start";
  $("s-laps").textContent = L.laps;
  $("s-last").textContent = L.last_lap ? `${fmt(L.last_lap)}s` : "–";
  $("s-best").textContent = L.best_lap ? `${fmt(L.best_lap)}s` : "–";
  $("s-backups").textContent = d.recoveries;
  $("s-fps").textContent = d.running && d.fps ? Math.round(d.fps) : "–";
  const timing = L.timing !== null ? ` · lap timer ${L.timing.toFixed(1)} s` : " · press <kbd>L</kbd> at the line to time laps";
  $("drive-sub").innerHTML = d.running ? `${cap(d.mode)}${timing}`
    : d.reason && d.reason !== "stopped" && d.reason !== "stopped by you" ? `Stopped: ${d.reason}`
    : s.model ? "Your model steers. Press <kbd>Space</kbd> to start or stop." : "Train a model first (step 3).";
  $("drive-model").innerHTML = !s.model ? "" : `Model: <b>${s.model.label}</b>${s.model.run ? ` (run #${s.model.run})` : ""}`
    + (d.running && d.infer_ms ? ` · ${d.infer_ms.toFixed(1)} ms per image` : "");
  $("lap-button").disabled = !d.running;
  Object.entries(SLIDERS).forEach(([key, [label, f]]) => {
    if (document.activeElement !== $(key)) { $(key).value = s.settings[key]; $(label).textContent = f(s.settings[key]); }
  });
  const pill = $("drive-pill");
  if (s.mode === "selfdrive") {
    pill.className = `status-pill${d.running ? "" : " stopped"}${d.running && d.mode !== "driving" ? " warn" : ""}`;
    pill.textContent = d.running ? cap(d.mode.split(":")[0]) : "Stopped";
  } else if (s.mode !== "obstacles") {
    pill.className = "status-pill hidden";
  }

  renderObstacles(s);

  // toasts from the car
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
  const trainMax = Math.max(...sm.map((p) => p[1]));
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

let offline = false;
async function refresh() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    state = await res.json();
    if (offline) { offline = false; toast("Connected to the car again", "success"); cam.src = `/stream/camera?${Date.now()}`; }
    render(state);
  } catch (e) {
    if (!offline) { offline = true; toast("Lost contact with the car: is jetracer-car still running?", "error"); }
  }
}

/* ---------------- 5 · obstacles ---------------- */
const OBS_SUBS = ["setup", "photos", "detector", "teach", "drive"];
let obsSub = "setup";
try { obsSub = localStorage.getItem("jetracer-car-obs-sub") || "setup"; } catch (e) {}
if (!OBS_SUBS.includes(obsSub)) obsSub = "setup";
// A car with a ready-made box detector: only Setup, Teach, Drive. "Improve the detector…" brings back Photos + Detector.
let obsAdvanced = false;
try { obsAdvanced = localStorage.getItem("jetracer-car-obs-advanced") === "1"; } catch (e) {}
const obsSimple = () => !!(state && state.obstacles && state.obstacles.detector) && !obsAdvanced;
function renderObsSteps() {
  const simple = obsSimple();
  let n = 0;
  document.querySelectorAll("#obs-steps button").forEach((b) => {
    const hide = simple && (b.dataset.sub === "photos" || b.dataset.sub === "detector");
    b.classList.toggle("hidden", hide);
    if (!hide) b.querySelector(".step").textContent = String(++n);
  });
  if (simple && (obsSub === "photos" || obsSub === "detector")) setObsSub("setup");
  const det = state && state.obstacles && state.obstacles.detector;
  $("obs-det-ready").classList.toggle("hidden", !det);
  if (det) {
    $("obs-det-ready-text").innerHTML = "<b>Box detector ready</b>"
      + (det.map50 != null ? ` · finds boxes with mAP ${det.map50.toFixed(2)}` : "");
    $("obs-improve").textContent = simple ? "Improve the detector…" : "Hide the detector steps";
  }
  $("obs-intro").textContent = simple
    ? "Your road-following model keeps the car in the lane. This car already knows the boxes (a ready-made detector): set up the camera, then teach it how to get around them and when to hand back to the lane."
    : "Your road-following model keeps the car in the lane. Here you add a detector for the boxes on the track and teach the car how to get around them.";
}
$("obs-improve").addEventListener("click", () => {
  obsAdvanced = !obsAdvanced;
  try { localStorage.setItem("jetracer-car-obs-advanced", obsAdvanced ? "1" : "0"); } catch (e) {}
  renderObsSteps();
  setObsSub(obsAdvanced ? "photos" : "setup");
});
function setObsSub(sub, tell = true) {
  if (editing()) closeEditor(false);
  obsSub = sub;
  try { localStorage.setItem("jetracer-car-obs-sub", sub); } catch (e) {}
  document.body.dataset.obsSub = sub;
  document.querySelectorAll("#obs-steps button").forEach((b) => b.classList.toggle("active", b.dataset.sub === sub));
  document.querySelectorAll('[data-panel="obstacles"] .sub').forEach((el) => el.classList.toggle("active", el.dataset.sub === sub));
  keys.clear();
  sendDrive(true);
  updateHints();
  ring.classList.remove("visible");
  if (tell) api("/api/obstacles/options", { sub });
}
document.querySelectorAll("#obs-steps button").forEach((b) => b.addEventListener("click", () => setObsSub(b.dataset.sub)));
document.querySelectorAll("[data-go-sub]").forEach((b) => b.addEventListener("click", () => setObsSub(b.dataset.goSub)));

function obsOption(key, value) { return api("/api/obstacles/options", { [key]: value }).then(refresh); }
const OBS_ACTIONS = { photo: () => takePhoto(), "photo-undo": () => api("/api/obstacles/photo/undo").then(refresh),
                      "teach-undo": () => api("/api/obstacles/teach/undo").then(refresh) };
document.querySelectorAll("[data-obs]").forEach((b) => b.addEventListener("click", () => OBS_ACTIONS[b.dataset.obs]()));
document.querySelectorAll(".obs-preview").forEach((el) => el.addEventListener("change", (e) => obsOption("show_detections", e.target.checked)));
$("obs-show-avoid").addEventListener("change", (e) => obsOption("show_avoid", e.target.checked));
$("obs-opt-auto").addEventListener("change", (e) => setOption("auto_step", e.target.checked));  // shared with Collect
$("obs-step_seconds").addEventListener("input", (e) => {
  $("obs-v-step").textContent = `${Number(e.target.value).toFixed(2)} s`;
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => setOption("step_seconds", Number(e.target.value)), 120);
});

$("obs-clear").onclick = () => confirmSheet(`Delete all ${state.obstacles.dataset.images} pictures?`,
  "The detector's pictures and boxes will be removed. Your road-following images and your clicks stay. This can't be undone.",
  () => api("/api/obstacles/clear").then(refresh));
$("obs-teach-clear").onclick = () => confirmSheet(`Delete all ${state.obstacles.teach.examples} clicks?`,
  "Everything you taught for avoiding will be removed. This can't be undone.",
  () => api("/api/obstacles/teach/clear").then(refresh));

function obsTrainToggle() {
  const o = state.obstacles;
  if (o.train.state === "running") { api("/api/obstacles/train/stop"); return; }
  api("/api/obstacles/train", { epochs: o.settings.epochs }).then(refresh);
}
$("obs-train").onclick = obsTrainToggle;
function obsEpochs(delta) {
  const o = state.obstacles;
  if (o.train.state === "running") return;
  api("/api/obstacles/detector_settings", { epochs: Math.max(2, Math.min(60, o.settings.epochs + delta)) }).then(refresh);
}
$("obs-epochs-minus").onclick = () => obsEpochs(-2);
$("obs-epochs-plus").onclick = () => obsEpochs(2);
$("obs-teach-train").onclick = () => api("/api/obstacles/teach/train").then(refresh);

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
                  threshold: (v) => v.toFixed(2), confirm: (v) => `${v}`, hold: (v) => `${v.toFixed(2)} s`,
                  blend: (v) => `${v.toFixed(2)} s` };
let obsTimer = null;
document.querySelectorAll("[data-obs-setting]").forEach((el) => {
  const key = el.dataset.obsSetting;
  el.addEventListener("input", () => {
    $(`obs-v-${key}`).textContent = OBS_FMT[key](Number(el.value));
    clearTimeout(obsTimer);
    obsTimer = setTimeout(() => api("/api/obstacles/settings", { [key]: Number(el.value) }), 80);
  });
});
const SETUP_FMT = { pitch: (v) => `${v.toFixed(1)}°`, height: (v) => `${Math.round(v * 100)} cm`, lane_width: (v) => `${v.toFixed(2)} m` };
const setupLabel = (key) => $(key === "lane_width" ? "obs-v-lane_width_setup" : `obs-v-${key}`);
let setupTimer = null;
document.querySelectorAll("[data-setup]").forEach((el) => {
  const key = el.dataset.setup;
  el.addEventListener("input", () => {
    setupLabel(key).textContent = SETUP_FMT[key](Number(el.value));
    clearTimeout(setupTimer);
    setupTimer = setTimeout(() => api("/api/obstacles/setup", { [key]: Number(el.value) }), 60);
  });
});

/* photo editor: draw the boxes on a still picture */
let edit = null;   // {id, boxes: [[u1, v1, u2, v2]], drag}
const editing = () => edit !== null;
async function takePhoto() {
  if (editing() || mode !== "obstacles" || obsSub !== "photos") return;
  keys.clear(); sendDrive(true);
  flash();
  const r = await api("/api/obstacles/photo/take");
  if (!r || r.error) return;
  edit = { id: r.id, boxes: r.boxes || [], drag: null };
  $("editor-img").src = `/api/obstacles/photo.jpg?id=${r.id}`;
  $("editor").classList.remove("hidden");
  document.body.classList.add("editing");
  drawBoxes();
  updateHints();
}
function closeEditor(save) {
  if (!edit) return;
  const e = edit;
  edit = null;
  $("editor").classList.add("hidden");
  document.body.classList.remove("editing");
  updateHints();
  if (save) api("/api/obstacles/photo/save", { id: e.id, boxes: e.boxes }).then((r) => { if (r && r.ok) toast(`Saved with ${e.boxes.length} box${e.boxes.length === 1 ? "" : "es"}`, "success"); refresh(); });
  else api("/api/obstacles/photo/cancel");
}
function removeLastBox() { if (edit && edit.boxes.length) { edit.boxes.pop(); drawBoxes(); } }
function drawBoxes() {
  const holder = $("editor-boxes");
  const all = edit ? [...edit.boxes, ...(edit.drag ? [edit.drag] : [])] : [];
  holder.innerHTML = all.map((b, i) => {
    const [u1, v1, u2, v2] = [Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3])];
    const live = edit.drag && i === all.length - 1;
    return `<div class="ebox${live ? " live" : ""}" data-i="${live ? -1 : i}" style="left:${u1 * 100}%;top:${v1 * 100}%;width:${(u2 - u1) * 100}%;height:${(v2 - v1) * 100}%"><span>box</span></div>`;
  }).join("");
  $("editor-hint").textContent = edit && edit.boxes.length ? `${edit.boxes.length} box${edit.boxes.length === 1 ? "" : "es"}. Drag to add, click one to remove it.`
    : "Drag a box around every box obstacle (none in view? just save).";
}
const editorPos = (e) => {
  const r = $("editor-img").getBoundingClientRect();
  return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
};
$("editor").addEventListener("pointerdown", (e) => {
  if (!edit || e.target.closest(".editor-bar")) return;
  const hit = e.target.closest(".ebox");
  if (hit && Number(hit.dataset.i) >= 0) { edit.boxes.splice(Number(hit.dataset.i), 1); drawBoxes(); return; }
  const [u, v] = editorPos(e);
  edit.drag = [u, v, u, v];
  $("editor").setPointerCapture(e.pointerId);
  drawBoxes();
});
$("editor").addEventListener("pointermove", (e) => {
  if (!edit || !edit.drag) return;
  const [u, v] = editorPos(e);
  edit.drag[2] = u; edit.drag[3] = v;
  drawBoxes();
});
$("editor").addEventListener("pointerup", () => {
  if (!edit || !edit.drag) return;
  const b = edit.drag;
  edit.drag = null;
  if (Math.abs(b[2] - b[0]) > 0.01 && Math.abs(b[3] - b[1]) > 0.015) edit.boxes.push([Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3])]);
  drawBoxes();
});
$("editor-cancel").onclick = () => closeEditor(false);
$("editor-save").onclick = () => closeEditor(true);

const PHASES = { cruise: "Following the lane", avoid: "Avoiding", pass: "Passing", return: "Back to the lane" };
function renderObstacles(s) {
  if (!s || !s.obstacles) return;
  const o = s.obstacles, d = o.drive, opt = o.options, L = s.laps;
  if (s.mode === "obstacles" && document.body.dataset.obsSub !== obsSub) setObsSub(obsSub, false);
  if (opt.sub !== obsSub && s.mode === "obstacles") api("/api/obstacles/options", { sub: obsSub });
  // setup
  const setupVals = { ...o.setup, lane_width: o.avoid.lane_width };
  document.querySelectorAll("[data-setup]").forEach((el) => {
    const key = el.dataset.setup;
    if (document.activeElement !== el) { el.value = setupVals[key]; setupLabel(key).textContent = SETUP_FMT[key](Number(setupVals[key])); }
  });
  // photos
  const ds = o.dataset;
  $("obs-n-images").textContent = ds.images;
  $("obs-n-box").textContent = ds.per_class.box || 0;
  $("obs-n-empty").textContent = ds.empty;
  $("obs-photos-sub").textContent = ds.images < 150 ? `Aim for about 150–200 pictures (${150 - ds.images} more for 150).` : "Good set. Train the detector in step 3.";
  document.querySelectorAll(".obs-preview").forEach((el) => { el.checked = opt.show_detections; });
  // detector
  const t = o.train, training = t.state === "running";
  $("obs-arch-hint").textContent = o.arch.hint;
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
  // teach
  const te = o.teach, tm = te.model, tt = te.train, teaching = tt.state === "running";
  $("obs-n-clicks").textContent = te.examples;
  $("obs-agree").textContent = tm && tm.val_agreement !== null && tm.val_agreement !== undefined ? `${Math.round(100 * tm.val_agreement)}%` : "–";
  $("obs-agree-cm").textContent = tm && tm.val_median_cm !== null && tm.val_median_cm !== undefined ? `${Math.round(tm.val_median_cm)} cm` : "–";
  $("obs-opt-auto").checked = s.auto_step;
  $("obs-step-field").classList.toggle("hidden", !s.auto_step);
  if (document.activeElement !== $("obs-step_seconds")) { $("obs-step_seconds").value = s.step_seconds; $("obs-v-step").textContent = `${s.step_seconds.toFixed(2)} s`; }
  $("obs-teach-sub").textContent = s.stepping ? "Moving toward your click…"
    : !s.model ? "First train a road-following model (steps 2–3)."
    : !det ? "First train the detector (step 3): the car learns from what it sees."
    : te.examples < 100 ? `Aim for about 100–200 clicks (${100 - te.examples} more for 100).` : "Good set. Train the avoidance below.";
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
  $("obs-laps").textContent = L.laps;
  $("obs-best").textContent = L.best_lap ? `${fmt(L.best_lap)}s` : "–";
  $("obs-avoids").textContent = d.avoids;
  $("obs-backups").textContent = d.recoveries;
  $("obs-fps").textContent = d.running && d.fps ? Math.round(d.fps) : "–";
  $("obs-lap-button").disabled = !d.running;
  const full = d.running ? d.detector : opt.use_detector;
  $("obs-drive-sub").innerHTML = d.running
    ? `${full ? PHASES[d.phase] || cap(d.mode) : "Lane model only"}${d.phase === "avoid" && d.side ? `: steering ${d.side}` : ""}${d.mode && d.mode.startsWith("recovering") ? " · backing up" : ""}`
    : d.reason && !["stopped", "stopped by you"].includes(d.reason) ? `Stopped: ${d.reason}`
    : !s.model ? "Train a road-following model first (steps 2 and 3)."
    : full && !det ? "Train the detector and teach the avoidance first."
    : full && !tm ? "Teach the avoidance first (the Teach step)."
    : "Press <kbd>Space</kbd> to start or stop.";
  $("obs-drive-models").innerHTML = (s.model ? `Lane: <b>${s.model.label}</b>` : "Lane: none")
    + (full ? ` · Detector: <b>${det ? det.label : "none"}</b> · Avoidance: <b>${tm ? `${tm.examples} clicks` : "none"}</b>` : " · no detector")
    + (d.running && d.det_ms ? ` · detector ${d.det_ms.toFixed(0)} ms` : "");
  const vals = { ...o.avoid, throttle: o.throttle };
  document.querySelectorAll("[data-obs-setting]").forEach((el) => {
    const key = el.dataset.obsSetting;
    if (document.activeElement !== el) { el.value = vals[key]; $(`obs-v-${key}`).textContent = OBS_FMT[key](Number(vals[key])); }
  });
  renderObsSteps();
  const done = { setup: true, photos: ds.images >= 100, detector: !!det, teach: !!tm, drive: false };
  document.querySelectorAll("#obs-steps button").forEach((b) => b.classList.toggle("done", done[b.dataset.sub] && b.dataset.sub !== obsSub));
  if (s.mode === "obstacles") {
    const pill = $("drive-pill");
    const show = obsSub === "drive" || d.running;
    pill.className = `status-pill${show ? "" : " hidden"}${d.running ? "" : " stopped"}${d.running && d.phase && d.phase !== "cruise" ? " warn" : ""}`;
    pill.textContent = d.running ? (full ? PHASES[d.phase] || "Driving" : "Lane model only") : "Stopped";
  }
}

setObsSub(obsSub, false);
setMode("drive", false);
refresh();
setInterval(refresh, 250);

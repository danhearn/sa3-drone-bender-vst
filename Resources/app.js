// SA3 Morph — Hairline WebView front end.
//
// Loads a loop, then morphs its style in real time. The C++ MorphEngine owns
// the streaming stack (sm-music DiT + SAME-S, ring buffer, MLX worker) and
// plays continuously through Processor::processBlock. The UI:
//   - loads a source file (decoded native-side; peaks come back)
//   - drives live morph knobs (Amount/Character/Motion/Style/Mode) over the
//     bridge — each takes effect on the next tick (no regenerate)
//   - receives a "morphState" push (~30fps) from C++ for the live playhead +
//     telemetry meter.
// All audio I/O is JUCE-native; the WebView never touches AudioContext.

// ── JUCE bridge plumbing ─────────────────────────────────────────────
const promises = new Map();
let nextPromiseId = 0;

window.__JUCE__.backend.addEventListener("__juce__complete", ({ promiseId, result }) => {
    const handlers = promises.get(promiseId);
    if (!handlers) return;
    promises.delete(promiseId);
    handlers.resolve(result);
});

function getNativeFunction(name) {
    return (...args) => new Promise((resolve) => {
        const promiseId = nextPromiseId++;
        promises.set(promiseId, { resolve });
        window.__JUCE__.backend.emitEvent("__juce__invoke", {
            name, params: args, resultId: promiseId,
        });
    });
}

const getStatus      = getNativeFunction("getStatus");
const getUiState     = getNativeFunction("getUiState");
const setUiState     = getNativeFunction("setUiState");
const loadSource     = getNativeFunction("loadSource");
const startMorph     = getNativeFunction("startMorph");
const stopMorph      = getNativeFunction("stopMorph");
const setDenoise     = getNativeFunction("setDenoise");
const setSourceBlend = getNativeFunction("setSourceBlend");
const setVelocity    = getNativeFunction("setVelocity");
const setCfg         = getNativeFunction("setCfg");
const setEvolve      = getNativeFunction("setEvolve");
const setPrompt      = getNativeFunction("setPrompt");
const setQuality     = getNativeFunction("setQuality");
const setWindow      = getNativeFunction("setWindow");
const setSteps       = getNativeFunction("setSteps");
const setBending     = getNativeFunction("setBending");
const setLoopBars    = getNativeFunction("setLoopBars");
const setLoopBpm     = getNativeFunction("setLoopBpm");
const setDrift       = getNativeFunction("setDrift");
const requestStartLoop = getNativeFunction("requestStartLoop");
const requestStopLoop  = getNativeFunction("requestStopLoop");
const getLoopPeaks      = getNativeFunction("getLoopPeaks");

// ── Constants ────────────────────────────────────────────────────────
const SOURCE_PEAKS_N = 220;
const COLOR_FG = "oklch(0.96 0.005 60)";

// ── Contrastive bending: XY pad over 4 corner presets ───────────────────
// Order matches contraster_data_medium/dimensions.json (and the (5,1536)
// direction rows baked into bending_directions_medium.safetensors). 1.0 ==
// neutral (no bending) for that dimension.
const BEND_DIMENSIONS = [
    "Harmonic Brightness", "Melodic Activity", "Textural Density",
    "Rhythmic Intensity", "Register",
];
const BEND_LABELS = ["HB", "MA", "TD", "RI", "Reg"];
// A=(x=0,y=0) neutral; B/C/D explore distinct directions in the 5D space.
// Deviations from 1.0 set the bending strength; editable live via the
// corner-editor grid (state.bendCorners), persisted per-dimension.
const BEND_CORNER_NAMES = ["A", "B", "C", "D"];
const DEFAULT_BEND_CORNERS = {
    A: [1.0, 1.0, 1.0, 1.0, 1.0],
    B: [2.6, 2.2, 1.0, 1.0, 1.0],
    C: [1.0, 1.0, 2.6, 1.0, -0.2],
    D: [1.0, 1.0, 1.0, 2.6, 2.6],
};
// value(x,y) = (1-x)(1-y)*A + x(1-y)*B + (1-x)y*C + xy*D
function bilinearBend(x, y) {
    const c = state.bendCorners;
    const wa = (1 - x) * (1 - y), wb = x * (1 - y), wc = (1 - x) * y, wd = x * y;
    return BEND_DIMENSIONS.map((_, i) =>
        wa * c.A[i] + wb * c.B[i] + wc * c.C[i] + wd * c.D[i]);
}

// ── DOM refs ─────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);
const statusEl    = $("status");
const statusText  = $("status-text");
const errorBanner = $("error-banner");
const errorText   = $("error-text");
const errorDismiss = $("error-dismiss");

const sourceEl     = $("source");
const sourceEmpty  = $("source-empty");
const sourceLoaded = $("source-loaded");
const srcNameEl    = $("srcname-text");
const srcDurEl     = $("srcdur-text");
const srcWaveEl    = $("srcwave");
const drophintEl   = $("drophint");
const formatsEl    = $("formats");
const filePicker   = $("file-picker");

const promptEl   = $("prompt");
const promptClear = $("prompt-clear");
const bpmEl      = $("bpm");
const bpmValEl   = $("bpm-value");
const keyEl      = $("key");
const denoiseEl  = $("denoise");
const denoiseVal = $("denoise-value");
const blendEl    = $("blend");
const blendVal   = $("blend-value");
const velocityEl = $("velocity");
const velocityVal = $("velocity-value");
const cfgEl      = $("cfg");
const cfgVal     = $("cfg-value");
const windowEl   = $("window");
const stepsEl    = $("steps");
const stepsVal   = $("steps-value");
const evolveToggle = $("evolve-toggle");
const qualityToggle = $("quality-toggle");
const resetBtn   = $("reset");
const playBtn    = $("play");
const playLabel  = $("play-label");

const engineToggle = $("engine-toggle");
const loopBarsEl   = $("loop-bars");
const driftEl      = $("drift");
const driftVal     = $("drift-value");
const restartLoopBtn = $("restart-loop");

const meterEl    = $("meter");
const mTick      = $("m-tick");
const mDecode    = $("m-decode");
const mGens      = $("m-gens");

const bendPad     = $("bend-pad");
const bendHandle  = $("bend-handle");
const bendReadout = $("bend-readout");
const bendCornersEl   = $("bend-corners");
const bendEditToggle  = $("bend-edit-toggle");

// ── State ────────────────────────────────────────────────────────────
const state = {
    fileName: null,
    hasSource: false,
    fileSeconds: null,
    sourcePeaks: null,
    playing: false,
    evolve: false,
    quality: true,     // default Quality (medium) — matches MorphEngine default
    lastB64: null,     // kept so a Model-mode switch can reload the same source
    phase: "idle",
    engineMode: "morph",   // "morph" (drop-file morph) | "loop" (self-generating drift)
    loopBars: 2,
    drift: 0.35,
    loopPeaks: null,       // peaks of the currently-looping render (Loop mode)
    loopSecs: 0,
    bendX: 0.5, bendY: 0.5,   // bending XY pad position (center == avg of corners)
    bendCorners: {
        A: [...DEFAULT_BEND_CORNERS.A], B: [...DEFAULT_BEND_CORNERS.B],
        C: [...DEFAULT_BEND_CORNERS.C], D: [...DEFAULT_BEND_CORNERS.D],
    },
};

// ── Status / error ───────────────────────────────────────────────────
function setStatus(text, cls = "") {
    statusText.textContent = text;
    statusEl.className = "status" + (cls ? " " + cls : "");
}
function showError(msg) { errorText.textContent = msg; errorBanner.hidden = false; }
function clearError() { errorBanner.hidden = true; }
errorDismiss.addEventListener("click", clearError);

// ── Waveform ─────────────────────────────────────────────────────────
function escapeAttr(s) { return String(s).replace(/"/g, "&quot;"); }
let waveformIdCounter = 0;
let srcWfHandle = null;
let playheadEl = null;
let lastLoopCompletions = -1;   // last s.completions seen in Loop mode (drives peaks refresh)

function mountWaveform(el, peaks, opts = {}) {
    const { height = 36, barWidth = 1, gap = 1, color = "currentColor" } = opts;
    const totalWidth = peaks.length * (barWidth + gap) - gap;
    const cy = height / 2;
    let d = `M 0 ${cy}`;
    for (let i = 0; i < peaks.length; i++) {
        const x = i * (barWidth + gap) + barWidth / 2;
        d += ` L ${x} ${cy - peaks[i] * (height * 0.46)}`;
    }
    for (let i = peaks.length - 1; i >= 0; i--) {
        const x = i * (barWidth + gap) + barWidth / 2;
        d += ` L ${x} ${cy + peaks[i] * (height * 0.46)}`;
    }
    d += " Z";
    el.innerHTML = `
    <svg viewBox="0 0 ${totalWidth} ${height}" preserveAspectRatio="none"
         width="100%" height="${height}" style="display:block">
      <path d="${d}" fill="${escapeAttr(color)}" fill-opacity="0.22" />
      <path d="${d}" fill="${escapeAttr(color)}" fill-opacity="0.7" />
    </svg>
    <div class="playhead" style="left:0%"></div>`;
    playheadEl = el.querySelector(".playhead");
}

function renderSource(pending = false) {
    if (state.engineMode === "loop") {
        if (!state.loopPeaks || state.loopPeaks.length === 0) {
            sourceEl.classList.add("empty");
            sourceEmpty.hidden = false;
            sourceLoaded.hidden = true;
            drophintEl.textContent = state.playing ? "Rendering first loop…" : "Start Loop below";
            formatsEl.hidden = true;
            return;
        }
        sourceEl.classList.remove("empty");
        sourceEmpty.hidden = true;
        sourceLoaded.hidden = false;
        srcNameEl.textContent = "Loop";
        srcDurEl.textContent = state.loopSecs ? ` ${state.loopSecs.toFixed(2)}s · 44.1 kHz` : "";
        mountWaveform(srcWaveEl, state.loopPeaks, { color: COLOR_FG });
        return;
    }
    if (!state.hasSource && !state.fileName) {
        sourceEl.classList.add("empty");
        sourceEmpty.hidden = false;
        sourceLoaded.hidden = true;
        drophintEl.innerHTML = '<b>Drop</b> a loop, or <b>browse&hairsp;…</b>';
        formatsEl.hidden = false;
        return;
    }
    sourceEl.classList.remove("empty");
    sourceEmpty.hidden = true;
    sourceLoaded.hidden = false;
    srcNameEl.textContent = state.fileName || "";
    srcDurEl.textContent = state.fileSeconds
        ? ` ${state.fileSeconds.toFixed(2)}s · 44.1 kHz`
        : (pending ? " decoding..." : "");
    if (state.sourcePeaks && state.sourcePeaks.length > 0) {
        mountWaveform(srcWaveEl, state.sourcePeaks, { color: COLOR_FG });
    } else {
        srcWaveEl.innerHTML = "";
        playheadEl = null;
    }
}

// Loop mode: fetch peaks for the most recently completed drift render and
// redraw the source waveform. Called when morphState's completions counter
// advances (and once after a successful (re)start).
async function refreshLoopPeaks() {
    let peaks;
    try { peaks = await getLoopPeaks(); } catch { return; }
    if (peaks && peaks.length > 0) {
        state.loopPeaks = peaks.map(Number);
        renderSource();
    }
}

// ── File → base64 (chunked) ──────────────────────────────────────────
function fileToBase64(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
            const buf = new Uint8Array(reader.result);
            const CHUNK = 0x8000;
            let binary = "";
            for (let i = 0; i < buf.length; i += CHUNK)
                binary += String.fromCharCode.apply(null, buf.subarray(i, i + CHUNK));
            resolve(btoa(binary));
        };
        reader.onerror = () => reject(reader.error);
        reader.readAsArrayBuffer(file);
    });
}

async function loadFile(file) {
    const b64 = await fileToBase64(file);
    state.fileName = file.name;
    state.lastB64 = b64;     // keep so a Model-mode switch can reload it
    await loadFromB64(b64);
    saveUiSoon();
}

async function loadFromB64(b64) {
    clearError();
    state.hasSource = false;
    state.playing = false;
    updatePlayButton();
    renderSource(/*pending=*/true);
    setStatus(state.quality ? "Loading (Quality)..." : "Loading models...", "accent");

    let resp;
    try {
        resp = await loadSource({ audioBase64: b64, peaksN: SOURCE_PEAKS_N });
    } catch (e) {
        showError("Load bridge error: " + e);
        setStatus("Error", "error");
        return;
    }
    if (!resp || !resp.ok) {
        showError((resp && resp.error) || "load failed");
        setStatus("Error", "error");
        state.hasSource = false;
        renderSource();
        return;
    }
    state.hasSource = true;
    state.fileSeconds = Number(resp.duration) || null;
    state.sourcePeaks = (resp.peaks || []).map(Number);
    renderSource();
    // Loading completes already morphing + playing (engine starts playback on ready).
    state.playing = true;
    setStatus("Morphing", "accent");
    meterEl.hidden = false;
    // Push the current control values to the freshly-loaded engine.
    pushAllControls();
    updatePlayButton();
}

// ── Controls ─────────────────────────────────────────────────────────
denoiseEl.addEventListener("input", () => {
    denoiseVal.textContent = Number(denoiseEl.value).toFixed(2);
    setDenoise(Number(denoiseEl.value));
    saveUiSoon();
});
// Intensity rebuilds the styled target (a brief one-shot generation), so apply it
// on release (change) rather than every input frame — dragging only updates the
// label; letting go recomputes the Amount=1 endpoint once.
blendEl.addEventListener("input", () => {
    blendVal.textContent = Number(blendEl.value).toFixed(2);
    saveUiSoon();
});
blendEl.addEventListener("change", () => {
    setSourceBlend(Number(blendEl.value));
});
velocityEl.addEventListener("input", () => {
    velocityVal.textContent = Number(velocityEl.value).toFixed(2);
    setVelocity(Number(velocityEl.value));
    saveUiSoon();
});
// CFG rebuilds the styled target (brief one-shot) -> apply on release, label on input.
cfgEl.addEventListener("input", () => {
    cfgVal.textContent = Number(cfgEl.value).toFixed(1);
    saveUiSoon();
});
cfgEl.addEventListener("change", () => {
    setCfg(Number(cfgEl.value));
});
// Window: morph the last N seconds. Fixed when the generator is built -> reload.
windowEl.addEventListener("change", async () => {
    let s = Math.round(Number(windowEl.value));
    if (!isFinite(s)) s = 10;
    s = Math.max(2, Math.min(30, s));
    windowEl.value = s;
    const changed = await setWindow(s);
    if (changed && state.lastB64) await loadFromB64(state.lastB64);
    saveUiSoon();
});
// Steps: diffusion steps per window. Fixed when the generator is built -> reload.
stepsEl.addEventListener("input", () => { stepsVal.textContent = String(Math.round(Number(stepsEl.value))); });
stepsEl.addEventListener("change", async () => {
    const n = Math.max(2, Math.min(16, Math.round(Number(stepsEl.value))));
    stepsEl.value = n; stepsVal.textContent = String(n);
    const changed = await setSteps(n);
    if (changed && state.lastB64) await loadFromB64(state.lastB64);
    saveUiSoon();
});
// Build the prompt the engine actually sees: wrap the user's Style in SA3's trained
// caption format and append the manual BPM / Key anchors (the offline remix recipe).
// Empty Style -> empty prompt (free variation / morph back to source).
function buildPrompt() {
    let p = promptEl.value.trim();
    if (!p) return "";
    if (!/^TrackType:/i.test(p)) p = "TrackType: Music, VocalType: Instrumental. " + p;
    if (!/[.!?]\s*$/.test(p)) p += ".";
    const bpm = bpmValEl.value.trim();
    const key = keyEl.value.trim();
    if (bpm) p += ` ${bpm} BPM.`;
    if (key) p += ` Key: ${key}.`;
    return p;
}
function sendPrompt() { setPrompt(buildPrompt()); }

function updatePromptClear() { promptClear.hidden = !promptEl.value; }
promptEl.addEventListener("input", updatePromptClear);
promptEl.addEventListener("change", () => { sendPrompt(); saveUiSoon(); });

// BPM: slider <-> number field stay in sync; either re-sends the (templated) prompt.
// In Loop mode, BPM also sets the loop length in seconds (bars * 60/bpm * 4) ->
// restart the chain if it changed and the loop is running.
async function handleLoopBpmChange() {
    if (state.engineMode !== "loop") return;
    const changed = await setLoopBpm(Number(bpmEl.value));
    if (changed && state.playing) await restartLoop();
}
bpmEl.addEventListener("input", () => { bpmValEl.value = bpmEl.value; });
bpmEl.addEventListener("change", () => { bpmValEl.value = bpmEl.value; sendPrompt(); handleLoopBpmChange(); saveUiSoon(); });
bpmValEl.addEventListener("change", () => {
    const v = parseInt(bpmValEl.value, 10);
    if (isFinite(v)) bpmEl.value = Math.max(40, Math.min(200, v));
    sendPrompt(); handleLoopBpmChange(); saveUiSoon();
});
keyEl.addEventListener("change", () => { sendPrompt(); saveUiSoon(); });

// Clear Style: empties the prompt so the output morphs back toward the dry source.
promptClear.addEventListener("click", () => {
    promptEl.value = "";
    sendPrompt();
    updatePromptClear();
    promptEl.focus();
    saveUiSoon();
});
evolveToggle.addEventListener("click", () => {
    state.evolve = !state.evolve;
    evolveToggle.textContent = state.evolve ? "Evolve" : "Coherent";
    evolveToggle.classList.toggle("one-shot", state.evolve);
    setEvolve(state.evolve);
    saveUiSoon();
});

qualityToggle.addEventListener("click", async () => {
    state.quality = !state.quality;
    qualityToggle.textContent = state.quality ? "Quality" : "Live";
    qualityToggle.classList.toggle("one-shot", state.quality);
    const changed = await setQuality(state.quality);
    // Family is fixed per generator -> reload the current source to apply.
    if (changed && state.lastB64) await loadFromB64(state.lastB64);
    saveUiSoon();
});

// ── Engine: Morph (drop-file style-morph) vs Loop (self-generating drift) ──
// Shows/hides the morph-only (source/Amount/Intensity/Window/Mode) vs
// loop-only (Bars/Drift/Restart Loop) controls; the Bend XY pad, Style/BPM/
// Key/CFG/Motion/Steps/Model stay visible in both modes.
function applyEngineModeVisibility() {
    const loop = state.engineMode === "loop";
    document.querySelectorAll(".morph-only").forEach((el) => { el.hidden = loop; });
    document.querySelectorAll(".loop-only").forEach((el) => { el.hidden = !loop; });
}

engineToggle.addEventListener("click", async () => {
    const goingToLoop = state.engineMode !== "loop";
    if (goingToLoop) {
        // Pause morph playback; Start Loop tears down the morph generator.
        if (state.playing) { await stopMorph(); }
        state.playing = false;
        meterEl.hidden = true;
        state.engineMode = "loop";
        engineToggle.textContent = "Loop";
        engineToggle.classList.add("one-shot");
        applyEngineModeVisibility();
        renderSource();
        setStatus("Idle");
    } else {
        // Tear down the drift generator (if any) and return to Morph.
        if (state.playing) { await requestStopLoop(); }
        state.playing = false;
        meterEl.hidden = true;
        state.engineMode = "morph";
        engineToggle.textContent = "Morph";
        engineToggle.classList.remove("one-shot");
        applyEngineModeVisibility();
        renderSource();
        if (state.hasSource && state.lastB64) await loadFromB64(state.lastB64);
        else setStatus("Drop a loop");
    }
    updatePlayButton();
    saveUiSoon();
});

// ── Drift loop controls ─────────────────────────────────────────────
// Re-runs requestStartLoop(): tears down the current generator/ring and
// starts a fresh t2a-rooted drift chain at the current Style/Bars/BPM/Drift.
async function restartLoop() {
    playBtn.disabled = true;
    playBtn.classList.remove("busy");
    playLabel.textContent = "Loading...";
    state.playing = false;
    meterEl.hidden = true;
    setStatus("Loading models...", "accent");
    let resp;
    try {
        resp = await requestStartLoop();
    } catch (e) {
        showError("Loop bridge error: " + e);
        setStatus("Error", "error");
        playBtn.disabled = false;
        updatePlayButton();
        return;
    }
    if (resp && resp.ok) {
        state.playing = true;
        setStatus("Looping", "accent");
        meterEl.hidden = false;
        // Fresh chain: drop any stale waveform and re-arm the completions
        // watcher so the next morphState tick fetches the warm-up render's peaks.
        state.loopPeaks = null;
        state.loopSecs = 0;
        lastLoopCompletions = -1;
        renderSource();
        pushAllControls();
    } else {
        showError((resp && resp.error) || "loop start failed");
        setStatus("Error", "error");
    }
    playBtn.disabled = false;
    updatePlayButton();
}

// Bars: loop length in 4/4 bars. Fixed per generator -> restart if looping.
loopBarsEl.addEventListener("change", async () => {
    let n = Math.round(Number(loopBarsEl.value));
    if (!isFinite(n)) n = 2;
    n = Math.max(1, Math.min(8, n));
    loopBarsEl.value = n;
    const changed = await setLoopBars(n);
    if (changed && state.playing) await restartLoop();
    saveUiSoon();
});

// Drift: how far each new render departs from the last. Live, no restart.
driftEl.addEventListener("input", () => {
    driftVal.textContent = Number(driftEl.value).toFixed(2);
    setDrift(Number(driftEl.value));
    saveUiSoon();
});

restartLoopBtn.addEventListener("click", () => { restartLoop(); });

function pushAllControls() {
    setDenoise(Number(denoiseEl.value));
    setSourceBlend(Number(blendEl.value));
    setVelocity(Number(velocityEl.value));
    setCfg(Number(cfgEl.value));
    setEvolve(state.evolve);
    if (promptEl.value) sendPrompt();
    setBendingXY(state.bendX, state.bendY);
}

// ── Bend: XY pad ─────────────────────────────────────────────────────
// Computes the 5 bilinearly-interpolated bending scales for (x,y) in [0,1]^2,
// pushes each to the engine, and updates the handle + readout.
function setBendingXY(x, y) {
    x = Math.max(0, Math.min(1, x));
    y = Math.max(0, Math.min(1, y));
    state.bendX = x; state.bendY = y;
    const scales = bilinearBend(x, y);
    scales.forEach((v, i) => setBending(i, v));
    bendHandle.style.left = (x * 100) + "%";
    bendHandle.style.top = (y * 100) + "%";
    bendReadout.textContent = BEND_LABELS.map((l, i) => `${l} ${scales[i].toFixed(2)}`).join("  ");
}

let bendDragging = false;
function bendPointerXY(e) {
    const rect = bendPad.getBoundingClientRect();
    return [(e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height];
}
bendPad.addEventListener("pointerdown", (e) => {
    bendDragging = true;
    bendPad.setPointerCapture(e.pointerId);
    const [x, y] = bendPointerXY(e);
    setBendingXY(x, y);
});
bendPad.addEventListener("pointermove", (e) => {
    if (!bendDragging) return;
    const [x, y] = bendPointerXY(e);
    setBendingXY(x, y);
});
bendPad.addEventListener("pointerup", (e) => {
    bendDragging = false;
    bendPad.releasePointerCapture(e.pointerId);
    saveUiSoon();
});

// ── Bend: corner editor (5 dims x A/B/C/D, raw bending scales) ─────────
function renderBendCorners() {
    const head = `<div class="bend-corners-row bend-corners-head">
        <span class="bend-corners-lbl"></span>
        ${BEND_CORNER_NAMES.map((c) => `<span>${c}</span>`).join("")}
    </div>`;
    const rows = BEND_DIMENSIONS.map((_, i) => `
        <div class="bend-corners-row">
            <span class="bend-corners-lbl">${BEND_LABELS[i]}</span>
            ${BEND_CORNER_NAMES.map((c) => `
                <input type="number" step="0.1" min="-5" max="5"
                       data-corner="${c}" data-dim="${i}"
                       value="${state.bendCorners[c][i]}" />
            `).join("")}
        </div>`).join("");
    const foot = `<div class="bend-corners-foot">
        <button type="button" class="mode-toggle" id="bend-corners-reset"
                title="Reset all four corner presets to neutral (1.0)">Reset corners</button>
    </div>`;
    bendCornersEl.innerHTML = head + rows + foot;
}
bendCornersEl.addEventListener("input", (e) => {
    const t = e.target;
    if (t.tagName !== "INPUT") return;
    const v = Number(t.value);
    if (!Number.isFinite(v)) return;
    state.bendCorners[t.dataset.corner][Number(t.dataset.dim)] = v;
    setBendingXY(state.bendX, state.bendY);
    saveUiSoon();
});
bendCornersEl.addEventListener("click", (e) => {
    if (e.target.id !== "bend-corners-reset") return;
    const neutral = BEND_DIMENSIONS.map(() => 1.0);
    state.bendCorners = {
        A: [...neutral], B: [...neutral], C: [...neutral], D: [...neutral],
    };
    renderBendCorners();
    setBendingXY(state.bendX, state.bendY);
    saveUiSoon();
});
bendEditToggle.addEventListener("click", () => {
    const show = bendCornersEl.hidden;
    if (show) renderBendCorners();
    bendCornersEl.hidden = !show;
    bendEditToggle.classList.toggle("one-shot", show);
});

// Reset the morph sliders + Mode to defaults (leaves Style / Window / Model and
// the loaded source untouched). Intensity+CFG share one styled-target rebuild.
const DEFAULTS = { denoise: 0.5, blend: 0.6, velocity: 1.0, cfg: 4.0 };
resetBtn.addEventListener("click", () => {
    denoiseEl.value = DEFAULTS.denoise;  denoiseVal.textContent = DEFAULTS.denoise.toFixed(2);  setDenoise(DEFAULTS.denoise);
    blendEl.value = DEFAULTS.blend;      blendVal.textContent = DEFAULTS.blend.toFixed(2);      setSourceBlend(DEFAULTS.blend);
    velocityEl.value = DEFAULTS.velocity; velocityVal.textContent = DEFAULTS.velocity.toFixed(2); setVelocity(DEFAULTS.velocity);
    cfgEl.value = DEFAULTS.cfg;          cfgVal.textContent = DEFAULTS.cfg.toFixed(1);          setCfg(DEFAULTS.cfg);
    if (state.evolve) {
        state.evolve = false;
        evolveToggle.textContent = "Coherent";
        evolveToggle.classList.remove("one-shot");
        setEvolve(false);
    }
    saveUiSoon();
});

// ── Transport ────────────────────────────────────────────────────────
function updatePlayButton() {
    if (state.engineMode === "loop") {
        playBtn.disabled = false;
        playLabel.textContent = state.playing ? "Stop Loop" : "Start Loop";
    } else {
        playBtn.disabled = !state.hasSource;
        playLabel.textContent = state.playing ? "Stop" : "Play";
    }
    playBtn.classList.toggle("busy", state.playing);
}
playBtn.addEventListener("click", async () => {
    if (state.engineMode === "loop") {
        if (state.playing) {
            playBtn.disabled = true;
            await requestStopLoop();
            state.playing = false;
            meterEl.hidden = true;
            setStatus("Idle");
            playBtn.disabled = false;
            updatePlayButton();
        } else {
            await restartLoop();
        }
        return;
    }
    if (!state.hasSource) return;
    if (state.playing) { await stopMorph(); state.playing = false; setStatus("Stopped"); }
    else               { await startMorph(); state.playing = true;  setStatus("Morphing", "accent"); }
    updatePlayButton();
});

// ── Live morph state push (C++ → JS, ~30fps) ─────────────────────────
window.__JUCE__.backend.addEventListener("morphState", (s) => {
    if (!s) return;
    if (playheadEl && s.loopSecs > 0) {
        playheadEl.style.left = (Math.max(0, Math.min(1, s.progress)) * 100).toFixed(2) + "%";
    }
    if (!meterEl.hidden) {
        mTick.textContent   = s.tickMs   ? s.tickMs.toFixed(0) + " ms" : "–";
        mDecode.textContent = s.decodeMs ? s.decodeMs.toFixed(0) + " ms" : "–";
        mGens.textContent   = s.completions != null ? String(s.completions) : "–";
    }
    if (state.engineMode === "loop") {
        if (s.loopSecs > 0) state.loopSecs = s.loopSecs;
        if (state.playing && s.completions != null && s.completions !== lastLoopCompletions) {
            lastLoopCompletions = s.completions;
            refreshLoopPeaks();
        }
    }
});

// ── UI state persistence ─────────────────────────────────────────────
let saveTimer = null;
function saveUiSoon() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
        setUiState(JSON.stringify({
            prompt: promptEl.value,
            bpm: bpmValEl.value,
            key: keyEl.value,
            denoise: denoiseEl.value,
            blend: blendEl.value,
            velocity: velocityEl.value,
            cfg: cfgEl.value,
            window: windowEl.value,
            steps: stepsEl.value,
            evolve: state.evolve,
            quality: state.quality,
            bendX: state.bendX,
            bendY: state.bendY,
            bendCorners: state.bendCorners,
            engineMode: state.engineMode,
            loopBars: state.loopBars,
            drift: state.drift,
        }));
    }, 250);
}
async function restoreUiState() {
    let json;
    try { json = await getUiState(); } catch { return; }
    if (!json) return;
    let s; try { s = JSON.parse(json); } catch { return; }
    if (s.prompt != null) { promptEl.value = s.prompt; updatePromptClear(); }
    if (s.bpm != null) { bpmValEl.value = s.bpm; if (s.bpm) bpmEl.value = s.bpm; }
    if (s.key != null) { keyEl.value = s.key; }
    if (s.denoise != null) { denoiseEl.value = s.denoise; denoiseVal.textContent = Number(s.denoise).toFixed(2); }
    if (s.blend != null) { blendEl.value = s.blend; blendVal.textContent = Number(s.blend).toFixed(2); }
    if (s.velocity != null) { velocityEl.value = s.velocity; velocityVal.textContent = Number(s.velocity).toFixed(2); }
    if (s.cfg != null) { cfgEl.value = s.cfg; cfgVal.textContent = Number(s.cfg).toFixed(1); }
    if (s.window != null) { windowEl.value = s.window; setWindow(Number(s.window)); }
    if (s.steps != null) { stepsEl.value = s.steps; stepsVal.textContent = String(Math.round(Number(s.steps))); setSteps(Number(s.steps)); }
    if (s.evolve != null) {
        state.evolve = !!s.evolve;
        evolveToggle.textContent = state.evolve ? "Evolve" : "Coherent";
        evolveToggle.classList.toggle("one-shot", state.evolve);
    }
    if (s.quality != null) {
        state.quality = !!s.quality;
        qualityToggle.textContent = state.quality ? "Quality" : "Live";
        qualityToggle.classList.toggle("one-shot", state.quality);
        setQuality(state.quality);   // sync engine's desired family (applied on next load)
    }
    if (s.bendCorners) {
        for (const c of BEND_CORNER_NAMES) {
            const v = s.bendCorners[c];
            if (Array.isArray(v) && v.length === 5) state.bendCorners[c] = v.map(Number);
        }
    }
    if (s.bendX != null) state.bendX = Number(s.bendX);
    if (s.bendY != null) state.bendY = Number(s.bendY);
    // Move the handle/readout now; the engine-side scales are pushed by
    // pushAllControls() once a source is loaded (no generator before that).
    bendHandle.style.left = (state.bendX * 100) + "%";
    bendHandle.style.top = (state.bendY * 100) + "%";
    bendReadout.textContent = BEND_LABELS.map((l, i) =>
        `${l} ${bilinearBend(state.bendX, state.bendY)[i].toFixed(2)}`).join("  ");
    if (s.loopBars != null) {
        state.loopBars = Math.max(1, Math.min(8, Math.round(Number(s.loopBars))));
        loopBarsEl.value = state.loopBars;
        setLoopBars(state.loopBars);
    }
    if (s.drift != null) {
        state.drift = Number(s.drift);
        driftEl.value = state.drift;
        driftVal.textContent = state.drift.toFixed(2);
        setDrift(state.drift);
    }
    // Restore the Engine mode toggle position only -- never auto-start the loop
    // (avoid a surprise model load on plugin open).
    if (s.engineMode === "loop") {
        state.engineMode = "loop";
        engineToggle.textContent = "Loop";
        engineToggle.classList.add("one-shot");
    }
    applyEngineModeVisibility();
    renderSource();
    updatePlayButton();
}

// ── File input + drag/drop ───────────────────────────────────────────
filePicker.addEventListener("change", () => {
    const f = filePicker.files && filePicker.files[0];
    if (f) loadFile(f);
    filePicker.value = "";
});
sourceEmpty.addEventListener("click", () => {
    if (state.engineMode === "loop") return;   // no file source in Loop mode
    filePicker.click();
});

let dragDepth = 0;
function acceptDrag(e) {
    if (state.engineMode === "loop") return;   // no file drops in Loop mode
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
}
document.addEventListener("dragenter", (e) => {
    if (state.engineMode === "loop") return;
    acceptDrag(e); dragDepth++;
    if (dragDepth === 1) sourceEl.classList.add("drag");
});
document.addEventListener("dragover", acceptDrag);
document.addEventListener("dragleave", (e) => {
    if (state.engineMode === "loop") return;
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) sourceEl.classList.remove("drag");
});
document.addEventListener("drop", (e) => {
    if (state.engineMode === "loop") return;
    e.preventDefault();
    dragDepth = 0;
    sourceEl.classList.remove("drag");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) loadFile(file);
});

// ── Keyboard ─────────────────────────────────────────────────────────
document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.code === "Space") { e.preventDefault(); playBtn.click(); }
});

// ── Init ─────────────────────────────────────────────────────────────
bendReadout.textContent = BEND_LABELS.map((l, i) =>
    `${l} ${bilinearBend(state.bendX, state.bendY)[i].toFixed(2)}`).join("  ");
denoiseVal.textContent = Number(denoiseEl.value).toFixed(2);
blendVal.textContent = Number(blendEl.value).toFixed(2);
velocityVal.textContent = Number(velocityEl.value).toFixed(2);
cfgVal.textContent = Number(cfgEl.value).toFixed(1);
driftVal.textContent = Number(driftEl.value).toFixed(2);
updatePromptClear();
renderSource();
applyEngineModeVisibility();
updatePlayButton();
restoreUiState();
setStatus("Drop a loop");

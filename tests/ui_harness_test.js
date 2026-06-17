const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const root = `${__dirname}/..`;
const html = fs.readFileSync(`${root}/Resources/index.html`, "utf8");
const app = fs.readFileSync(`${root}/Resources/app.js`, "utf8");

class ClassList {
    constructor(value = "") { this.values = new Set(value.split(/\s+/).filter(Boolean)); }
    add(v) { this.values.add(v); }
    remove(v) { this.values.delete(v); }
    contains(v) { return this.values.has(v); }
    toggle(v, force) {
        const on = force == null ? !this.values.has(v) : !!force;
        if (on) this.values.add(v); else this.values.delete(v);
        return on;
    }
}

class Element {
    constructor(attrs = {}) {
        this.id = attrs.id || "";
        this.tagName = (attrs.tag || "div").toUpperCase();
        this.classList = new ClassList(attrs.class || "");
        this.dataset = attrs.dataset || {};
        this.hidden = !!attrs.hidden;
        this.value = attrs.value || "";
        this.textContent = "";
        this.style = {};
        this.files = [];
        this.listeners = {};
        this.innerHTML = "";
    }
    addEventListener(name, fn) { this.listeners[name] = fn; }
    querySelectorAll(selector) { return documentQuery(selector); }
    querySelector() { return null; }
    setAttribute(name, value) { this[name] = value; }
    closest(selector) { return selector === ".engine-option" && this.classList.contains("engine-option") ? this : null; }
    focus() {}
    click() {}
    setPointerCapture() {}
    releasePointerCapture() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; }
}

let allElements = [];
let byId = {};
function parseElements() {
    allElements = [];
    byId = {};
    const tagRe = /<([a-z][\w-]*)([^>]*)>/gi;
    for (const match of html.matchAll(tagRe)) {
        const attrs = match[2];
        const attr = (name) => {
            const found = attrs.match(new RegExp(`${name}="([^"]*)"`, "i"));
            return found ? found[1] : "";
        };
        const id = attr("id");
        const className = attr("class");
        if (!id && !className) continue;
        const mode = attr("data-engine-mode");
        const el = new Element({
            tag: match[1],
            id,
            class: className,
            value: attr("value"),
            hidden: /\shidden(?:\s|>|$)/i.test(attrs),
            dataset: mode ? { engineMode: mode } : {},
        });
        allElements.push(el);
        if (id) byId[id] = el;
    }
}

function documentQuery(selector) {
    if (!selector.startsWith(".")) return [];
    const className = selector.slice(1);
    return allElements.filter((el) => el.classList.contains(className));
}

async function loadHarness(persisted = "") {
    parseElements();
    let saved = null;
    const listeners = {};
    const native = {
        getUiState: () => persisted,
        setUiState: (args) => { saved = args[0]; },
        getLoopPeaks: () => [],
        requestStartLoop: () => ({ ok: true }),
        requestStartFixedLoop: () => ({ ok: true }),
        requestStopLoop: () => ({ ok: true }),
    };
    const backend = {
        addEventListener(name, fn) { listeners[name] = fn; },
        emitEvent(name, payload) {
            if (name !== "__juce__invoke") return;
            const result = native[payload.name] ? native[payload.name](payload.params) : undefined;
            queueMicrotask(() => listeners.__juce__complete({
                promiseId: payload.resultId,
                result,
            }));
        },
    };
    const document = {
        getElementById: (id) => byId[id],
        querySelectorAll: documentQuery,
        addEventListener() {},
    };
    const context = {
        console,
        document,
        setTimeout,
        clearTimeout,
        queueMicrotask,
        FileReader: class {},
        btoa: () => "",
    };
    context.window = context;
    context.window.__JUCE__ = { backend };
    vm.createContext(context);
    vm.runInContext(`${app}\n;globalThis.__uiTest = { state, applyEngineModeVisibility, saveUiSoon };`, context);
    await new Promise((resolve) => setTimeout(resolve, 0));
    return { context, getSaved: () => saved };
}

function controlOrder(mode) {
    const controls = html.match(/<section class="controls"[\s\S]*?<\/section>/)[0];
    const entries = [];
    const tokenRe = /<div class="row([^"]*)"[\s\S]*?<span class="lbl">([^<]+)<\/span>[\s\S]*?<\/div>|<button[^>]*id="(restart-loop|new-noise|play)"[^>]*>[\s\S]*?(?:<span[^>]*>)?([^<]+)(?:<\/span>)?[\s\S]*?<\/button>/g;
    for (const match of controls.matchAll(tokenRe)) {
        if (match[2]) {
            const classes = match[1];
            if (classes.includes("morph-only") && mode !== "morph") continue;
            if (classes.includes("drift-only") && mode !== "drift") continue;
            if (classes.includes("generated-only") && mode === "morph") continue;
            entries.push(match[2].trim());
        } else if (match[3] === "restart-loop" && mode === "drift") {
            entries.push("Restart Drift");
        } else if (match[3] === "new-noise" && mode === "loop") {
            entries.push("New Noise");
        } else if (match[3] === "play") {
            entries.push("Play/Stop");
        }
    }
    return entries;
}

(async () => {
    assert.deepStrictEqual(controlOrder("morph"), [
        "Engine", "Style", "BPM", "Key", "Amount", "Noise", "CFG",
        "Motion", "Window", "Steps", "Play/Stop",
    ]);
    assert.deepStrictEqual(controlOrder("drift"), [
        "Engine", "Style", "BPM", "Key", "Amount", "CFG", "Motion",
        "Bars", "Steps", "Restart Drift", "Play/Stop",
    ]);
    assert.deepStrictEqual(controlOrder("loop"), [
        "Engine", "Style", "BPM", "Key", "CFG", "Motion", "Bars",
        "Steps", "New Noise", "Play/Stop",
    ]);

    const legacy = await loadHarness(JSON.stringify({
        engineMode: "loop",
        denoise: 0.5,
        blend: 0.6,
        evolve: true,
        drift: 0.2,
        quality: false,
    }));
    assert.strictEqual(legacy.context.__uiTest.state.engineMode, "drift");
    assert.strictEqual(legacy.context.__uiTest.state.noiseMode, "drift");
    assert(Math.abs(legacy.context.__uiTest.state.morphAmount - 0.435) < 1e-9);
    assert.strictEqual(legacy.context.__uiTest.state.driftAmount, 0.2);
    assert.strictEqual(byId["row-drift"].hidden, false);
    assert.strictEqual(byId["new-noise"].hidden, true);

    const current = await loadHarness(JSON.stringify({
        engineMode: "loop",
        morphAmount: 0.7,
        driftAmount: 0.4,
        noiseMode: "fixed",
    }));
    assert.strictEqual(current.context.__uiTest.state.engineMode, "loop");
    assert.strictEqual(byId["row-drift"].hidden, true);
    assert.strictEqual(byId["new-noise"].hidden, false);

    current.context.__uiTest.state.morphAmount = 0.63;
    current.context.__uiTest.state.driftAmount = 0.27;
    current.context.__uiTest.saveUiSoon();
    await new Promise((resolve) => setTimeout(resolve, 300));
    const saved = JSON.parse(current.getSaved());
    assert.strictEqual(saved.morphAmount, 0.63);
    assert.strictEqual(saved.driftAmount, 0.27);
    assert(!Object.hasOwn(saved, "denoise"));
    assert(!Object.hasOwn(saved, "blend"));
    assert(!Object.hasOwn(saved, "quality"));

    console.log("UI harness: PASS");
})().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});

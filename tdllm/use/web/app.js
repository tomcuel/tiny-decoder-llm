// The page: tabs, settings, and messages to the worker that runs the models (worker.js).
const SAMPLE_PROMPTS = ["The capital of France is", "Photosynthesis is the process by which",
  "Once upon a time, there was", "Three ways to save water are"];                       // as tdllm/config.py
const SAMPLE_QUESTIONS = ["What is the capital of France?", "Explain in one sentence why the sky is blue.",
  "Give me three tips to sleep better."];

const $ = (id) => document.getElementById(id);
const DEVICE = new URLSearchParams(location.search).get("device");      // ?device=webgpu, else WebAssembly
const state = { complete: { ready: false, busy: false, text: "" }, chat: { ready: false, busy: false, text: "" } };
let worker = startWorker();
const history = [];              // the chat so far: {role, content}
let promptShown = "";

// ---- tabs ---------------------------------------------------------------------------------
function openTab(kind) {
  for (const k of ["complete", "chat"]) {
    $(`tab-${k}`).setAttribute("aria-selected", String(k === kind));
    $(k).hidden = k !== kind;
  }
  load(kind);
}
function load(kind) {
  if (state[kind].ready || state[kind].loading) return;
  state[kind].loading = true;
  status(kind, "Loading the model…", 0);
  worker.postMessage({ type: "load", kind, device: DEVICE });
}
$("tab-complete").onclick = () => openTab("complete");
$("tab-chat").onclick = () => openTab("chat");

// ---- settings: show each slider's value ----------------------------------------------------
for (const id of ["c-n", "c-t", "c-k", "h-n", "h-t"]) {
  const input = $(id), out = $(`${id}-out`);
  input.oninput = () => { out.textContent = input.value; };
}

// ---- status line ----------------------------------------------------------------------------
function status(kind, text, progress = null, error = false) {
  const el = $(kind === "complete" ? "c-status" : "h-status");
  el.className = "status" + (error ? " error" : "");
  el.textContent = text;
  if (progress !== null) {
    const bar = document.createElement("progress");
    bar.max = 100;
    bar.value = progress;
    el.append(bar);
  }
}

function setBusy(kind, busy) {
  state[kind].busy = busy;
  const [go, stop] = kind === "complete" ? ["c-go", "c-stop"] : ["h-go", "h-stop"];
  $(go).disabled = busy;
  $(stop).disabled = !busy;
}

// ---- Continue a text ------------------------------------------------------------------------
function chips(container, items, onPick) {
  for (const text of items) {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = text;
    b.onclick = () => onPick(text);
    $(container).append(b);
  }
}
chips("prompt-examples", SAMPLE_PROMPTS, (t) => { $("prompt").value = t; complete(); });

function complete() {
  if (state.complete.busy) return;
  promptShown = $("prompt").value;
  renderCompletion("");
  state.complete.text = "";
  setBusy("complete", true);
  status("complete", state.complete.ready ? "Generating…" : "Loading the model…", state.complete.ready ? null : 0);
  worker.postMessage({
    type: "generate", kind: "complete", prompt: promptShown,
    maxNewTokens: +$("c-n").value, temperature: +$("c-t").value, topK: +$("c-k").value || null,
    topP: null, repetitionPenalty: 1.1,
  });
}
function renderCompletion(text) {
  const out = $("c-out");
  out.replaceChildren();
  const p = document.createElement("span");
  p.className = "prompt";
  p.textContent = promptShown;
  out.append(p, document.createTextNode(text));
}
$("c-go").onclick = complete;
$("prompt").onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) complete(); };
$("c-stop").onclick = () => stop("complete");

// ---- Chat -----------------------------------------------------------------------------------
chips("question-examples", SAMPLE_QUESTIONS, (t) => { $("message").value = t; send(); });

function renderChat(pending = null) {
  const box = $("messages");
  box.replaceChildren();
  const all = pending === null ? history : [...history, { role: "assistant", content: pending }];
  if (!all.length) {
    const e = document.createElement("span");
    e.className = "empty";
    e.textContent = "Ask something, or pick an example below.";
    box.append(e);
  }
  for (const m of all) {
    const d = document.createElement("div");
    d.className = `msg ${m.role}`;
    d.textContent = m.content || "…";
    box.append(d);
  }
  box.scrollTop = box.scrollHeight;
}

function send() {
  const text = $("message").value.trim();
  if (!text || state.chat.busy) return;
  $("message").value = "";
  history.push({ role: "user", content: text });
  renderChat("");
  state.chat.text = "";
  setBusy("chat", true);
  status("chat", state.chat.ready ? "Generating…" : "Loading the model…", state.chat.ready ? null : 0);
  worker.postMessage({
    type: "generate", kind: "chat",
    messages: [{ role: "system", content: $("h-system").value }, ...history],
    maxNewTokens: +$("h-n").value, temperature: +$("h-t").value, topK: null, topP: 0.9, repetitionPenalty: 1.1,
  });
}
$("h-go").onclick = send;
$("message").onkeydown = (e) => { if (e.key === "Enter") send(); };
$("h-stop").onclick = () => stop("chat");
$("h-reset").onclick = () => { if (!state.chat.busy) { history.length = 0; renderChat(); status("chat", ""); } };

// ---- Stop -----------------------------------------------------------------------------------
// The worker only reads messages between generations, so Stop ends it and starts a new one.
// The text so far is kept, and the models reload from the browser's cache.
function stop(kind) {
  if (!state[kind].busy) return;
  worker.terminate();
  for (const k of ["complete", "chat"]) Object.assign(state[k], { ready: false, loading: false });
  worker = startWorker();
  finish(kind, state[kind].text, "");
  load(kind);
  status(kind, "Stopped. Reloading the model from the browser's cache…", 0);
}

function finish(kind, text, message) {
  if (kind === "chat") {
    history.push({ role: "assistant", content: text });
    renderChat();
  }
  setBusy(kind, false);
  status(kind, message);
}

// ---- messages from the worker ---------------------------------------------------------------
const MB = (b) => `${(b / 1e6).toFixed(0)} MB`;
function startWorker() {
  const w = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  w.onmessage = ({ data }) => {
    const { type, kind } = data;
    if (type === "progress") {
      status(kind, `Downloading the model: ${MB(data.loaded)} / ${MB(data.total)}`, data.progress);
    } else if (type === "ready") {
      Object.assign(state[kind], { ready: true, loading: false, device: data.device });
      if (!state[kind].busy) status(kind, `Ready (${deviceName(data.device)}).`);
      else status(kind, "Generating…");
    } else if (type === "token") {
      state[kind].text = data.text;
      if (kind === "complete") renderCompletion(data.text);
      else renderChat(data.text);
    } else if (type === "done") {
      const speed = data.seconds > 0 ? (data.tokens / data.seconds).toFixed(1) : "–";
      finish(kind, data.text,
        `${data.tokens} tokens in ${data.seconds.toFixed(1)} s (${speed} tokens/s, ${deviceName(state[kind].device)}).`);
    } else if (type === "error") {
      state[kind].loading = false;
      if (state[kind].busy) setBusy(kind, false);
      status(kind, `Error: ${data.message}`, null, true);
    }
  };
  return w;
}
const deviceName = (d) => (d === "webgpu" ? "on the GPU, WebGPU" : "on the CPU, WebAssembly");

// Only the tabs that have a model (models.json, written by `python -m tdllm.use.publish space`).
const models = await (await fetch("./models.json")).json();
for (const k of ["complete", "chat"]) {
  if (!models[k]) $(`tab-${k}`).hidden = true;
  else {
    $(`${k}-link`).href = `https://huggingface.co/${models[k]}`;
    $(`${k}-link`).firstChild.textContent = models[k];
  }
}
openTab(models.complete ? "complete" : "chat");

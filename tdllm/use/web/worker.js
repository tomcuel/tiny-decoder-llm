// Runs the models in the browser (transformers.js + ONNX Runtime Web), off the page's main thread.
// Same generation as tdllm/use/generate.py: repetition penalty on the generated tokens only, then
// temperature, top-k, top-p, and a draw; a character split across two tokens is held back.
import {
  AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, Tensor, TextStreamer,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

// {"complete": repo, "chat": repo}, written by `python -m tdllm.use.publish space`
// Not awaited here: a message sent while a module worker is still starting would be lost.
const MODELS = fetch(new URL("./models.json", import.meta.url)).then((r) => r.json());
const DTYPE = "fp32";              // onnx/model.onnx: fp16 weights, fp32 computation (see tdllm/use/publish.py)
const EOS = 0, IM_END = 2;         // <|endoftext|>, <|im_end|> in SmolLM2's tokenizer

const loaded = {};                 // kind -> Promise<{model, tokenizer, contextLen}>
let device = null;

// WebAssembly (CPU) by default: for models this small it is several times faster than WebGPU, whose
// per-step overhead dominates (measured: 31 vs 4–6 tokens/s for the chat model). ?device=webgpu to compare.
async function pickDevice(wanted) {
  return wanted === "webgpu" && navigator.gpu ? "webgpu" : "wasm";
}

function load(kind, wanted) {
  loaded[kind] ??= (async () => {
    device ??= await pickDevice(wanted);
    const id = (await MODELS)[kind];
    const progress = (p) => {
      if (p.status === "progress_total") self.postMessage({ type: "progress", kind, progress: p.progress, loaded: p.loaded, total: p.total });
    };
    const tokenizer = await AutoTokenizer.from_pretrained(id);
    const model = await AutoModelForCausalLM.from_pretrained(id, { dtype: DTYPE, device, progress_callback: progress });
    const info = { kind, id, device, contextLen: model.config.max_position_embeddings };
    self.postMessage({ type: "ready", ...info });
    return { model, tokenizer, contextLen: info.contextLen };
  })();
  return loaded[kind];
}

// ---------------------------------------------------------------------------------------------
// Sampling, as tdllm's sample_next. transformers.js then takes the only token left (greedy).
// ---------------------------------------------------------------------------------------------
class TdllmSampler extends LogitsProcessor {
  constructor({ promptLength, temperature, topK, topP, repetitionPenalty }) {
    super();
    Object.assign(this, { promptLength, temperature, topK, topP, repetitionPenalty });
  }

  _call(inputIds, logits) {
    for (let b = 0; b < inputIds.length; ++b) {
      const x = /** @type {Float32Array} */ (logits[b].data);
      const generated = new Set(inputIds[b].slice(this.promptLength).map(Number));
      if (this.repetitionPenalty !== 1) {
        for (const t of generated) x[t] = x[t] > 0 ? x[t] / this.repetitionPenalty : x[t] * this.repetitionPenalty;
      }
      const choice = this.temperature === 0 ? argmax(x) : this.draw(x);
      x.fill(-Infinity);
      x[choice] = 0;
    }
    return logits;
  }

  draw(x) {
    let order = Array.from(x.keys()).sort((a, b) => x[b] - x[a]);       // most likely first
    if (this.topK) order = order.slice(0, this.topK);
    const scaled = order.map((t) => x[t] / this.temperature);
    const max = scaled[0];
    let probs = scaled.map((v) => Math.exp(v - max));
    let sum = probs.reduce((a, b) => a + b, 0);
    probs = probs.map((p) => p / sum);
    if (this.topP && this.topP < 1) {                 // nucleus: smallest set with probability ≥ p
      let cum = 0, keep = 0;
      while (keep < probs.length && cum <= this.topP) cum += probs[keep++];
      order = order.slice(0, keep);
      probs = probs.slice(0, keep);
      sum = probs.reduce((a, b) => a + b, 0);
      probs = probs.map((p) => p / sum);
    }
    let r = Math.random();
    for (let i = 0; i < probs.length; ++i) {
      r -= probs[i];
      if (r <= 0) return order[i];
    }
    return order[order.length - 1];
  }
}

function argmax(x) {
  let best = 0;
  for (let i = 1; i < x.length; ++i) if (x[i] > x[best]) best = i;
  return best;
}

// The ChatML prompt exactly as tdllm/use/chat.py builds it: each piece encoded on its own.
function chatml(tokenizer, messages) {
  const enc = (text) => tokenizer.encode(text, { add_special_tokens: false });
  const ids = [];
  for (const m of messages) ids.push(...enc(`<|im_start|>${m.role}\n`), ...enc(m.content), IM_END, ...enc("\n"));
  ids.push(...enc("<|im_start|>assistant\n"));
  return ids;
}

async function generate({ kind, prompt, messages, maxNewTokens, temperature, topK, topP, repetitionPenalty }) {
  const { model, tokenizer, contextLen } = await load(kind);
  let ids = kind === "chat" ? chatml(tokenizer, messages) : tokenizer.encode(prompt, { add_special_tokens: false });
  maxNewTokens = Math.min(maxNewTokens, contextLen - 1);
  ids = ids.slice(-(contextLen - maxNewTokens));                       // keep the end of a long conversation

  const generated = [];
  let text = "";
  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    callback_function: () => {},
    token_callback_function: (tokens) => {
      const t = Number(tokens[0]);
      if (t === EOS || t === IM_END) return;
      generated.push(t);
      const decoded = tokenizer.decode(generated, { skip_special_tokens: false });
      if (!decoded.endsWith("\uFFFD")) {                               // a character split across tokens
        text = decoded;
        self.postMessage({ type: "token", kind, text });
      }
    },
  });

  const start = performance.now();
  await model.generate({
    inputs: new Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
    attention_mask: new Tensor("int64", new BigInt64Array(ids.length).fill(1n), [1, ids.length]),
    max_new_tokens: maxNewTokens,
    do_sample: false,
    repetition_penalty: 1.0,
    eos_token_id: kind === "chat" ? [EOS, IM_END] : [EOS],
    logits_processor: [new TdllmSampler({ promptLength: ids.length, temperature, topK, topP, repetitionPenalty })],
    streamer,
  });
  const seconds = (performance.now() - start) / 1000;
  self.postMessage({ type: "done", kind, text, tokens: generated.length, seconds });
}

self.addEventListener("message", async ({ data }) => {
  try {
    if (data.type === "load") await load(data.kind, data.device);
    else if (data.type === "generate") await generate(data);
  } catch (err) {
    self.postMessage({ type: "error", kind: data.kind, message: String(err?.message ?? err) });
  }
});

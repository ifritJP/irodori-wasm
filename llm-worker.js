// LLM (LFM3 / llama.cpp) Web Worker — lfm3-wasm の web/worker.js を取り込んだもの
// - engine-llm.js が lfm_web.js + llm-worker.js を 1 つの Blob URL に結合して起動する（TTS と同じ方式）。
//   Emscripten の pthread Worker は self.location (= その Blob) で起動されるので、ネスト Worker も
//   ネットワーク取得なしで動く（URL 指定のネスト Worker を起動できない環境への対策）。
//   name="em-pthread" のときは結合済みの lfm_web.js が自動で pthread として起動する。
// - 重みは OPFS に保存し、WORKERFS で File をマウントして llama.cpp に直接読ませる
//   （JS 側でのバッファ複製や MEMFS への二重保持をしない）。

if (self.name === "em-pthread") {
  if (typeof createLfmModule === "undefined" && typeof createLfmGpuModule === "undefined") {
    importScripts((typeof BASE_URL !== "undefined" ? BASE_URL : new URL(".", self.location.href).href) + "wasm/lfm_web.js");
  }
} else {

const BASE = typeof BASE_URL !== "undefined" ? BASE_URL : new URL(".", self.location.href).href;
const MOUNT = "/models";
const IS_GPU_BUILD = typeof createLfmGpuModule !== "undefined";

let Module = null;
let api = null;
let loaded = false;
let gpuDeviceLost = false;
let stopRequested = false;
let generating = false;
let activeDownloadAbort = null;

const post = (type, payload = {}) => self.postMessage({ type, ...payload });
const log = (message) => post("log", { message });

async function ensureModule() {
  if (Module) return Module;
  log(`WASM モジュールを読み込み中... (${IS_GPU_BUILD ? "WebGPU+JSPI" : "CPU"})`);
  if (!IS_GPU_BUILD && typeof createLfmModule === "undefined") importScripts(BASE + "wasm/lfm_web.js");
  const factory = IS_GPU_BUILD ? createLfmGpuModule : createLfmModule;
  try {
    Module = await factory({
      locateFile: (p) => BASE + "wasm/" + p,
      print: (t) => log("[stdout] " + t),
      printErr: (t) => {
        if (IS_GPU_BUILD && /Device lost/i.test(String(t || ""))) gpuDeviceLost = true;
        log("[stderr] " + t);
      },
    });
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    if (e instanceof WebAssembly.CompileError || /relaxed|simd|opcode/i.test(raw)) {
      throw new Error(`このブラウザは WebAssembly SIMD / Relaxed SIMD に対応していません。(${raw})`);
    }
    throw e;
  }
  const asyncOpt = IS_GPU_BUILD ? { async: true } : undefined;
  api = {
    init: Module.cwrap("w_init", "number", ["string", "number", "number"], asyncOpt),
    destroy: Module.cwrap("w_destroy", null, [], asyncOpt),
    setSampling: Module.cwrap("w_set_sampling", null, ["number", "number", "number", "number", "number"]),
    setThreads: Module.cwrap("w_set_threads", null, ["number"]),
    start: Module.cwrap("w_start", "number", ["string"], asyncOpt),
    prefillBegin: Module._w_prefill_begin ? Module.cwrap("w_prefill_begin", "number", ["string"], asyncOpt) : null,
    prefillReused: Module._w_prefill_reused ? Module.cwrap("w_prefill_reused", "number", []) : null,
    prefillStep: Module._w_prefill_step ? Module.cwrap("w_prefill_step", "number", [], asyncOpt) : null,
    prefillAbort: Module._w_prefill_abort ? Module.cwrap("w_prefill_abort", null, [], asyncOpt) : null,
    next: Module.cwrap("w_next", "number", [], asyncOpt),
    stats: Module.cwrap("w_stats", "number", []),
    lastError: Module.cwrap("w_last_error", "number", []),
  };
  Module.FS.mkdir(MOUNT);
  log(`WASM モジュール準備完了 (${IS_GPU_BUILD ? "WebGPU" : "CPU"})`);
  return Module;
}

const lastError = () => Module.UTF8ToString(api.lastError());

// ---------- OPFS ----------
async function opfsStatus(opfsKey) {
  try {
    const root = await navigator.storage.getDirectory();
    const fh = await root.getFileHandle(opfsKey);
    const f = await fh.getFile();
    return { opfsKey, supported: true, cached: f.size > 0, size: f.size };
  } catch (e) {
    return { opfsKey, supported: !!(navigator.storage && navigator.storage.getDirectory), cached: false, size: 0 };
  }
}

async function downloadToOpfs({ url, opfsKey, knownBytes }) {
  const controller = new AbortController();
  activeDownloadAbort = controller;
  const root = await navigator.storage.getDirectory();
  const fh = await root.getFileHandle(opfsKey, { create: true });
  const h = await fh.createSyncAccessHandle();
  const t0 = performance.now();
  try {
    h.truncate(0);
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok) throw new Error(`GET ${url} failed: ${res.status}`);
    const total = Number(res.headers.get("content-length")) || knownBytes || 0;
    log(`ダウンロード開始: ${opfsKey} (${(total / 2 ** 20).toFixed(0)} MiB)`);
    const reader = res.body.getReader();
    let off = 0, last = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      h.write(value, { at: off });
      off += value.byteLength;
      if (off - last >= 8 * 2 ** 20) {
        last = off;
        post("progress", { phase: "OPFS へダウンロード中", loaded: off, total, abortable: true });
      }
    }
    if (total && off !== total) throw new Error(`ダウンロード不完全: ${off} / ${total}`);
    h.flush();
    log(`保存完了: ${opfsKey} (${((performance.now() - t0) / 1000).toFixed(1)} 秒)`);
  } catch (e) {
    h.truncate(0);
    throw e;
  } finally {
    h.close();
    activeDownloadAbort = null;
  }
}

// ---------- モデル読み込み ----------
async function loadFromFile(file, { threads, nCtx }) {
  await ensureModule();
  if (loaded) {
    await api.destroy();
    loaded = false;
  }
  try { Module.FS.unmount(MOUNT); } catch {}
  Module.WORKERFS.reader = null;
  Module.FS.mount(Module.WORKERFS, { blobs: [{ name: "model.gguf", data: file }] }, MOUNT);
  post("progress", { phase: `モデルをメモリへ展開中 (${IS_GPU_BUILD ? "WebGPU" : "CPU"})`, loaded: 0, total: 0 });
  gpuDeviceLost = false;
  const t0 = performance.now();
  const rc = await api.init(`${MOUNT}/model.gguf`, threads, nCtx);
  if (rc !== 0) throw new Error("モデル初期化に失敗: " + lastError());
  if (IS_GPU_BUILD && gpuDeviceLost) throw new Error("WebGPU Device lost が初期化中に発生しました");
  loaded = true;
  const sec = (performance.now() - t0) / 1000;
  log(`モデル読込完了 [${IS_GPU_BUILD ? "WebGPU" : "CPU"}] (${sec.toFixed(2)} 秒, ${threads} スレッド, n_ctx=${nCtx})`);
  post("loaded", { seconds: sec, backend: IS_GPU_BUILD ? "webgpu" : "cpu" });
}

async function loadOpfs({ url, opfsKey, knownBytes, threads, nCtx }) {
  if (!navigator.storage || !navigator.storage.getDirectory) throw new Error("このブラウザは OPFS 非対応です");
  let st = await opfsStatus(opfsKey);
  if (!st.cached || (knownBytes && st.size !== knownBytes)) {
    await downloadToOpfs({ url, opfsKey, knownBytes });
    st = await opfsStatus(opfsKey);
    post("opfs_status", st);
  } else {
    log(`OPFS キャッシュを使用: ${opfsKey}`);
  }
  const root = await navigator.storage.getDirectory();
  const file = await (await root.getFileHandle(opfsKey)).getFile();
  await loadFromFile(file, { threads, nCtx });
}

// ---------- 生成 ----------
// 中断は SharedArrayBuffer のフラグで受け取る（stopFlag[0] !== 0 で中断）。
// 以前は stop メッセージを受け取るためにトークンごとに setTimeout(0) で譲っていたが、
// 背景タブ（ピン留めのエンジンタブ）では Firefox がタイマーを最大 1 秒に間引くため、生成が約 1 tok/s まで落ちた。
let stopFlag = null;
const stopped = () => stopRequested || (stopFlag !== null && Atomics.load(stopFlag, 0) !== 0);

async function generate({ prompt, sampling, maxTokens, stopFlag: flag }) {
  stopFlag = flag ? new Int32Array(flag) : null;
  if (!loaded) throw new Error("モデルが読み込まれていません");
  const s = sampling;
  api.setSampling(s.temp, s.topK, s.topP, s.repeatPenalty, s.seed >>> 0);
  generating = true;
  stopRequested = false;
  if (api.prefillBegin && api.prefillStep) {
    const total = await api.prefillBegin(prompt);
    if (total < 0) {
      generating = false;
      throw new Error("プロンプト処理に失敗: " + lastError());
    }
    const reused = api.prefillReused ? api.prefillReused() : 0;
    let pos = reused;
    post("prefill", { done: pos, total, reused });
    while (pos < total) {
      if (stopped()) {
        if (api.prefillAbort) await api.prefillAbort();
        generating = false;
        post("done", { stats: JSON.parse(Module.UTF8ToString(api.stats())), stopped: true });
        return;
      }
      pos = await api.prefillStep();
      if (pos < 0) {
        generating = false;
        throw new Error("プロンプト処理に失敗: " + lastError());
      }
      post("prefill", { done: pos, total, reused });
    }
  } else {
    const n = await api.start(prompt);
    if (n < 0) {
      generating = false;
      throw new Error("プロンプト処理に失敗: " + lastError());
    }
  }
  const pre = JSON.parse(Module.UTF8ToString(api.stats()));
  post("prompt_done", { stats: pre });
  let count = 0;
  let buf = "";
  let lastFlush = performance.now();
  while (!stopped() && count < maxTokens) {
    const p = await api.next();
    if (!p) break;
    buf += Module.UTF8ToString(p);
    count++;
    const now = performance.now();
    if (now - lastFlush > 30) {
      post("token", { text: buf });
      buf = "";
      lastFlush = now;
    }
  }
  if (buf) post("token", { text: buf });
  generating = false;
  post("done", { stats: JSON.parse(Module.UTF8ToString(api.stats())), stopped: stopped() });
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    switch (msg.type) {
      case "opfs_status":
        post("opfs_status", await opfsStatus(msg.opfsKey));
        break;
      case "opfs_clear": {
        const root = await navigator.storage.getDirectory();
        try { await root.removeEntry(msg.opfsKey); } catch {}
        post("opfs_status", await opfsStatus(msg.opfsKey));
        log(`OPFS キャッシュを削除: ${msg.opfsKey}`);
        break;
      }
      case "load_opfs":
        await loadOpfs(msg);
        break;
      case "load_file":
        log(`ローカルファイルから読込: ${msg.file.name}`);
        await loadFromFile(msg.file, msg);
        break;
      case "generate":
        await generate(msg);
        break;
      case "stop":
        stopRequested = true;
        break;
      case "abort_download":
        if (activeDownloadAbort) activeDownloadAbort.abort();
        break;
      case "set_threads":
        if (loaded) api.setThreads(msg.threads);
        break;
    }
  } catch (e) {
    generating = false;
    post("error", { message: e && e.name === "AbortError" ? "ダウンロードを中断しました" : (e && e.message ? e.message : String(e)) });
  }
};

post("ready");
}

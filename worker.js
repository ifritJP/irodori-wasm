// irodori-wasm Web Worker
// - app.js が irodori_web.js + worker.js を 1 つの Blob URL に結合して起動するため、
//   name="em-pthread" のネスト Worker もネットワーク通信なしにメモリ内起動する
//   （自己署名 HTTPS 環境でのネスト Worker 証明書エラーを回避）。
// - 複数モデル（MF / Small）の OPFS 個別保存・ロード、およびローカル File からの直接ロードに対応。

if (self.name === "em-pthread") {
  if (typeof createIrodoriModule === "undefined") {
    const base = typeof BASE_URL !== "undefined" ? BASE_URL : new URL(".", self.location.href).href;
    importScripts(base + "wasm/irodori_web.js");
  }
} else {

const BASE = typeof BASE_URL !== "undefined" ? BASE_URL : new URL(".", self.location.href).href;
const CHUNK_BYTES = 16 * 1024 * 1024; // 16 MiB

// 以前の版が OPFS に保存していた、今は使わないモデルファイル。Worker 起動時に自動で削除する。
// irodori-v5-pdd2-q8.gguf: 自作の PDD-2step GGUF（約 1.66 GB、蒸留 decoder なし）。公式 GGUF（irodori-v5-pdd2-official-q8.gguf）に置き換えた
const LEGACY_OPFS_KEYS = ["irodori-v5-pdd2-q8.gguf"];
let legacyCleanup = null;

function cleanupLegacyOpfs() {
  if (!legacyCleanup) {
    legacyCleanup = (async () => {
      if (!navigator.storage || !navigator.storage.getDirectory) return;
      const root = await navigator.storage.getDirectory();
      for (const key of LEGACY_OPFS_KEYS) {
        let size = 0;
        try {
          size = (await (await root.getFileHandle(key)).getFile()).size;
        } catch {
          continue; // 無ければ何もしない
        }
        try {
          await root.removeEntry(key);
          log(`古いモデルファイルをブラウザストレージから削除しました: ${key} (${(size / (1024 * 1024 * 1024)).toFixed(2)} GB)`);
        } catch (e) {
          log(`[WARN] 古いモデルファイルの削除に失敗: ${key}: ${e && e.message ? e.message : e}`);
        }
      }
    })().catch(() => {});
  }
  return legacyCleanup;
}

let Module = null;
let modelLoaded = false;
let activeDownloadAbort = null;
let webgpuCodec = null; // WebGPU codec インスタンス（利用可能時のみ）
let useWebGpuCodec = true; // WebGPU codec オプション（既定 ON、OFF で CPU 強制）
let webgpuCodecDecoder = ""; // webgpuCodec が展開している codec decoder 名
let codecDecoder = "original"; // codec decoder: original / w768-48k / w384-48k（後の 2 つは PDD モデルのみ）

function codecDecoders() {
  if (!Module || !modelLoaded || !Module._irodori_codec_decoders_json) return ["original"];
  try {
    return JSON.parse(Module.UTF8ToString(Module._irodori_codec_decoders_json()));
  } catch {
    return ["original"];
  }
}

// codec decoder を切り替える。モデルに無い名前なら original に戻す。戻り値は実際に使う名前。
function applyCodecDecoder(name) {
  const want = name || "original";
  if (!Module || !modelLoaded || !Module._irodori_set_codec_decoder) {
    codecDecoder = want;
    return codecDecoder;
  }
  const available = codecDecoders();
  const use = available.includes(want) ? want : "original";
  if (use !== want) log(`[codec] このモデルには decoder ${want} が無いため original を使います（蒸留 decoder は PDD モデルのみ）`);
  const rc = Module.ccall("irodori_set_codec_decoder", "number", ["string"], [use]);
  if (rc !== 0) throw new Error("codec decoder 設定失敗: " + Module.UTF8ToString(Module._irodori_last_error()));
  if (use !== codecDecoder) log(`[codec] decoder: ${use}`);
  codecDecoder = use;
  return codecDecoder;
}

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

function log(msg) {
  post("log", { message: msg });
}

async function ensureModule() {
  if (Module) return Module;
  log("WASM モジュールを読み込み中...");
  if (typeof createIrodoriModule === "undefined") {
    importScripts(BASE + "wasm/irodori_web.js");
  }
  try {
    Module = await createIrodoriModule({
      locateFile: (path) => BASE + "wasm/" + path,
      print: (text) => log("[stdout] " + text),
      printErr: (text) => log("[stderr] " + text),
    });
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    if (e instanceof RangeError || /memory|out of memory|WebAssembly\.Memory/i.test(raw)) {
      throw new Error(`WASM 固定メモリ (3600 MiB) の確保に失敗しました。空き RAM が不足しているか、非対応環境（スマホ等）です。(${raw})`);
    }
    if (e instanceof WebAssembly.CompileError || /relaxed|simd|opcode/i.test(raw)) {
      throw new Error(`このブラウザは WebAssembly Relaxed SIMD に対応していません。PC 版の最新 Chrome / Edge / Firefox をご利用ください。(${raw})`);
    }
    throw e;
  }
  const memMiB = Math.round(Module.HEAPU8.buffer.byteLength / (1024 * 1024));
  log(`WASM モジュール準備完了 (固定リニアメモリ: ${memMiB} MiB)`);
  return Module;
}

async function getOpfsStatus(opfsKey) {
  try {
    if (!navigator.storage || !navigator.storage.getDirectory) {
      return { opfsKey, supported: false, cached: false, size: 0 };
    }
    const root = await navigator.storage.getDirectory();
    try {
      const fh = await root.getFileHandle(opfsKey);
      const file = await fh.getFile();
      return { opfsKey, supported: true, cached: file.size > 0, size: file.size };
    } catch {
      return { opfsKey, supported: true, cached: false, size: 0 };
    }
  } catch (e) {
    return { opfsKey, supported: false, cached: false, size: 0, error: String(e) };
  }
}

async function clearOpfsCache(opfsKey) {
  const root = await navigator.storage.getDirectory();
  try {
    await root.removeEntry(opfsKey);
  } catch {
    // ignore if not found
  }
  const st = await getOpfsStatus(opfsKey);
  post("opfs_status", st);
  log(`OPFS キャッシュを削除しました: ${opfsKey}`);
}

async function getRemoteSize(url, knownBytes = 0) {
  try {
    const res = await fetch(url, { method: "HEAD", mode: "cors" });
    if (res.ok) {
      const len = Number(res.headers.get("content-length") || res.headers.get("x-linked-size") || "0");
      if (len > 0) return len;
    }
  } catch (e) {
    if (knownBytes > 0) {
      log(`HEAD サイズ取得に失敗したため既知サイズを使用します (${knownBytes} bytes): ${e}`);
      return knownBytes;
    }
    throw e;
  }
  if (knownBytes > 0) return knownBytes;
  throw new Error(`Content-Length が取得できません: ${url}`);
}

// ブラウザストレージ (OPFS) へダウンロード保存のみ行う（WASM メモリ不使用）
async function handleDownloadOpfs({ modelUrl, opfsKey, knownBytes }) {
  if (!navigator.storage || !navigator.storage.getDirectory) {
    throw new Error("このブラウザは OPFS に対応していません。");
  }
  const t0 = performance.now();
  const controller = new AbortController();
  activeDownloadAbort = controller;
  const totalSize = await getRemoteSize(modelUrl, knownBytes || 0);
  log(`ブラウザストレージ (OPFS) へダウンロード開始: ${opfsKey} (${(totalSize / (1024 * 1024)).toFixed(1)} MiB)`);

  const root = await navigator.storage.getDirectory();
  const fh = await root.getFileHandle(opfsKey, { create: true });
  const syncHandle = await fh.createSyncAccessHandle();
  try {
    syncHandle.truncate(0);
    post("progress", { phase: `OPFS へダウンロード中 (${opfsKey})`, loaded: 0, total: totalSize, abortable: true });
    const res = await fetch(modelUrl, { signal: controller.signal });
    if (!res.ok) throw new Error(`GET ${modelUrl} failed: ${res.status}`);
    const reader = res.body.getReader();
    let offset = 0;
    let lastReport = 0;
    while (true) {
      if (controller.signal.aborted) throw new DOMException("Aborted", "AbortError");
      const { done, value } = await reader.read();
      if (done) break;
      syncHandle.write(value, { at: offset });
      offset += value.byteLength;
      if (offset - lastReport >= 8 * 1024 * 1024 || offset === totalSize) {
        lastReport = offset;
        post("progress", {
          phase: `OPFS へ保存中 (${opfsKey})`,
          loaded: offset,
          total: totalSize,
          abortable: true,
        });
      }
    }
    if (offset !== totalSize) {
      throw new Error(`ダウンロード不完全: ${offset} / ${totalSize} bytes`);
    }
    syncHandle.flush();
    const took = (performance.now() - t0) / 1000;
    log(`OPFS への保存完了: ${opfsKey} (${took.toFixed(2)} 秒)`);
    post("opfs_status", await getOpfsStatus(opfsKey));
    post("opfs_downloaded", { opfsKey, size: totalSize, tookSeconds: took });
  } catch (e) {
    try {
      syncHandle.truncate(0);
    } catch {}
    if (e && e.name === "AbortError") {
      try {
        await root.removeEntry(opfsKey);
      } catch {}
      log(`ダウンロードを中断しました: ${opfsKey}`);
      post("opfs_status", await getOpfsStatus(opfsKey));
      post("download_aborted", { opfsKey });
      return;
    }
    throw e;
  } finally {
    if (activeDownloadAbort === controller) activeDownloadAbort = null;
    syncHandle.close();
  }
}

async function readOpfsToWasm(fh, totalSize, opfsKey) {
  const rawPtr = Module._irodori_alloc(totalSize);
  const ptr = rawPtr >>> 0;
  if (ptr === 0) {
    throw new Error(`irodori_alloc(${totalSize}) に失敗しました（WASM メモリ不足）`);
  }
  const handle = await fh.createSyncAccessHandle();
  try {
    const tmp = new Uint8Array(CHUNK_BYTES);
    let offset = 0;
    while (offset < totalSize) {
      const toRead = Math.min(CHUNK_BYTES, totalSize - offset);
      const view = toRead === CHUNK_BYTES ? tmp : tmp.subarray(0, toRead);
      const n = handle.read(view, { at: offset });
      if (n <= 0) throw new Error(`OPFS 読み込みが途中で終了しました (offset=${offset})`);
      Module.HEAPU8.set(view.subarray(0, n), ptr + offset);
      offset += n;
      post("progress", {
        phase: `OPFS から読込中 (${opfsKey})`,
        loaded: offset,
        total: totalSize,
      });
    }
    return ptr;
  } catch (e) {
    Module._irodori_free(ptr);
    throw e;
  } finally {
    handle.close();
  }
}

async function fetchToOpfsAndWasm(url, totalSize, opfsKey, useOpfs) {
  const controller = new AbortController();
  activeDownloadAbort = controller;
  const rawPtr = Module._irodori_alloc(totalSize);
  const ptr = rawPtr >>> 0;
  if (ptr === 0) {
    if (activeDownloadAbort === controller) activeDownloadAbort = null;
    throw new Error(`irodori_alloc(${totalSize}) に失敗しました（WASM メモリ不足）`);
  }

  let syncHandle = null;
  let root = null;
  if (useOpfs) {
    try {
      root = await navigator.storage.getDirectory();
      const fh = await root.getFileHandle(opfsKey, { create: true });
      syncHandle = await fh.createSyncAccessHandle();
      syncHandle.truncate(0);
    } catch (e) {
      log(`OPFS 書き込みをスキップします（フォールバック）: ${e}`);
      syncHandle = null;
    }
  }

  try {
    post("progress", {
      phase: syncHandle ? `モデル取得中 (OPFS 保存: ${opfsKey})` : "モデル取得中",
      loaded: 0,
      total: totalSize,
      abortable: true,
    });
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok) throw new Error(`GET ${url} failed: ${res.status}`);
    const reader = res.body.getReader();
    let offset = 0;
    let lastReport = 0;
    while (true) {
      if (controller.signal.aborted) throw new DOMException("Aborted", "AbortError");
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.byteLength > totalSize) {
        throw new Error(`モデルサイズが Content-Length (${totalSize}) を超過しました`);
      }
      if (syncHandle) {
        syncHandle.write(value, { at: offset });
      }
      Module.HEAPU8.set(value, ptr + offset);
      offset += value.byteLength;
      if (offset - lastReport >= 8 * 1024 * 1024 || offset === totalSize) {
        lastReport = offset;
        post("progress", {
          phase: syncHandle ? `モデル取得中 (OPFS 保存: ${opfsKey})` : "モデル取得中",
          loaded: offset,
          total: totalSize,
          abortable: true,
        });
      }
    }
    if (offset !== totalSize) {
      throw new Error(`モデル読み込み不完全: ${offset} / ${totalSize} bytes`);
    }
    if (syncHandle) {
      syncHandle.flush();
    }
    return ptr;
  } catch (e) {
    Module._irodori_free(ptr);
    if (syncHandle) {
      try {
        syncHandle.truncate(0);
      } catch {}
    }
    if (e && e.name === "AbortError" && root && opfsKey) {
      try {
        await root.removeEntry(opfsKey);
      } catch {}
    }
    throw e;
  } finally {
    if (activeDownloadAbort === controller) activeDownloadAbort = null;
    if (syncHandle) syncHandle.close();
  }
}

async function readLocalFileToWasm(file) {
  const totalSize = file.size;
  const rawPtr = Module._irodori_alloc(totalSize);
  const ptr = rawPtr >>> 0;
  if (ptr === 0) {
    throw new Error(`irodori_alloc(${totalSize}) に失敗しました（WASM メモリ不足）`);
  }
  try {
    let offset = 0;
    while (offset < totalSize) {
      const end = Math.min(offset + CHUNK_BYTES, totalSize);
      const buf = await file.slice(offset, end).arrayBuffer();
      const u8 = new Uint8Array(buf);
      Module.HEAPU8.set(u8, ptr + offset);
      offset += u8.byteLength;
      post("progress", {
        phase: `ローカルファイル読込中 (${file.name})`,
        loaded: offset,
        total: totalSize,
      });
    }
    return { ptr, size: totalSize };
  } catch (e) {
    Module._irodori_free(ptr);
    throw e;
  }
}

async function loadVoice(voiceUrl, voiceFile) {
  if (!voiceUrl && !voiceFile) {
    const rc = Module.ccall("irodori_load_voice_path", "number", ["string"], [""]);
    if (rc !== 0) {
      throw new Error(Module.UTF8ToString(Module._irodori_last_error()));
    }
    log("話者設定: なし (no_ref)");
    return;
  }

  let data;
  if (voiceFile) {
    data = new Uint8Array(await voiceFile.arrayBuffer());
  } else {
    const res = await fetch(voiceUrl);
    if (!res.ok) throw new Error(`話者ファイル取得失敗: ${res.status}`);
    data = new Uint8Array(await res.arrayBuffer());
  }
  const vpath = "/voice.gguf";
  Module.FS.writeFile(vpath, data);
  const rc = Module.ccall("irodori_load_voice_path", "number", ["string"], [vpath]);
  if (rc !== 0) {
    throw new Error(Module.UTF8ToString(Module._irodori_last_error()));
  }
  log(`話者ファイル読込完了 (${data.byteLength} bytes)`);
}

async function initWebGpuCodecIfEnabled() {
  if (!useWebGpuCodec) {
    if (webgpuCodec) {
      try { webgpuCodec.destroy(); } catch {}
      webgpuCodec = null;
    }
    log("[WebGPU] オプション OFF のため CPU WASM codec を使用します");
    return false;
  }
  // decoder が変わったら、その decoder の重みで WebGPU codec を作り直す
  if (webgpuCodec && webgpuCodecDecoder !== codecDecoder) {
    try { webgpuCodec.destroy(); } catch {}
    webgpuCodec = null;
  }
  if (webgpuCodec) return true;
  if (!Module || !modelLoaded) return false;
  if (typeof globalThis.IrodoriWebGpuCodec === "undefined" || !Module._irodori_codec_meta_json) return false;
  try {
    const metaJson = Module.UTF8ToString(Module._irodori_codec_meta_json());
    if (metaJson) {
      const meta = JSON.parse(metaJson);
      webgpuCodec = await globalThis.IrodoriWebGpuCodec.create(Module.HEAPU8, meta, log);
      webgpuCodecDecoder = meta.decoder || "original";
    }
  } catch (ge) {
    log("[WebGPU][WARN] codec 初期化失敗のため CPU WASM codec を使用します: " + (ge && ge.message ? ge.message : ge));
    webgpuCodec = null;
  }
  return !!webgpuCodec;
}

async function handleInit({ sourceMode, modelUrl, opfsKey, knownBytes, localModelFile, voiceUrl, localVoiceFile, precision, threads, useWebGpu, codecDecoder: decoder }) {
  const tTotal0 = performance.now();
  if (typeof useWebGpu === "boolean") useWebGpuCodec = useWebGpu;
  if (typeof decoder === "string" && decoder) codecDecoder = decoder;
  await ensureModule();

  if (webgpuCodec) {
    try { webgpuCodec.destroy(); } catch {}
    webgpuCodec = null;
  }
  if (modelLoaded) {
    Module._irodori_destroy();
    modelLoaded = false;
  }

  let ptr = 0;
  let totalSize = 0;
  let sourceLabel = "";

  const tRead0 = performance.now();
  if (sourceMode === "local") {
    if (!localModelFile) throw new Error("ローカルの .gguf ファイルを選択してください。");
    sourceLabel = `ローカルファイル (${localModelFile.name})`;
    const res = await readLocalFileToWasm(localModelFile);
    ptr = res.ptr;
    totalSize = res.size;
  } else {
    const opfs = await getOpfsStatus(opfsKey);
    const opfsSizeOk = !knownBytes || opfs.size === knownBytes;
    if (opfs.supported && opfs.cached && !opfsSizeOk) {
      log(`OPFS キャッシュが不完全なサイズです (${opfs.size} / ${knownBytes} bytes): ${opfsKey} — 削除してやり直します`);
      try {
        const root = await navigator.storage.getDirectory();
        await root.removeEntry(opfsKey);
      } catch {}
    }
    if (opfs.supported && opfs.cached && opfsSizeOk) {
      // OPFS に保存済みならネットワーク通信なしで直接ロード（オフラインでも動作）
      totalSize = opfs.size;
      sourceLabel = `ブラウザストレージ OPFS (${opfsKey})`;
      log(`OPFS キャッシュヒット: ${opfsKey} (${(totalSize / (1024 * 1024)).toFixed(1)} MiB)`);
      const root = await navigator.storage.getDirectory();
      const fh = await root.getFileHandle(opfsKey);
      ptr = await readOpfsToWasm(fh, totalSize, opfsKey);
    } else if (sourceMode === "opfs_only") {
      throw new Error(`ブラウザストレージ (OPFS) に ${opfsKey} が保存されていません。先にダウンロード保存してください。`);
    } else {
      totalSize = await getRemoteSize(modelUrl, knownBytes || 0);
      sourceLabel = `サーバー取得 + OPFS 保存 (${opfsKey})`;
      log(`サーバーからモデルを取得します: ${opfsKey} (${(totalSize / (1024 * 1024)).toFixed(1)} MiB)...`);
      try {
        ptr = await fetchToOpfsAndWasm(modelUrl, totalSize, opfsKey, true);
      } catch (e) {
        if (e && e.name === "AbortError") {
          log(`ダウンロードを中断しました: ${opfsKey}`);
          post("opfs_status", await getOpfsStatus(opfsKey));
          post("download_aborted", { opfsKey });
          return;
        }
        throw e;
      }
    }
  }
  const ioSec = (performance.now() - tRead0) / 1000;
  log(`モデル読込完了 [${sourceLabel}]: ${ioSec.toFixed(2)} 秒`);

  post("progress", { phase: "重み展開・モデル初期化中...", loaded: totalSize, total: totalSize });
  const rc = Module.ccall(
    "irodori_init",
    "number",
    ["number", "number", "string", "number"],
    [ptr, totalSize, precision, threads]
  );
  if (rc !== 0) {
    const err = Module.UTF8ToString(Module._irodori_last_error());
    throw new Error("モデル初期化失敗: " + err);
  }
  modelLoaded = true;
  applyCodecDecoder(codecDecoder);

  // WebGPU オプション ON かつ利用可能な環境（Chrome / Vivaldi 等）では codec 重みを GPU へ展開する
  await initWebGpuCodecIfEnabled();

  await loadVoice(voiceUrl, localVoiceFile);

  const initSec = Module._irodori_load_seconds();
  const totalSec = (performance.now() - tTotal0) / 1000;
  const kernelInfo = Module.UTF8ToString(Module._irodori_kernel_info());
  const hasCaption = Module._irodori_has_caption() === 1;
  const isMeanflow = Module._irodori_is_meanflow() === 1;
  const isPdd = Module._irodori_is_pdd() === 1;
  const defaultSteps = Module._irodori_default_steps();
  if (opfsKey) {
    post("opfs_status", await getOpfsStatus(opfsKey));
  }
  post("ready", {
    source: sourceLabel,
    ioSeconds: ioSec,
    initSeconds: initSec,
    totalSeconds: totalSec,
    kernelInfo,
    hasCaption,
    isMeanflow,
    isPdd,
    defaultSteps,
    codecDecoders: codecDecoders(),
    codecDecoder,
    wasmMemoryMiB: Math.round(Module.HEAPU8.buffer.byteLength / (1024 * 1024)),
  });
}

async function handleSynthesize({ text, style, voiceCaption, seed, steps, threads, exportVoice, codecDecoder: decoder }) {
  if (!Module || !modelLoaded) {
    throw new Error("モデルが初期化されていません。先にモデルを読み込んでください。");
  }
  if (typeof decoder === "string" && decoder && decoder !== codecDecoder) {
    applyCodecDecoder(decoder);
    if (useWebGpuCodec) await initWebGpuCodecIfEnabled();
  }
  if (threads > 0 && Module._irodori_set_threads) {
    Module._irodori_set_threads(threads | 0);
  }
  const vdInfo = voiceCaption ? `, voice_design="${voiceCaption.slice(0, 24)}"` : "";
  const stepInfo = steps > 0 ? `, steps=${steps}` : "";
  const thrInfo = threads > 0 ? `, threads=${threads}` : "";
  const decInfo = codecDecoder !== "original" ? `, codec_decoder=${codecDecoder}` : "";
  log(`合成開始: "${text.slice(0, 40)}${text.length > 40 ? "..." : ""}" (seed=${seed}${stepInfo}${thrInfo}${vdInfo}${decInfo})`);
  const sr = Module._irodori_sample_rate();
  let pcm = null;
  let stats = null;

  if (useWebGpuCodec && webgpuCodec && Module._irodori_synthesize_latent) {
    const tAll0 = performance.now();
    const rc = Module.ccall(
      "irodori_synthesize_latent",
      "number",
      ["string", "string", "string", "number", "number"],
      [text, style || "", voiceCaption || "", seed >>> 0, steps | 0]
    );
    if (rc !== 0) {
      const err = Module.UTF8ToString(Module._irodori_last_error());
      throw new Error("合成失敗: " + err);
    }
    stats = JSON.parse(Module.UTF8ToString(Module._irodori_result_stats_json()));
    const lPtr = Module._irodori_decode_latent_ptr() >>> 0;
    const lLen = Module._irodori_decode_latent_length();
    const targetSamples = Module._irodori_target_samples();
    const latent = new Float32Array(lLen);
    if (lPtr !== 0 && lLen > 0) {
      latent.set(Module.HEAPF32.subarray(lPtr >>> 2, (lPtr >>> 2) + lLen));
    }
    try {
      const tCodec0 = performance.now();
      pcm = await webgpuCodec.decode(latent, targetSamples);
      const codecSec = (performance.now() - tCodec0) / 1000;
      const totalSec = (performance.now() - tAll0) / 1000;
      stats.codec = Number(codecSec.toFixed(3));
      stats.took = Number(totalSec.toFixed(3));
      stats.rtfx = totalSec > 0 ? Number((stats.audio / totalSec).toFixed(3)) : 0;
      stats.codecBackend = webgpuCodec.useF16 ? "webgpu-f16" : "webgpu-f32";
      stats.codec_decoder = codecDecoder;
      log(
        `[WebGPU] synth done: audio=${stats.audio.toFixed(2)}s, took=${totalSec.toFixed(2)}s, rtfx=${stats.rtfx.toFixed(2)} (text=${stats.text}s, sampling=${stats.sampling}s, codec=${codecSec.toFixed(3)}s [${stats.codecBackend}])`
      );
    } catch (ge) {
      log("[WebGPU][WARN] デコード失敗、CPU codec へフォールバックします: " + (ge && ge.message ? ge.message : ge));
      try { webgpuCodec.destroy(); } catch {}
      webgpuCodec = null;
      const tCpu0 = performance.now();
      const crc = Module._irodori_decode_cpu();
      if (crc !== 0) throw new Error("CPU codec フォールバック失敗: " + Module.UTF8ToString(Module._irodori_last_error()));
      const codecSec = (performance.now() - tCpu0) / 1000;
      const totalSec = (performance.now() - tAll0) / 1000;
      const rawPtr = Module._irodori_result_samples() >>> 0;
      const len = Module._irodori_result_length();
      pcm = new Float32Array(len);
      if (rawPtr !== 0 && len > 0) pcm.set(Module.HEAPF32.subarray(rawPtr >>> 2, (rawPtr >>> 2) + len));
      stats.codec = Number(codecSec.toFixed(3));
      stats.took = Number(totalSec.toFixed(3));
      stats.rtfx = totalSec > 0 ? Number((stats.audio / totalSec).toFixed(3)) : 0;
      stats.codecBackend = "cpu-fallback";
      stats.codec_decoder = codecDecoder;
    }
  } else {
    const rc = Module.ccall(
      "irodori_synthesize",
      "number",
      ["string", "string", "string", "number", "number"],
      [text, style || "", voiceCaption || "", seed >>> 0, steps | 0]
    );
    if (rc !== 0) {
      const err = Module.UTF8ToString(Module._irodori_last_error());
      throw new Error("合成失敗: " + err);
    }
    const rawPtr = Module._irodori_result_samples();
    const ptr = rawPtr >>> 0;
    const len = Module._irodori_result_length();
    stats = JSON.parse(Module.UTF8ToString(Module._irodori_result_stats_json()));
    stats.codecBackend = "cpu";
    pcm = new Float32Array(len);
    if (ptr !== 0 && len > 0) {
      pcm.set(Module.HEAPF32.subarray(ptr >>> 2, (ptr >>> 2) + len));
    }
  }

  let voiceBytes = null;
  if (exportVoice || (voiceCaption && voiceCaption.trim().length > 0)) {
    const vdPath = "/vd_last.voice.gguf";
    const erc = Module.ccall("irodori_export_last_voice", "number", ["string"], [vdPath]);
    if (erc === 0) {
      const rawV = Module.FS.readFile(vdPath);
      voiceBytes = new Uint8Array(rawV.byteLength);
      voiceBytes.set(rawV);
      try {
        Module.FS.unlink(vdPath);
      } catch {}
      log(`Voice Design 特徴量を抽出しました (${(voiceBytes.byteLength / 1024).toFixed(1)} KiB)`);
    } else {
      log("[WARN] Voice Design 特徴量の抽出に失敗: " + Module.UTF8ToString(Module._irodori_last_error()));
    }
  }

  const transfer = [pcm.buffer];
  if (voiceBytes) transfer.push(voiceBytes.buffer);
  self.postMessage(
    {
      type: "result",
      pcm,
      sampleRate: sr,
      stats,
      voiceBytes,
      voiceDesignMeta: voiceBytes
        ? { voiceCaption: voiceCaption.trim(), style: style || "", seed: seed >>> 0, steps: steps | 0, audio: stats.audio }
        : null,
    },
    transfer
  );
}

async function getVdHistoryDir() {
  if (!navigator.storage || !navigator.storage.getDirectory) return null;
  const root = await navigator.storage.getDirectory();
  return await root.getDirectoryHandle("vd_history", { create: true });
}

async function readVdIndex(dir) {
  try {
    const fh = await dir.getFileHandle("index.json");
    const file = await fh.getFile();
    const text = await file.text();
    const parsed = JSON.parse(text);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

async function writeVdIndex(dir, list) {
  const fh = await dir.getFileHandle("index.json", { create: true });
  const handle = await fh.createSyncAccessHandle();
  try {
    const bytes = new TextEncoder().encode(JSON.stringify(list));
    handle.truncate(0);
    handle.write(bytes, { at: 0 });
    handle.flush();
  } finally {
    handle.close();
  }
}

async function handleVdHistoryList() {
  const dir = await getVdHistoryDir();
  if (!dir) {
    post("vd_history_list", { items: [] });
    return;
  }
  const items = await readVdIndex(dir);
  post("vd_history_list", { items });
}

async function handleVdHistorySave({ item, voiceBytes }) {
  const dir = await getVdHistoryDir();
  if (!dir) return;
  const fh = await dir.getFileHandle(`${item.id}.voice.gguf`, { create: true });
  const handle = await fh.createSyncAccessHandle();
  try {
    handle.truncate(0);
    handle.write(voiceBytes, { at: 0 });
    handle.flush();
  } finally {
    handle.close();
  }
  const items = await readVdIndex(dir);
  items.unshift(item);
  await writeVdIndex(dir, items.slice(0, 50));
  post("vd_history_list", { items: items.slice(0, 50) });
}

async function handleVdHistoryDelete({ id }) {
  const dir = await getVdHistoryDir();
  if (!dir) return;
  try {
    await dir.removeEntry(`${id}.voice.gguf`);
  } catch {}
  const items = (await readVdIndex(dir)).filter((x) => x.id !== id);
  await writeVdIndex(dir, items);
  post("vd_history_list", { items });
  log(`Voice Design 履歴を削除しました: ${id}`);
}

async function readVdVoiceBytes(id) {
  const dir = await getVdHistoryDir();
  if (!dir) throw new Error("OPFS が利用できないため履歴ファイルを読み込めません");
  const fh = await dir.getFileHandle(`${id}.voice.gguf`);
  const file = await fh.getFile();
  return new Uint8Array(await file.arrayBuffer());
}

async function handleVdHistoryApply({ id, label, voiceBytes }) {
  if (!Module || !modelLoaded) {
    throw new Error("モデルが初期化されていません。先にモデルを読み込んでください。");
  }
  const data = voiceBytes ? voiceBytes : await readVdVoiceBytes(id);
  const vpath = "/voice.gguf";
  Module.FS.writeFile(vpath, data);
  const rc = Module.ccall("irodori_load_voice_path", "number", ["string"], [vpath]);
  if (rc !== 0) {
    throw new Error(Module.UTF8ToString(Module._irodori_last_error()));
  }
  log(`Voice Design 履歴の特徴量を話者として適用しました: ${label} (${data.byteLength} bytes)`);
  post("vd_history_applied", { id, label, size: data.byteLength });
}

async function handleMakeVoice({ wavBytes, fileName, normalizeLufs }) {
  if (!Module || !modelLoaded) {
    throw new Error("モデルが初期化されていません。先にモデルを読み込んでください。");
  }
  const t0 = performance.now();
  const inPath = "/ref_input.wav";
  const outPath = "/created.voice.gguf";
  log(`参照音声から .voice.gguf を作成中... (${wavBytes.byteLength} bytes, lufs=${normalizeLufs ? "ON" : "OFF"})`);
  Module.FS.writeFile(inPath, wavBytes);
  try {
    const rc = Module.ccall(
      "irodori_make_voice_from_wav",
      "number",
      ["string", "string", "number"],
      [inPath, outPath, normalizeLufs ? 1 : 0]
    );
    if (rc !== 0) {
      const err = Module.UTF8ToString(Module._irodori_last_error());
      throw new Error("参照用 .voice.gguf 作成失敗: " + err);
    }
    const rawVoice = Module.FS.readFile(outPath);
    const voiceBytes = new Uint8Array(rawVoice.byteLength);
    voiceBytes.set(rawVoice);
    const tookSeconds = (performance.now() - t0) / 1000;
    log(`.voice.gguf 作成＆話者適用完了 (${voiceBytes.byteLength} bytes, ${tookSeconds.toFixed(2)} 秒)`);
    self.postMessage(
      { type: "voice_created", voiceBytes, fileName, tookSeconds, size: voiceBytes.byteLength },
      [voiceBytes.buffer]
    );
  } finally {
    try {
      Module.FS.unlink(inPath);
    } catch {}
  }
}

// Step 0 診断: Web Worker 内での WebGPU 利用可否・アダプタ・shader-f16・上限値・最小 Compute Shader 実動確認
async function handleProbeWebGpu() {
  try {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      log("[WebGPU診断] Worker内: navigator.gpu 未対応（CPU WASM codec のみ）");
      return;
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      log("[WebGPU診断] Worker内: navigator.gpu は存在するが requestAdapter() が null");
      return;
    }
    let infoObj = adapter.info || null;
    if (!infoObj && typeof adapter.requestAdapterInfo === "function") {
      try { infoObj = await adapter.requestAdapterInfo(); } catch {}
    }
    const adapterDesc = infoObj
      ? [infoObj.vendor, infoObj.architecture, infoObj.device, infoObj.description].filter(Boolean).join(" / ") || "unknown"
      : "unknown";
    const features = adapter.features ? Array.from(adapter.features).sort().join(",") : "";
    const shaderF16 = adapter.features ? adapter.features.has("shader-f16") : false;
    const lim = adapter.limits || {};
    const maxStorageMiB = lim.maxStorageBufferBindingSize ? Math.round(lim.maxStorageBufferBindingSize / 1048576) : 0;
    const maxBufMiB = lim.maxBufferSize ? Math.round(lim.maxBufferSize / 1048576) : 0;
    const wgMem = lim.maxComputeWorkgroupStorageSize || 0;
    const wgInv = lim.maxComputeInvocationsPerWorkgroup || 0;
    const wgSize = `${lim.maxComputeWorkgroupSizeX || 0}x${lim.maxComputeWorkgroupSizeY || 0}x${lim.maxComputeWorkgroupSizeZ || 0}`;
    const wgDim = lim.maxComputeWorkgroupsPerDimension || 0;
    const maxDynU = lim.maxDynamicUniformBuffersPerPipelineLayout || 0;
    const maxStorStage = lim.maxStorageBuffersPerShaderStage || 0;
    const maxUniSize = lim.maxUniformBufferBindingSize || 0;

    let computeStatus = "未実施";
    let device = null;
    try {
      device = await adapter.requestDevice(shaderF16 ? { requiredFeatures: ["shader-f16"] } : {});
      const code = `
        @group(0) @binding(0) var<storage, read> src: array<f32>;
        @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
          dst[gid.x] = src[gid.x] * 2.0 + 1.0;
        }`;
      const mod = device.createShaderModule({ code });
      const pipe = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "main" } });
      const inBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const outBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(inBuf, 0, new Float32Array([3.0, 5.0, 7.0, 9.0]));
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: inBuf } },
          { binding: 1, resource: { buffer: outBuf } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(4);
      pass.end();
      enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, 16);
      device.queue.submit([enc.finish()]);
      await readBuf.mapAsync(GPUMapMode.READ);
      const out = Array.from(new Float32Array(readBuf.getMappedRange()));
      readBuf.unmap();
      const ok = out[0] === 7 && out[1] === 11 && out[2] === 15 && out[3] === 19;
      computeStatus = ok ? "OK" : `値不一致(${out.join(",")})`;
      inBuf.destroy();
      outBuf.destroy();
      readBuf.destroy();
    } catch (ce) {
      computeStatus = "失敗: " + (ce && ce.message ? ce.message : String(ce));
    } finally {
      if (device) try { device.destroy(); } catch {}
    }
    log(
      `[WebGPU診断] Worker内OK / adapter=${adapterDesc} / fallback=${!!adapter.isFallbackAdapter} / shader-f16=${shaderF16 ? "yes" : "no"} / maxStorage=${maxStorageMiB}MiB / maxBuf=${maxBufMiB}MiB / wgMem=${wgMem}B / wgInv=${wgInv} / wgSize=${wgSize} / wgDim=${wgDim} / dynU=${maxDynU} / storPerStage=${maxStorStage} / maxUni=${maxUniSize}B / compute=${computeStatus}`
    );
    log(`[WebGPU診断] features: ${features || "(none)"}`);
  } catch (e) {
    log("[WebGPU診断] エラー: " + (e && e.message ? e.message : String(e)));
  }
}

self.onmessage = async (ev) => {
  await cleanupLegacyOpfs();
  const { type, ...data } = ev.data;
  try {
    if (type === "abort_download") {
      if (activeDownloadAbort) {
        log("ダウンロード中断要求を受け付けました...");
        activeDownloadAbort.abort();
      }
      return;
    }
    if (type === "check_opfs") {
      post("opfs_status", await getOpfsStatus(data.opfsKey));
    } else if (type === "clear_opfs") {
      await clearOpfsCache(data.opfsKey);
    } else if (type === "download_opfs") {
      await handleDownloadOpfs(data);
    } else if (type === "init") {
      await handleInit(data);
    } else if (type === "load_voice") {
      if (!Module || !modelLoaded) throw new Error("モデル未初期化です");
      // voiceBytes: 声色参照 (.voice.gguf) のバイト列。省略/null で話者なしに戻す
      await loadVoice(null, data.voiceBytes ? new Blob([data.voiceBytes]) : null);
      post("voice_loaded", {});
    } else if (type === "vd_history_list") {
      await handleVdHistoryList();
    } else if (type === "vd_history_save") {
      await handleVdHistorySave(data);
    } else if (type === "vd_history_delete") {
      await handleVdHistoryDelete(data);
    } else if (type === "vd_history_apply") {
      await handleVdHistoryApply(data);
    } else if (type === "synthesize") {
      await handleSynthesize(data);
    } else if (type === "make_voice") {
      await handleMakeVoice(data);
    } else if (type === "probe_webgpu") {
      await handleProbeWebGpu();
    } else if (type === "set_codec_decoder") {
      const use = applyCodecDecoder(data.codecDecoder);
      const active = useWebGpuCodec ? await initWebGpuCodecIfEnabled() : false;
      post("codec_decoder_updated", { codecDecoder: use, codecDecoders: codecDecoders(), webgpuActive: active });
    } else if (type === "set_webgpu") {
      useWebGpuCodec = !!data.useWebGpu;
      const active = await initWebGpuCodecIfEnabled();
      post("webgpu_updated", { useWebGpu: useWebGpuCodec, active });
    }
  } catch (e) {
    const msg = e && e.stack ? `${e.message}\n${e.stack}` : String(e);
    log("[ERROR] " + msg);
    post("error", { message: e && e.message ? e.message : String(e) });
  }
};

} // end if (self.name !== "em-pthread")

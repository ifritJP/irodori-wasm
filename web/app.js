// irodori-wasm メインスレッド UI ロジック

const $ = (id) => document.getElementById(id);

const { MODELS, CFG, IS_HF_MODE, BASE_URL } = window.IrodoriCommon;

function getModelFetchUrl(spec) {
  return window.IrodoriCommon.modelFetchUrl(spec);
}

function getModelDownloadUrl(spec) {
  return window.IrodoriCommon.modelDownloadUrl(spec);
}

const envBadges = $("env-badges");
const modelSelectEl = $("model-select");
const precisionEl = $("precision");
const threadsEl = $("threads");
const localModelEl = $("local-model");
const opfsStatusText = $("opfs-status-text");
const btnDownloadOpfs = $("btn-download-opfs");
const btnLoadOpfs = $("btn-load-opfs");
const btnClearOpfs = $("btn-clear-opfs");
const btnNormalDownload = $("btn-normal-download");
const btnLoadLocal = $("btn-load-local");
const progressWrap = $("progress-wrap");
const progressFill = $("progress-fill");
const progressText = $("progress-text");
const btnAbortDownload = $("btn-abort-download");
const modelStatus = $("model-status");
const modelCardDetails = $("model-card-details");
const modelSummaryBadge = $("model-summary-badge");

const textInput = $("text-input");
const voiceCaptionInput = $("voice-caption-input");
const voiceCaptionLabel = $("voice-caption-label");
const styleInput = $("style-input");
const seedInput = $("seed-input");
const stepsInput = $("steps-input");
const btnSynth = $("btn-synth");
const btnDownload = $("btn-download");
const useWebGpuEl = $("use-webgpu");
const useWebGpuLabel = $("use-webgpu-label");
const WEBGPU_STORE_KEY = "irodori.useWebGpu";
const codecDecoderEl = $("codec-decoder");
const DECODER_STORE_KEY = "irodori.codecDecoder";
const DECODER_LABELS = {};
let loadedCodecDecoders = ["original"];
if (codecDecoderEl) {
  for (const opt of codecDecoderEl.options) DECODER_LABELS[opt.value] = opt.textContent;
  let saved = null;
  try { saved = localStorage.getItem(DECODER_STORE_KEY); } catch {}
  if (saved && DECODER_LABELS[saved]) codecDecoderEl.value = saved;
  codecDecoderEl.addEventListener("change", () => {
    try { localStorage.setItem(DECODER_STORE_KEY, codecDecoderEl.value); } catch {}
    if (codecDecoderEl.value !== "original" && isReady && !loadedCodecDecoders.includes(codecDecoderEl.value)) {
      appendLog(`codec decoder ${codecDecoderEl.value} はこのモデルに無いため original で合成します（蒸留 decoder は PDD モデルのみ）`);
    }
  });
}

// 読み込んだモデルが持たない decoder に「非対応」と付ける（選べるが original で合成される）
function markCodecDecoders(available) {
  loadedCodecDecoders = Array.isArray(available) && available.length ? available : ["original"];
  if (!codecDecoderEl) return;
  for (const opt of codecDecoderEl.options) {
    const ok = loadedCodecDecoders.includes(opt.value);
    opt.textContent = DECODER_LABELS[opt.value] + (ok ? "" : "（このモデルは非対応→original）");
  }
}

function currentCodecDecoder() {
  return codecDecoderEl ? codecDecoderEl.value : "original";
}
const metricsWrap = $("metrics-wrap");
const audioPlayer = $("audio-player");
const synthStatus = $("synth-status");
const vdActiveWrap = $("vd-active-wrap");
const vdActiveBanner = $("vd-active-banner");
const btnClearVoice = $("btn-clear-voice");
const vdHistoryListEl = $("vd-history-list");
const logBox = $("log-box");

let worker = null;
let isReady = false;
let isBusy = false;
let loadedHasCaption = false;
let lastWavBlob = null;
let lastAudioUrl = null;
let vdHistoryItems = [];
let activeVdId = null;
const vdMemoryCache = new Map(); // OPFS 非対応環境フォールバック用
const opfsCachedMap = new Map(); // opfsKey -> boolean

function confirmDownload(spec) {
  return window.confirm(
    `約 ${spec.sizeGb} GB の巨大ファイル（${spec.opfsKey}）をサーバーからダウンロードします。\n必ず Wi-Fi 接続時に実行してください。\n\nダウンロードを開始しますか？`
  );
}

function currentModelSpec() {
  return MODELS[modelSelectEl.value] || MODELS[window.IrodoriCommon.defaultModelId()];
}

function appendLog(msg) {
  const ts = new Date().toLocaleTimeString("ja-JP", { hour12: false });
  logBox.textContent += `[${ts}] ${msg}\n`;
  logBox.scrollTop = logBox.scrollHeight;
}

function addBadge(label, ok) {
  const el = document.createElement("span");
  el.className = "badge " + (ok ? "ok" : "err");
  el.textContent = (ok ? "✓ " : "✗ ") + label;
  envBadges.appendChild(el);
}

function checkEnvironment() {
  const coi = window.crossOriginIsolated === true;
  const sab = typeof SharedArrayBuffer !== "undefined";
  const opfs = !!(navigator.storage && navigator.storage.getDirectory);
  const webgpu = typeof navigator !== "undefined" && !!navigator.gpu;
  const cores = navigator.hardwareConcurrency || 4;
  addBadge(`COOP/COEP (crossOriginIsolated=${coi})`, coi);
  addBadge(`SharedArrayBuffer`, sab);
  addBadge(`OPFS ブラウザストレージ`, opfs);
  addBadge(`WebGPU (GPU 高速化)`, webgpu);
  addBadge(`論理コア数: ${cores}`, true);

  if (useWebGpuEl) {
    if (!webgpu) {
      useWebGpuEl.checked = false;
      useWebGpuEl.disabled = true;
      if (useWebGpuLabel) useWebGpuLabel.textContent = "WebGPU (GPU) で音声デコード (codec) を高速化（このブラウザは非対応）";
    } else {
      let saved = null;
      try { saved = localStorage.getItem(WEBGPU_STORE_KEY); } catch {}
      useWebGpuEl.checked = saved === null ? true : saved !== "0";
    }
  }

  threadsEl.value = String(Math.min(cores, 12));
  if (!coi || !sab) {
    modelStatus.className = "status-box err";
    modelStatus.textContent = "COOP/COEP ヘッダが有効でないため SharedArrayBuffer が使えません。HTTPS または localhost 経由でアクセスしてください。";
    btnLoadOpfs.disabled = true;
    btnLoadLocal.disabled = true;
  }
}

function updateNormalDownloadLink() {
  const spec = currentModelSpec();
  btnNormalDownload.href = getModelDownloadUrl(spec);
  if (IS_HF_MODE) {
    btnNormalDownload.removeAttribute("download");
    btnNormalDownload.target = "_blank";
    btnNormalDownload.rel = "noopener noreferrer";
  } else {
    btnNormalDownload.download = spec.opfsKey;
    btnNormalDownload.removeAttribute("target");
  }
  btnNormalDownload.textContent = `選択中の重み (${spec.opfsKey}, 約 ${spec.sizeGb} GB) をローカルファイルシステムへダウンロード`;
}

function encodeWav16(samples, sampleRate) {
  const numSamples = samples.length;
  const buf = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

function setBusy(busy) {
  isBusy = busy;
  btnDownloadOpfs.disabled = busy;
  btnLoadOpfs.disabled = busy;
  btnClearOpfs.disabled = busy;
  btnLoadLocal.disabled = busy;
  btnSynth.disabled = busy;
  btnClearVoice.disabled = busy || !isReady;
}

function refreshOpfsStatus() {
  if (!worker) return;
  const spec = currentModelSpec();
  opfsStatusText.textContent = `${spec.opfsKey} を確認中...`;
  worker.postMessage({ type: "check_opfs", opfsKey: spec.opfsKey });
}

function renderVdHistory() {
  vdHistoryListEl.innerHTML = "";
  if (!vdHistoryItems.length) {
    const empty = document.createElement("div");
    empty.className = "hint";
    empty.textContent = "まだ履歴はありません。v5-Small か v5-Small-PDD をロードして Voice Design を入力して生成すると自動で追加されます。";
    vdHistoryListEl.appendChild(empty);
    return;
  }
  for (const item of vdHistoryItems) {
    const row = document.createElement("div");
    row.className = "vd-item" + (item.id === activeVdId ? " active" : "");

    const meta = document.createElement("div");
    meta.className = "vd-meta";
    const title = document.createElement("div");
    title.className = "vd-title";
    title.textContent = item.voiceCaption;
    const sub = document.createElement("div");
    sub.className = "vd-sub";
    sub.textContent = `${item.createdAt} / seed=${item.seed} / steps=${item.steps || "既定"} / ${item.audio.toFixed(2)}秒 / ${(item.size / 1024).toFixed(1)} KiB`;
    meta.appendChild(title);
    meta.appendChild(sub);

    const actions = document.createElement("div");
    actions.className = "vd-actions";

    const btnUse = document.createElement("button");
    btnUse.textContent = item.id === activeVdId ? "適用中 (再適用)" : "この声を使う";
    btnUse.disabled = !isReady || isBusy;
    btnUse.addEventListener("click", () => {
      if (!isReady || isBusy) return;
      setBusy(true);
      const cachedBytes = vdMemoryCache.get(item.id);
      if (cachedBytes) {
        const copy = new Uint8Array(cachedBytes.byteLength);
        copy.set(cachedBytes);
        worker.postMessage({ type: "vd_history_apply", id: item.id, label: item.voiceCaption, voiceBytes: copy }, [copy.buffer]);
      } else {
        worker.postMessage({ type: "vd_history_apply", id: item.id, label: item.voiceCaption });
      }
    });

    const btnDel = document.createElement("button");
    btnDel.className = "danger";
    btnDel.textContent = "削除";
    btnDel.addEventListener("click", () => {
      vdMemoryCache.delete(item.id);
      if (activeVdId === item.id) {
        activeVdId = null;
        vdActiveWrap.style.display = "none";
      }
      vdHistoryItems = vdHistoryItems.filter((x) => x.id !== item.id);
      renderVdHistory();
      worker.postMessage({ type: "vd_history_delete", id: item.id });
    });

    actions.appendChild(btnUse);
    actions.appendChild(btnDel);
    row.appendChild(meta);
    row.appendChild(actions);
    vdHistoryListEl.appendChild(row);
  }
}

async function ensureCrossOriginIsolation() {
  return window.IrodoriCommon.ensureCrossOriginIsolation(appendLog);
}

async function initWorker() {
  try {
    worker = await window.IrodoriCommon.createWorker();
  } catch (e) {
    appendLog("[Worker Init Error] " + (e && e.message ? e.message : String(e)));
    modelStatus.className = "status-box err";
    modelStatus.textContent = "Worker 初期化エラー: " + (e && e.message ? e.message : String(e));
    btnLoadOpfs.disabled = true;
    btnLoadLocal.disabled = true;
    return;
  }

  worker.onmessage = (ev) => {
    const d = ev.data;
    if (d.type === "log") {
      appendLog(d.message);
    } else if (d.type === "opfs_status") {
      opfsCachedMap.set(d.opfsKey, !!d.cached);
      if (d.opfsKey !== currentModelSpec().opfsKey) return;
      if (!d.supported) {
        opfsStatusText.textContent = "OPFS 非対応";
      } else if (d.cached) {
        opfsStatusText.textContent = `${d.opfsKey}: 保存済み (${(d.size / (1024 * 1024)).toFixed(1)} MiB)`;
      } else {
        opfsStatusText.textContent = `${d.opfsKey}: 未保存`;
      }
    } else if (d.type === "opfs_downloaded") {
      setBusy(false);
      progressWrap.style.display = "none";
      btnAbortDownload.style.display = "none";
      modelStatus.className = "status-box ok";
      modelStatus.textContent = `ブラウザストレージ (OPFS) へ保存完了: ${d.opfsKey} (${(d.size / (1024 * 1024)).toFixed(1)} MiB, ${d.tookSeconds.toFixed(2)} 秒)\n「ブラウザストレージからロード」で読み込めます。`;
    } else if (d.type === "download_aborted") {
      setBusy(false);
      progressWrap.style.display = "none";
      btnAbortDownload.style.display = "none";
      modelStatus.className = "status-box";
      modelStatus.textContent = `ダウンロードを中断しました (${d.opfsKey})。書きかけのキャッシュは削除済みです。`;
    } else if (d.type === "progress") {
      progressWrap.style.display = "block";
      btnAbortDownload.style.display = d.abortable ? "inline-block" : "none";
      btnAbortDownload.disabled = false;
      const pct = d.total > 0 ? Math.min(100, (d.loaded / d.total) * 100) : 0;
      progressFill.style.width = pct.toFixed(1) + "%";
      const mbL = (d.loaded / (1024 * 1024)).toFixed(1);
      const mbT = (d.total / (1024 * 1024)).toFixed(1);
      progressText.textContent = `${d.phase}: ${mbL} / ${mbT} MiB (${pct.toFixed(1)}%)`;
    } else if (d.type === "ready") {
      isReady = true;
      loadedHasCaption = !!d.hasCaption;
      setBusy(false);
      progressWrap.style.display = "none";
      btnAbortDownload.style.display = "none";

      voiceCaptionInput.disabled = !loadedHasCaption;
      if (loadedHasCaption) {
        voiceCaptionLabel.textContent = "Voice Design (声質指定・入力時は参照音声なし)";
        voiceCaptionInput.placeholder = "例: 明るく元気な若い女性の声、少し高めのトーン";
      } else {
        voiceCaptionLabel.textContent = "Voice Design (※現在のモデルは非対応・v5-Small か v5-Small-PDD が必要)";
        voiceCaptionInput.value = "";
        voiceCaptionInput.placeholder = "v5-Small / v5-Small-PDD ロード時に利用可能";
      }

      markCodecDecoders(d.codecDecoders);
      const shortName = d.isMeanflow ? "v5-Small-MF" : d.isPdd ? `v5-Small-PDD${d.defaultSteps}` : "v5-Small";
      const modeName = `${shortName} (既定 ${d.defaultSteps} step${d.hasCaption ? "・Voice Design 対応" : ""})`;
      if (modelSummaryBadge) {
        modelSummaryBadge.className = "summary-badge ok";
        modelSummaryBadge.textContent = `準備完了: ${shortName}`;
      }
      modelStatus.className = "status-box ok";
      modelStatus.textContent =
        `準備完了 [${modeName}]\n` +
        `・読込元: ${d.source}\n` +
        `・I/O 時間: ${d.ioSeconds.toFixed(2)} 秒 / モデル初期化: ${d.initSeconds.toFixed(2)} 秒 (合計 ${d.totalSeconds.toFixed(2)} 秒)\n` +
        `・カーネル: ${d.kernelInfo}\n` +
        `・codec decoder: ${(d.codecDecoders || ["original"]).join(" / ")}（使用中: ${d.codecDecoder || "original"}）\n` +
        `・WASM 固定リニアメモリ: ${d.wasmMemoryMiB} MiB`;
      appendLog(`モデル準備完了 [${modeName}] (合計 ${d.totalSeconds.toFixed(2)} 秒)`);
      renderVdHistory();
    } else if (d.type === "voice_loaded") {
      setBusy(false);
      activeVdId = null;
      vdActiveWrap.style.display = "none";
      renderVdHistory();
      appendLog("話者設定を「なし」に戻しました。");
    } else if (d.type === "vd_history_list") {
      vdHistoryItems = d.items || [];
      renderVdHistory();
    } else if (d.type === "vd_history_applied") {
      setBusy(false);
      activeVdId = d.id;
      voiceCaptionInput.value = "";
      vdActiveWrap.style.display = "block";
      vdActiveBanner.textContent = `適用中の声（Voice Design 履歴）: 「${d.label}」 (${(d.size / 1024).toFixed(1)} KiB) — Voice Design 欄をクリアしました。このまま「音声を生成」を押すとこの声で合成されます。`;
      renderVdHistory();
    } else if (d.type === "result") {
      setBusy(false);
      const { pcm, sampleRate, stats, voiceBytes, voiceDesignMeta } = d;
      if (voiceBytes && voiceDesignMeta) {
        const now = new Date();
        const id = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}_${String(now.getHours()).padStart(2, "0")}${String(now.getMinutes()).padStart(2, "0")}${String(now.getSeconds()).padStart(2, "0")}_${Math.floor(Math.random() * 1000)}`;
        const item = {
          id,
          createdAt: now.toLocaleTimeString("ja-JP", { hour12: false }),
          voiceCaption: voiceDesignMeta.voiceCaption,
          style: voiceDesignMeta.style,
          seed: voiceDesignMeta.seed,
          steps: voiceDesignMeta.steps,
          audio: voiceDesignMeta.audio,
          size: voiceBytes.byteLength,
        };
        const memCopy = new Uint8Array(voiceBytes.byteLength);
        memCopy.set(voiceBytes);
        vdMemoryCache.set(id, memCopy);
        vdHistoryItems.unshift(item);
        renderVdHistory();
        const saveCopy = new Uint8Array(voiceBytes.byteLength);
        saveCopy.set(voiceBytes);
        worker.postMessage({ type: "vd_history_save", item, voiceBytes: saveCopy }, [saveCopy.buffer]);
      }
      lastWavBlob = encodeWav16(pcm, sampleRate);
      if (lastAudioUrl) URL.revokeObjectURL(lastAudioUrl);
      lastAudioUrl = URL.createObjectURL(lastWavBlob);

      audioPlayer.src = lastAudioUrl;
      audioPlayer.style.display = "block";
      btnDownload.disabled = false;

      metricsWrap.style.display = "grid";
      $("m-rtfx").textContent = `${stats.rtfx.toFixed(2)}x`;
      $("m-audio").textContent = `${stats.audio.toFixed(2)} 秒`;
      $("m-took").textContent = `${stats.took.toFixed(2)} 秒`;
      $("m-text").textContent = `${stats.text.toFixed(2)} 秒`;
      $("m-sampling").textContent = `${stats.sampling.toFixed(2)} 秒`;
      $("m-codec").textContent = `${stats.codec.toFixed(2)} 秒`;
      const decLabel = stats.codec_decoder && stats.codec_decoder !== "original" ? `, decoder ${stats.codec_decoder}` : "";

      synthStatus.style.display = "block";
      synthStatus.className = "status-box ok";
      synthStatus.textContent = `生成完了: ${stats.audio.toFixed(2)} 秒の音声を ${stats.took.toFixed(2)} 秒で合成 (RTFx ${stats.rtfx.toFixed(2)}x, ${sampleRate} Hz${decLabel})`;
      appendLog(`生成完了: RTFx=${stats.rtfx.toFixed(2)}x, audio=${stats.audio.toFixed(2)}s, took=${stats.took.toFixed(2)}s, codec=${stats.codec.toFixed(2)}s [${stats.codecBackend || "cpu"}${decLabel}]`);
    } else if (d.type === "error") {
      setBusy(false);
      progressWrap.style.display = "none";
      btnAbortDownload.style.display = "none";
      const box = isReady ? synthStatus : modelStatus;
      box.style.display = "block";
      box.className = "status-box err";
      box.textContent = "エラー: " + d.message;
    }
  };

  worker.onerror = (err) => {
    setBusy(false);
    const detail = err
      ? `${err.message || String(err)} (file=${err.filename || "?"}, line=${err.lineno || "?"}, col=${err.colno || "?"})`
      : "unknown worker error";
    appendLog("[Worker Error] " + detail);
    modelStatus.className = "status-box err";
    modelStatus.textContent = "Worker エラー: " + detail;
  };
  refreshOpfsStatus();
  worker.postMessage({ type: "vd_history_list" });
}

function getVoiceConfig() {
  return { voiceUrl: null, localVoiceFile: null };
}

window.IrodoriCommon.markUnavailableModels(modelSelectEl);
modelSelectEl.addEventListener("change", () => {
  updateNormalDownloadLink();
  refreshOpfsStatus();
});

btnClearVoice.addEventListener("click", () => {
  if (!isReady || isBusy) return;
  setBusy(true);
  worker.postMessage({ type: "load_voice", voiceUrl: null, localVoiceFile: null });
});

btnDownloadOpfs.addEventListener("click", () => {
  const spec = currentModelSpec();
  if (!confirmDownload(spec)) return;
  setBusy(true);
  modelStatus.className = "status-box";
  modelStatus.textContent = `ブラウザストレージ (OPFS) へ ${spec.opfsKey} をダウンロード保存しています...`;
  worker.postMessage({
    type: "download_opfs",
    modelUrl: getModelFetchUrl(spec),
    opfsKey: spec.opfsKey,
    knownBytes: spec.knownBytes,
  });
});

function startOpfsLoad(skipConfirm = false) {
  try {
    const spec = currentModelSpec();
    if (!skipConfirm && !opfsCachedMap.get(spec.opfsKey)) {
      if (!confirmDownload(spec)) return;
    }
    const vc = getVoiceConfig();
    const threads = Math.max(1, Math.min(12, parseInt(threadsEl.value, 10) || 4));
    setBusy(true);
    isReady = false;
    modelStatus.className = "status-box";
    modelStatus.textContent = `モデル (${spec.label}) をブラウザストレージ (OPFS) から読み込み中です...`;
    synthStatus.style.display = "none";
    worker.postMessage({
      type: "init",
      sourceMode: "auto",
      modelUrl: getModelFetchUrl(spec),
      opfsKey: spec.opfsKey,
      knownBytes: spec.knownBytes,
      localModelFile: null,
      voiceUrl: vc.voiceUrl,
      localVoiceFile: vc.localVoiceFile,
      precision: precisionEl.value,
      threads,
      useWebGpu: useWebGpuEl ? !!useWebGpuEl.checked : true,
      codecDecoder: currentCodecDecoder(),
    });
  } catch (e) {
    modelStatus.className = "status-box err";
    modelStatus.textContent = "エラー: " + e.message;
  }
}

btnLoadOpfs.addEventListener("click", () => startOpfsLoad(false));

if (useWebGpuEl) {
  useWebGpuEl.addEventListener("change", () => {
    const enabled = !!useWebGpuEl.checked;
    try { localStorage.setItem(WEBGPU_STORE_KEY, enabled ? "1" : "0"); } catch {}
    if (worker && !isBusy) {
      worker.postMessage({ type: "set_webgpu", useWebGpu: enabled });
    }
  });
}

btnClearOpfs.addEventListener("click", () => {
  const spec = currentModelSpec();
  worker.postMessage({ type: "clear_opfs", opfsKey: spec.opfsKey });
});

btnNormalDownload.addEventListener("click", (e) => {
  const spec = currentModelSpec();
  if (!confirmDownload(spec)) {
    e.preventDefault();
  }
});

btnAbortDownload.addEventListener("click", () => {
  if (!worker) return;
  btnAbortDownload.disabled = true;
  progressText.textContent = "ダウンロードを中断しています...";
  worker.postMessage({ type: "abort_download" });
});

btnLoadLocal.addEventListener("click", () => {
  try {
    const localModelFile = localModelEl.files && localModelEl.files[0] ? localModelEl.files[0] : null;
    if (!localModelFile) {
      throw new Error("ローカルの .gguf モデルファイルを選択してください。");
    }
    const vc = getVoiceConfig();
    const threads = Math.max(1, Math.min(12, parseInt(threadsEl.value, 10) || 4));
    setBusy(true);
    isReady = false;
    modelStatus.className = "status-box";
    modelStatus.textContent = `ローカルファイル (${localModelFile.name}) からモデルを読み込み中です...`;
    synthStatus.style.display = "none";
    worker.postMessage({
      type: "init",
      sourceMode: "local",
      modelUrl: null,
      opfsKey: null,
      localModelFile,
      voiceUrl: vc.voiceUrl,
      localVoiceFile: vc.localVoiceFile,
      precision: precisionEl.value,
      threads,
      useWebGpu: useWebGpuEl ? !!useWebGpuEl.checked : true,
      codecDecoder: currentCodecDecoder(),
    });
  } catch (e) {
    modelStatus.className = "status-box err";
    modelStatus.textContent = "エラー: " + e.message;
  }
});

btnSynth.addEventListener("click", () => {
  if (!isReady) {
    const spec = currentModelSpec();
    if (modelCardDetails) {
      modelCardDetails.open = true;
      modelCardDetails.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    const cached = !!opfsCachedMap.get(spec.opfsKey);
    const msg = cached
      ? `モデル（${spec.label}）がまだ読み込まれていません。\nブラウザストレージ (OPFS) に保存済みのモデルを今すぐロードしますか？`
      : `モデルがまだダウンロード・ロードされていません。\n\n約 ${spec.sizeGb} GB の巨大ファイル（${spec.opfsKey}）をサーバーからダウンロードします。必ず Wi-Fi 接続時に実行してください。\n今すぐブラウザストレージ (OPFS) へダウンロードしてロードしますか？\n（※ローカルファイルから読み込む場合は「キャンセル」を押し、「2. モデル選択・重み保存/ロード設定」から選択してください）`;
    if (window.confirm(msg)) {
      startOpfsLoad(true);
    } else {
      synthStatus.style.display = "block";
      synthStatus.className = "status-box";
      synthStatus.textContent = "先に「2. モデル選択・重み保存/ロード設定」からモデルをダウンロード・ロードしてください。";
    }
    return;
  }
  const text = textInput.value.trim();
  if (!text) {
    synthStatus.style.display = "block";
    synthStatus.className = "status-box err";
    synthStatus.textContent = "読み上げテキストを入力してください。";
    return;
  }
  setBusy(true);
  synthStatus.style.display = "block";
  synthStatus.className = "status-box";
  synthStatus.textContent = "音声を生成しています...";
  const threads = Math.max(1, Math.min(12, parseInt(threadsEl.value, 10) || 4));
  worker.postMessage({
    type: "synthesize",
    text,
    style: styleInput.value.trim(),
    voiceCaption: loadedHasCaption ? voiceCaptionInput.value.trim() : "",
    seed: parseInt(seedInput.value, 10) || 0,
    steps: parseInt(stepsInput.value, 10) || 0,
    threads,
    codecDecoder: currentCodecDecoder(),
  });
});

btnDownload.addEventListener("click", () => {
  if (!lastWavBlob) return;
  const a = document.createElement("a");
  a.href = lastAudioUrl;
  a.download = `irodori_wasm_seed${seedInput.value || 0}.wav`;
  a.click();
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    textInput.value = btn.getAttribute("data-text") || "";
  });
});

async function boot() {
  updateNormalDownloadLink();
  const isolated = await ensureCrossOriginIsolation();
  if (!isolated && window.crossOriginIsolated !== true) {
    checkEnvironment();
    return;
  }
  checkEnvironment();
  initWorker();
}

boot();

// irodori エンジンページ: window.postMessage 経由で外部（拡張機能の content script 等）から合成要求を受け付ける。
// プロトコルは docs/engine-api.md を参照。
//   受信: { channel: "irodori-client", type: "hello" | "synthesize" | "podcast" | "llm_generate" | "set_voice" | "make_voice" | "cancel", clientId?, ... }
//   送信: { channel: "irodori-engine", type: "status" | "result" | "script_sentence" | "script_done" | "llm_line" | "llm_done" | "voice_result" | "voice_made" | "error", clientId?, ... }

(function () {
  const API_VERSION = 10; // 3: 汎用 llm_generate（優先度付きキュー）と clientId（複数拡張混線防止）を追加
  //                         4: LLM の選択（status の llmModelId / llmModel）と llm_generate の user（テンプレートはエンジンが付ける）
  //                         5: set_model の modelId に "pdd2"（v5-Small-PDD 2step）を追加
  //                         6: 省メモリモード（lowMemoryMode / standby 状態 / set_config / ?lowmem=1）を追加
  //                         7: WebGPU codec オプション（useWebGpu / set_config.useWebGpu / ?webgpu=1|0）を追加
  //                         8: codec decoder の選択（codecDecoder / codecDecoders / set_config.codecDecoder / ?decoder=）を追加
  //                         9: 軽量 TTS chibi-tts（set_model の modelId "chibi"、status の ttsEngine / chibiVoice / chibiVoices、
  //                            set_config.chibiVoice、?chibivoice=）を追加
  //                         10: ページ内の自然言語検索用に、文章をベクトルにする embed（embed_progress / embed_result）を追加
  const LOW_MEM_STORE_KEY = "irodori.lowMemoryMode";
  const WEBGPU_STORE_KEY = "irodori.useWebGpu";
  const DECODER_STORE_KEY = "irodori.codecDecoder";
  const LLM_WEBGPU_STORE_KEY = "irodori.llmUseWebGpu";
  const CHIBI_VOICE_STORE_KEY = "irodori.chibiVoice";
  const CHIBI_VOICES = ["mio", "yamato"]; // chibi-tts の声（読み込み後はモデルが返す一覧で置き換える）
  const C = window.IrodoriCommon;
  const CODEC_DECODERS = C.CODEC_DECODERS || ["original", "w768-48k", "w384-48k"];
  const LLM = window.IrodoriEngineLLM;
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);

  const stateEl = $("state");
  const detailEl = $("detail");
  const modelSelectEl = $("model-select");
  const btnLoad = $("btn-load");
  const btnUnload = $("btn-unload");
  const btnAbort = $("btn-abort");
  const btnDelete = $("btn-delete");
  const lowMemToggleEl = $("low-mem-toggle");
  const webGpuToggleEl = $("webgpu-toggle");
  const decoderSelectEl = $("codec-decoder-select");
  const llmWebGpuToggleEl = $("llm-webgpu-toggle");
  const chibiVoiceSelectEl = $("chibi-voice-select");
  const chibiVoiceWrapEl = $("chibi-voice-wrap");
  const progressWrap = $("progress-wrap");
  const progressEl = $("progress");
  const progressText = $("progress-text");
  const statsEl = $("stats");
  const lastTextEl = $("last-text");
  const logEl = $("log");

  // 省メモリモード（既定 OFF）。URL ?lowmem=1|0 があればそちらを優先、無ければ localStorage を参照
  let lowMemoryMode = (() => {
    const q = params.get("lowmem");
    if (q === "1" || q === "true") return true;
    if (q === "0" || q === "false") return false;
    try {
      return localStorage.getItem(LOW_MEM_STORE_KEY) === "1";
    } catch {
      return false;
    }
  })();
  if (lowMemToggleEl) lowMemToggleEl.checked = lowMemoryMode;

  // WebGPU codec 使用オプション（既定 ON）。URL ?webgpu=1|0 があればそちらを優先、無ければ localStorage を参照
  let useWebGpu = (() => {
    const q = params.get("webgpu");
    if (q === "1" || q === "true") return true;
    if (q === "0" || q === "false") return false;
    try {
      const v = localStorage.getItem(WEBGPU_STORE_KEY);
      return v === null ? true : v !== "0";
    } catch {
      return true;
    }
  })();
  if (webGpuToggleEl) {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      webGpuToggleEl.checked = false;
      webGpuToggleEl.disabled = true;
    } else {
      webGpuToggleEl.checked = useWebGpu;
    }
  }

  // codec decoder（既定 original）。URL ?decoder= があればそちらを優先、無ければ localStorage を参照。
  // w768-48k / w384-48k は PDD モデル（pdd2）だけが持つ蒸留 decoder で、他のモデルでは original で合成する。
  let codecDecoder = (() => {
    const q = params.get("decoder");
    if (q && CODEC_DECODERS.includes(q)) return q;
    try {
      const v = localStorage.getItem(DECODER_STORE_KEY);
      return v && CODEC_DECODERS.includes(v) ? v : "original";
    } catch {
      return "original";
    }
  })();
  let codecDecoders = ["original"]; // 読み込んだモデルが持つ decoder
  if (decoderSelectEl) decoderSelectEl.value = codecDecoder;

  // chibi-tts の声（既定 mio）。URL ?chibivoice= があればそちらを優先、無ければ localStorage を参照
  const chibiVoices = CHIBI_VOICES.slice();
  let chibiVoice = (() => {
    const q = params.get("chibivoice");
    if (q && CHIBI_VOICES.includes(q)) return q;
    try {
      const v = localStorage.getItem(CHIBI_VOICE_STORE_KEY);
      return CHIBI_VOICES.includes(v) ? v : CHIBI_VOICES[0];
    } catch {
      return CHIBI_VOICES[0];
    }
  })();
  if (chibiVoiceSelectEl) chibiVoiceSelectEl.value = chibiVoice;

  // LLM WebGPU（実験的・既定 OFF）。URL ?llm_webgpu=1|0 または localStorage を参照
  let llmUseWebGpu = (() => {
    const q = params.get("llm_webgpu");
    if (q === "1" || q === "true") return true;
    if (q === "0" || q === "false") return false;
    try {
      return localStorage.getItem(LLM_WEBGPU_STORE_KEY) === "1";
    } catch {
      return false;
    }
  })();
  if (llmWebGpuToggleEl) {
    const canLlmGpu =
      typeof navigator !== "undefined" &&
      !!navigator.gpu &&
      typeof WebAssembly !== "undefined" &&
      typeof WebAssembly.Suspending === "function";
    if (!canLlmGpu) {
      llmWebGpuToggleEl.checked = false;
      llmWebGpuToggleEl.disabled = true;
      llmUseWebGpu = false;
    } else {
      llmWebGpuToggleEl.checked = llmUseWebGpu;
    }
  }

  // state: init | no_coi | no_model | standby | loading | ready | error
  let state = "init";
  let info = "";
  let worker = null;
  let workerEngine = ""; // 起動中の Worker の種類（"irodori" / "chibi"）
  let workerDirty = false; // 1 度でもモデルをロードした Worker は WASM ヒープ断片化による OOM を防ぐため切替時に作り直す
  let current = null; // 実行中の worker 呼び出し { expect, resolve, reject }
  const queue = []; // 合成待ち { id, jobId, text, style, seed, steps }
  let processing = false;
  let doneCount = 0;
  const threads = Math.max(1, Math.min(12, navigator.hardwareConcurrency || 4));
  let switchChain = Promise.resolve();
  let ttsWanted = false;
  const ttsIdleWaiters = [];

  function notifyTtsIdle() {
    if (processing || state === "loading") return;
    while (ttsIdleWaiters.length) ttsIdleWaiters.shift()();
  }

  function waitTtsIdle() {
    if (!processing && state !== "loading") return Promise.resolve();
    return new Promise((resolve) => ttsIdleWaiters.push(resolve));
  }

  function log(msg) {
    const ts = new Date().toLocaleTimeString("ja-JP", { hour12: false });
    logEl.textContent += `[${ts}] ${msg}\n`;
    if (logEl.textContent.length > 60000) logEl.textContent = logEl.textContent.slice(-40000);
    logEl.scrollTop = logEl.scrollHeight;
    console.info("[irodori-engine]", msg); // 開発・自動テスト用（devtools でも追えるように）
  }

  function spec() {
    return C.MODELS[modelSelectEl.value] || C.MODELS[C.defaultModelId()];
  }

  // 選択中のモデルを動かす Worker の種類。chibi-tts は別の Worker（chibi-worker.js）で動く
  function engineOf(s = spec()) {
    return s.engine === "chibi" ? "chibi" : "irodori";
  }
  const isChibi = () => engineOf() === "chibi";

  function renderChibiVoice() {
    if (chibiVoiceWrapEl) chibiVoiceWrapEl.style.display = isChibi() ? "" : "none";
  }

  function send(msg, transfer) {
    window.postMessage({ channel: "irodori-engine", ...msg }, location.origin, transfer || []);
  }

  function withClient(msg, clientId) {
    return clientId ? { ...msg, clientId } : msg;
  }

  function statusMsg() {
    return {
      type: "status",
      version: API_VERSION,
      state,
      info,
      modelId: modelSelectEl.value || C.defaultModelId(),
      model: spec().label,
      queued: queue.length,
      threads,
      lowMemoryMode,
      useWebGpu,
      codecDecoder,
      codecDecoders,
      ttsEngine: engineOf(),
      chibiVoice,
      chibiVoices,
      llmState: LLM.state,
      llmInfo: LLM.info,
      llmModelId: LLM.model.id,
      llmModel: LLM.model.label,
      llmQueued: LLM.queued || 0,
    };
  }

  function setState(s, detail) {
    state = s;
    if (detail !== undefined) info = detail;
    const labels = {
      init: "初期化中...",
      no_coi: "利用不可（crossOriginIsolated になりません）",
      no_model: "モデル未取得（「モデルを読み込む」を押してください）",
      standby: "待機中（省メモリ・要求時に自動読込）",
      loading: "モデル読み込み中...",
      ready: "準備完了（合成要求を待機中）",
      error: "エラー",
    };
    stateEl.textContent = labels[s] || s;
    stateEl.className = s === "ready" ? "ready" : s === "error" || s === "no_coi" ? "err" : s === "init" || s === "standby" ? "" : "busy";
    detailEl.textContent = info || "";
    btnLoad.disabled = !(s === "no_model" || s === "standby" || s === "error" || s === "ready");
    btnLoad.textContent = s === "ready" ? "モデルを読み直す" : "モデルを読み込む";
    if (btnUnload) btnUnload.disabled = !(s === "ready" || s === "error") || processing;
    if (btnDelete) btnDelete.disabled = !(s === "ready" || s === "standby" || s === "error");
    modelSelectEl.disabled = s === "loading";
    send(statusMsg());
    if (s === "ready") pump();
    if (s === "no_model" || s === "no_coi" || s === "error") rejectQueued(s);
    if (s !== "loading") notifyTtsIdle();
  }

  function updateStats() {
    statsEl.textContent = `${doneCount} 件処理 / 待ち ${queue.length} 件`;
  }

  function rejectQueued(code) {
    while (queue.length) {
      const q = queue.shift();
      send(withClient({ type: "error", id: q.id, jobId: q.jobId, code, message: stateEl.textContent }, q.clientId));
    }
    updateStats();
  }

  // ---- worker 呼び出し（同時に 1 件だけ） ----
  function callWorker(msg, expect) {
    return new Promise((resolve, reject) => {
      current = { expect: [...expect, "error"], resolve, reject };
      worker.postMessage(msg);
    });
  }

  function onWorkerMessage(ev) {
    const d = ev.data;
    if (d.type === "log") {
      log(d.message);
      return;
    }
    if (d.type === "progress") {
      progressWrap.style.display = "block";
      progressEl.max = d.total || 1;
      progressEl.value = d.loaded || 0;
      progressText.textContent = `${d.phase} ${(d.loaded / 1048576).toFixed(0)} / ${(d.total / 1048576).toFixed(0)} MiB`;
      btnAbort.disabled = !d.abortable;
      return;
    }
    if (current && current.expect.includes(d.type)) {
      const c = current;
      current = null;
      if (d.type === "error") c.reject(new Error(d.message));
      else c.resolve(d);
    }
  }

  async function checkCached() {
    const s = spec();
    const st = await callWorker({ type: "check_opfs", opfsKey: s.opfsKey }, ["opfs_status"]);
    return !!(st.cached && (!s.knownBytes || st.size === s.knownBytes));
  }

  // allowDownload: OPFS に無ければ取得（約 1.65 GB）も行う。ユーザー操作か ?autoload=1 の時のみ true。
  async function loadModel(allowDownload) {
    const s = spec();
    setState("loading", `${s.label} / ${threads} スレッド`);
    try {
      // 既に別モデルをロード済みの Worker で 1.66 GB を再確保すると WASM ヒープ断片化で OOM するため、
      // クリーンな Worker を作り直してからロードする（Irodori と chibi の切替でも Worker を替える）
      if ((workerDirty || workerEngine !== engineOf(s)) && worker) {
        try {
          worker.terminate();
        } catch {}
        if (current) {
          const c = current;
          current = null;
          c.reject(new Error("モデル切替のため Worker を再起動しました"));
        }
        await startWorker();
      }
      workerDirty = true;
      const d = await callWorker(
        {
          type: "init",
          sourceMode: allowDownload ? "auto" : "opfs_only",
          modelUrl: C.modelFetchUrl(s),
          opfsKey: s.opfsKey,
          knownBytes: s.knownBytes,
          localModelFile: null,
          voiceUrl: null,
          localVoiceFile: null,
          precision: "int8",
          threads,
          useWebGpu,
          codecDecoder,
        },
        ["ready", "download_aborted"]
      );
      progressWrap.style.display = "none";
      btnAbort.disabled = true;
      if (d.type === "download_aborted") {
        setState("no_model", "ダウンロードを中断しました");
        return;
      }
      // モデル (再) 読込で話者はリセットされるので、設定済みの声を付け直す
      if (voiceBytes || autoVoiceBytes) voiceDirty = true;
      codecDecoders = Array.isArray(d.codecDecoders) ? d.codecDecoders : ["original"];
      if (!codecDecoders.includes(codecDecoder)) log(`このモデルには codec decoder ${codecDecoder} が無いため original で合成します（蒸留 decoder は PDD モデルのみ）`);
      setState("ready", `${s.label} / ${d.kernelInfo} / 読込 ${d.totalSeconds.toFixed(1)} 秒`);
    } catch (e) {
      progressWrap.style.display = "none";
      btnAbort.disabled = true;
      log("[ERROR] " + e.message);
      setState("error", e.message);
    }
  }

  async function startWorker() {
    const kind = engineOf();
    worker = kind === "chibi" ? C.createChibiWorker() : await C.createWorker();
    workerEngine = kind;
    workerDirty = false;
    worker.onmessage = onWorkerMessage;
    worker.onerror = (e) => {
      log("[Worker Error] " + (e.message || e));
      setState("error", "Worker エラー: " + (e.message || e));
    };
  }

  // TTS Worker を破棄して 3.6 GB リニアメモリと WebGPU VRAM を解放し、OPFS にあれば standby にする
  async function unloadTts(reason = "省メモリのため") {
    if (!worker || processing || state === "loading") return false;
    if (!workerDirty && state !== "ready" && state !== "error") return false;
    try {
      worker.terminate();
    } catch {}
    if (current) {
      const c = current;
      current = null;
      c.reject(new Error(`${reason} TTS Worker を終了しました`));
    }
    await startWorker();
    const cached = await checkCached();
    setState(cached ? "standby" : "no_model", cached ? `${spec().label} / メモリ解放済み・待機中` : "");
    log(`${reason} TTS のメモリ/VRAM を解放しました (${spec().label})`);
    return true;
  }

  // 省メモリモードの排他調停: 同時に片方の Worker だけがメモリに展開されるように切替を直列化する
  function ensureExclusive(target) {
    switchChain = switchChain
      .then(async () => {
        if (!lowMemoryMode) return;
        if (target === "tts") {
          ttsWanted = true;
          try {
            await LLM.waitIdle();
            // chibi-tts は約 20 MB しか使わないので LLM と同時に置いてよい
            if (LLM.state === "ready" && !isChibi()) {
              log("省メモリ: TTS 実行のため LLM をアンロードします");
              await LLM.unload();
            }
            if (state === "standby") {
              log("省メモリ: TTS モデルを OPFS から読み込みます");
              await loadModel(false);
            }
          } finally {
            ttsWanted = false;
          }
        } else if (target === "llm") {
          await waitTtsIdle();
          if ((state === "ready" || workerDirty) && !isChibi()) {
            log("省メモリ: LLM 実行のため TTS をアンロードします");
            await unloadTts();
          }
          if (LLM.state === "standby") {
            log("省メモリ: LLM モデルを OPFS から読み込みます");
            await LLM.load(false);
          }
        }
      })
      .catch((e) => {
        log("[ERROR] 省メモリ切替失敗: " + (e && e.message ? e.message : e));
      });
    return switchChain;
  }

  async function setLowMemoryMode(enabled) {
    const next = !!enabled;
    const changed = lowMemoryMode !== next;
    lowMemoryMode = next;
    if (lowMemToggleEl) lowMemToggleEl.checked = lowMemoryMode;

  // WebGPU codec 使用オプション（既定 ON）。URL ?webgpu=1|0 があればそちらを優先、無ければ localStorage を参照
  let useWebGpu = (() => {
    const q = params.get("webgpu");
    if (q === "1" || q === "true") return true;
    if (q === "0" || q === "false") return false;
    try {
      const v = localStorage.getItem(WEBGPU_STORE_KEY);
      return v === null ? true : v !== "0";
    } catch {
      return true;
    }
  })();
  if (webGpuToggleEl) {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      webGpuToggleEl.checked = false;
      webGpuToggleEl.disabled = true;
    } else {
      webGpuToggleEl.checked = useWebGpu;
    }
  }

  // LLM WebGPU（実験的・既定 OFF）。URL ?llm_webgpu=1|0 または localStorage を参照
  let llmUseWebGpu = (() => {
    const q = params.get("llm_webgpu");
    if (q === "1" || q === "true") return true;
    if (q === "0" || q === "false") return false;
    try {
      return localStorage.getItem(LLM_WEBGPU_STORE_KEY) === "1";
    } catch {
      return false;
    }
  })();
  if (llmWebGpuToggleEl) {
    const canLlmGpu =
      typeof navigator !== "undefined" &&
      !!navigator.gpu &&
      typeof WebAssembly !== "undefined" &&
      typeof WebAssembly.Suspending === "function";
    if (!canLlmGpu) {
      llmWebGpuToggleEl.checked = false;
      llmWebGpuToggleEl.disabled = true;
      llmUseWebGpu = false;
    } else {
      llmWebGpuToggleEl.checked = llmUseWebGpu;
    }
  }
    try {
      localStorage.setItem(LOW_MEM_STORE_KEY, lowMemoryMode ? "1" : "0");
    } catch {}
    if (changed) log(`省メモリモードを ${lowMemoryMode ? "ON" : "OFF"} にしました`);
    send(statusMsg());
    if (!changed) return;
    if (lowMemoryMode) {
      // ON 切替時: 両方ロード済みならアイドル中の LLM を優先的にアンロードして即メモリ解放
      if (LLM.state === "ready") {
        await LLM.unload().catch((e) => log("[LLM][ERROR] " + e.message));
      }
    } else {
      // OFF 切替時: standby のモデルを通常通り自動ロードして常駐に戻す
      if (state === "standby") loadModel(false);
      if (LLM.state === "standby") LLM.load(false);
    }
  }

  async function setCodecDecoder(name) {
    if (!CODEC_DECODERS.includes(name)) throw new Error(`codecDecoder は ${CODEC_DECODERS.join(" / ")} のいずれかを指定してください`);
    const changed = codecDecoder !== name;
    codecDecoder = name;
    if (decoderSelectEl) decoderSelectEl.value = codecDecoder;
    try {
      localStorage.setItem(DECODER_STORE_KEY, codecDecoder);
    } catch {}
    if (changed) log(`codec decoder を ${codecDecoder} にしました${codecDecoders.includes(codecDecoder) ? "" : "（このモデルには無いため original で合成）"}`);
    // 合成ごとに worker へ渡すので、ここでは状態の更新だけ
    send(statusMsg());
  }

  async function setChibiVoice(name) {
    if (!chibiVoices.includes(name)) throw new Error(`chibiVoice は ${chibiVoices.join(" / ")} のいずれかを指定してください`);
    const changed = chibiVoice !== name;
    chibiVoice = name;
    if (chibiVoiceSelectEl) chibiVoiceSelectEl.value = chibiVoice;
    try {
      localStorage.setItem(CHIBI_VOICE_STORE_KEY, chibiVoice);
    } catch {}
    if (changed) log(`chibi-tts の声を ${chibiVoice} にしました`);
    // 合成ごとに worker へ渡すので、ここでは状態の更新だけ
    send(statusMsg());
  }

  async function setUseWebGpu(enabled) {
    const next = !!enabled;
    const changed = useWebGpu !== next;
    useWebGpu = next;
    if (webGpuToggleEl && !webGpuToggleEl.disabled) webGpuToggleEl.checked = useWebGpu;
    try {
      localStorage.setItem(WEBGPU_STORE_KEY, useWebGpu ? "1" : "0");
    } catch {}
    if (changed) log(`WebGPU codec オプションを ${useWebGpu ? "ON" : "OFF"} にしました`);
    if (worker && state === "ready" && !processing && !current) {
      await callWorker({ type: "set_webgpu", useWebGpu }, ["webgpu_updated"]).catch((e) =>
        log("[WebGPU][WARN] 動的切替失敗: " + e.message)
      );
    }
    send(statusMsg());
  }

  // wasm が abort（主にメモリ不足）すると、その Worker は以後応答しなくなる。
  // Worker を作り直してモデルを OPFS から読み直し（数秒）、声色も付け直す
  const isFatal = (msg) => /unreachable|Aborted|RuntimeError|out of memory|Cannot enlarge memory/i.test(String(msg || ""));
  async function restartWorker(reason) {
    log("[WARN] 合成エンジンを再起動します: " + reason);
    // 先に loading にして、再起動中に届いた要求を待ち行列に留める（新しい Worker の初期化と競合させない）
    setState("loading", "合成エンジンを再起動中");
    try {
      worker.terminate();
    } catch {}
    if (current) {
      const c = current;
      current = null;
      c.reject(new Error("Worker を再起動しました"));
    }
    await startWorker();
    await loadModel(false); // ready になると pump() が再開する（声色は loadModel 内で付け直し指定）
  }

  // 1 回の合成に渡す最大文字数。長い文はメモリ（固定 3.6 GB）を使い切って wasm が落ちるため、
  // 句読点で区切って順に合成し、PCM をつなげて 1 件の結果として返す（実測: 声色ありで約 80 字、なしで約 110 字から失敗）
  const MAX_SYNTH_CHARS = 60;
  function splitForSynth(text) {
    const out = [];
    let rest = text;
    while (rest.length > MAX_SYNTH_CHARS) {
      const head = rest.slice(0, MAX_SYNTH_CHARS);
      let cut = -1;
      for (const re of [/[。！？!?]/g, /[、，,；;：:]/g, /[\s」』）)]/g]) {
        let m;
        while ((m = re.exec(head))) if (m.index >= MAX_SYNTH_CHARS / 3) cut = m.index + 1;
        if (cut > 0) break;
      }
      if (cut <= 0) cut = MAX_SYNTH_CHARS;
      out.push(rest.slice(0, cut));
      rest = rest.slice(cut);
    }
    if (rest.trim()) out.push(rest);
    return out;
  }

  // ---- 声色参照 (.voice.gguf)。画面には出さず API (set_voice) からのみ設定する ----
  let voiceBytes = null; // 利用者が明示指定した声（null = 指定なし）
  let autoVoiceBytes = null; // 声色未指定時に最初の合成から自動生成して固定した声
  let voiceDirty = false; // worker へ未反映
  const voiceReplies = []; // 反映後に結果を返す set_voice の id

  async function applyVoiceIfNeeded() {
    if (!voiceDirty) return;
    voiceDirty = false;
    const replies = voiceReplies.splice(0);
    const active = voiceBytes || autoVoiceBytes;
    try {
      await callWorker({ type: "load_voice", voiceBytes: active }, ["voice_loaded"]);
      log(active ? `声色参照を適用しました (${active.byteLength} bytes)` : "声色参照を解除しました");
      for (const r of replies) send(withClient({ type: "voice_result", id: r.id, ok: true, applied: true }, r.clientId));
    } catch (e) {
      log("[ERROR] 声色参照の適用に失敗: " + e.message);
      voiceBytes = null; // 不正な声は破棄して話者なしで続ける
      autoVoiceBytes = null;
      for (const r of replies) send(withClient({ type: "error", id: r.id, code: "bad_voice", message: e.message }, r.clientId));
    }
  }

  // 参照音声 (WAV) から .voice.gguf を作る。作った声はそのまま適用される（以後の合成に効く）
  async function makeVoice(q) {
    lastTextEl.textContent = "参照音声から声色を作成中";
    try {
      const r = await callWorker(
        { type: "make_voice", wavBytes: new Uint8Array(q.wav), fileName: "ref.wav", normalizeLufs: q.normalizeLufs !== false },
        ["voice_created"]
      );
      const data = r.voiceBytes.buffer.slice(r.voiceBytes.byteOffset, r.voiceBytes.byteOffset + r.voiceBytes.byteLength);
      // モデル再読込後に付け直す用。作成中に届いた set_voice はこの後の applyVoiceIfNeeded で反映・返信する
      if (!voiceDirty) {
        voiceBytes = data.slice(0);
        autoVoiceBytes = null;
      }
      send(withClient({ type: "voice_made", id: q.id, data, tookSeconds: r.tookSeconds }, q.clientId), [data]);
    } catch (e) {
      send(withClient({ type: "error", id: q.id, code: "bad_voice", message: e.message }, q.clientId));
      if (isFatal(e.message)) throw e; // pump 側で Worker を再起動する
    }
  }

  async function pump() {
    if (processing || state !== "ready") return;
    processing = true;
    try {
      await applyVoiceIfNeeded();
      while (queue.length && state === "ready") {
        await applyVoiceIfNeeded();
        const q = queue.shift();
        if (!q) break;
        updateStats();
        if (q.kind === "make_voice") {
          try {
            await makeVoice(q);
          } catch (e) {
            processing = false;
            restartWorker(e.message).catch((err) => setState("error", "再起動に失敗: " + err.message));
            return;
          }
          continue;
        }
        lastTextEl.textContent = "合成中: " + q.text.slice(0, 80);
        try {
          const parts = [];
          let sampleRate = 0;
          const stats = { audio: 0, took: 0, rtfx: 0, pieces: 0 };
          const pieces = splitForSynth(q.text);
          let exportedVoice = null;
          let captionCaptured = false;
          for (let pi = 0; pi < pieces.length; pi++) {
            const piece = pieces[pi];
            // テスト再生時の声色生成（saveVoiceFromCaption）: 既存の話者参照を一旦外し、1 ピース目を生成→.voice.gguf 化して即固定
            // （キャプション指定あり・なし両対応）
            const wantCaptionVoice = !!(q.saveVoiceFromCaption && !captionCaptured);
            if (wantCaptionVoice && (voiceBytes || autoVoiceBytes)) {
              await callWorker({ type: "load_voice", voiceBytes: null }, ["voice_loaded"]);
            }
            // 声色未指定かつキャプション未指定で lockVoice が有効な場合、最初の合成から声色を自動生成して固定する
            const wantAutoVoice = !!(q.lockVoice && !voiceBytes && !autoVoiceBytes && !q.voiceCaption);
            const useSeed = wantAutoVoice ? (((Math.random() * 0x7fffffff) | 0) + 1) : (q.seed >>> 0);
            const r = await callWorker(
              {
                type: "synthesize",
                text: piece,
                style: q.style || "",
                voiceCaption: captionCaptured ? "" : (q.voiceCaption || ""),
                seed: useSeed,
                steps: q.steps | 0,
                threads,
                codecDecoder,
                chibiVoice,
                exportVoice: wantCaptionVoice || wantAutoVoice,
              },
              ["result"]
            );
            if (wantCaptionVoice && r.voiceBytes && r.voiceBytes.byteLength > 0) {
              const vb = r.voiceBytes.buffer.slice(r.voiceBytes.byteOffset, r.voiceBytes.byteOffset + r.voiceBytes.byteLength);
              voiceBytes = vb.slice(0);
              autoVoiceBytes = null;
              exportedVoice = vb;
              captionCaptured = true;
              await callWorker({ type: "load_voice", voiceBytes }, ["voice_loaded"]);
              log(`${q.voiceCaption ? "キャプション" : "テスト再生"}から .voice.gguf を生成・適用しました (${voiceBytes.byteLength} bytes, seed=${useSeed})`);
            } else if (wantAutoVoice && r.voiceBytes && r.voiceBytes.byteLength > 0 && ((r.stats && r.stats.audio >= 0.8) || pi === pieces.length - 1)) {
              autoVoiceBytes = r.voiceBytes.buffer.slice(r.voiceBytes.byteOffset, r.voiceBytes.byteOffset + r.voiceBytes.byteLength);
              try {
                await callWorker({ type: "load_voice", voiceBytes: autoVoiceBytes }, ["voice_loaded"]);
                log(`声色未指定のためランダム声色を自動固定しました (${autoVoiceBytes.byteLength} bytes, seed=${useSeed})`);
              } catch (ve) {
                log("[WARN] 自動声色の固定に失敗: " + ve.message);
                autoVoiceBytes = null;
              }
            }
            parts.push(r.pcm);
            sampleRate = r.sampleRate;
            stats.audio += r.stats.audio || 0;
            stats.took += r.stats.took || 0;
            stats.pieces++;
          }
          stats.rtfx = stats.took > 0 ? stats.audio / stats.took : 0;
          let pcm = parts[0];
          if (parts.length > 1) {
            pcm = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
            let o = 0;
            for (const p of parts) {
              pcm.set(p, o);
              o += p.length;
            }
          }
          doneCount++;
          const transfer = [pcm.buffer];
          const resMsg = { type: "result", id: q.id, jobId: q.jobId, pcm, sampleRate, stats };
          if (exportedVoice) {
            resMsg.voiceBytes = exportedVoice;
            transfer.push(exportedVoice);
          }
          send(withClient(resMsg, q.clientId), transfer);
        } catch (e) {
          send(withClient({ type: "error", id: q.id, jobId: q.jobId, code: "synth_failed", message: e.message }, q.clientId));
          if (isFatal(e.message)) {
            processing = false;
            restartWorker(e.message).catch((err) => setState("error", "再起動に失敗: " + err.message));
            return;
          }
        }
        updateStats();
      }
      await applyVoiceIfNeeded(); // 最後の処理中に届いた set_voice の取りこぼし防止
    } finally {
      processing = false;
      lastTextEl.textContent = "";
      notifyTtsIdle();
      if (lowMemoryMode && LLM.queued > 0) LLM.resumePump();
    }
  }

  // ---- LLM の表示 ----
  const LLM_LABELS = {
    init: "初期化中...",
    unavailable: "利用不可",
    no_model: "未取得（「要約用 LLM を読み込む」を押してください）",
    standby: "待機中（省メモリ・要求時に自動読込）",
    loading: "読み込み中...",
    ready: "準備完了",
    busy: "生成中...",
    error: "エラー",
  };
  function onLlmChange(progress) {
    const pw = $("llm-progress-wrap");
    if (progress && progress.type === "progress") {
      pw.style.display = "block";
      $("llm-progress").max = progress.total || 1;
      $("llm-progress").value = progress.loaded || 0;
      $("llm-progress-text").textContent = progress.total
        ? `${progress.phase} ${(progress.loaded / 1048576).toFixed(0)} / ${(progress.total / 1048576).toFixed(0)} MiB`
        : progress.phase;
      $("btn-llm-abort").disabled = !progress.abortable;
      return;
    }
    const st = LLM.state;
    const el = $("llm-state");
    el.textContent = LLM_LABELS[st] || st;
    el.className = st === "ready" ? "ready" : st === "error" || st === "unavailable" ? "err" : st === "init" || st === "standby" ? "" : "busy";
    $("llm-detail").textContent = LLM.info || "";
    $("btn-llm-load").disabled = !["no_model", "standby", "error"].includes(st);
    $("llm-model-select").disabled = !["no_model", "standby", "ready", "error", "unavailable"].includes(st);
    $("llm-model-select").value = LLM.model.id;
    renderLlmNote();
    const btnLlmDel = $("btn-llm-delete");
    if (btnLlmDel) btnLlmDel.disabled = !["ready", "standby", "error"].includes(st);
    const btnLlmUnload = $("btn-llm-unload");
    if (btnLlmUnload) btnLlmUnload.disabled = !["ready", "error"].includes(st);
    const btnLlmTestRun = $("btn-llm-test-run");
    if (btnLlmTestRun) btnLlmTestRun.disabled = llmTestRunning || !["ready", "standby"].includes(st);
    const btnLlmTestStop = $("btn-llm-test-stop");
    if (btnLlmTestStop) btnLlmTestStop.disabled = !llmTestRunning;
    if (st !== "loading") {
      pw.style.display = "none";
      $("btn-llm-abort").disabled = true;
    }
    send(statusMsg());
  }
  // エンジンページ内での LLM 動作確認テスト UI
  let llmTestRunning = false;
  let llmTestSeq = 0;
  {
    const inp = $("llm-test-input");
    const btnRun = $("btn-llm-test-run");
    const btnStop = $("btn-llm-test-stop");
    const statusOut = $("llm-test-status");
    const outEl = $("llm-test-output");
    if (inp && btnRun && btnStop && statusOut && outEl) {
      const setTestBusy = (busy) => {
        llmTestRunning = busy;
        btnRun.disabled = busy || !["ready", "standby"].includes(LLM.state);
        btnStop.disabled = !busy;
      };
      btnRun.addEventListener("click", () => {
        const user = inp.value.trim();
        if (!user || llmTestRunning) return;
        const jobId = `engine-ui-test-${++llmTestSeq}`;
        setTestBusy(true);
        statusOut.textContent = "実行中...";
        outEl.style.display = "block";
        outEl.textContent = "";
        const t0 = performance.now();
        LLM.generate(
          { id: jobId, jobId, clientId: "__engine_ui__", user, maxTokens: 512, priority: "high", split: "line" },
          {
            prefill: (done, total, reused) => {
              const pct = Math.round((done / Math.max(1, total)) * 100);
              statusOut.textContent = `prefill ${done}/${total} tok (${pct}%${reused ? `, 再利用 ${reused}` : ""})`;
            },
            line: (_idx, text) => {
              outEl.textContent += (outEl.textContent ? "\n" : "") + text;
              outEl.scrollTop = outEl.scrollHeight;
            },
            done: (fullText, stats) => {
              setTestBusy(false);
              outEl.textContent = fullText.trim();
              const wall = (performance.now() - t0) / 1000;
              const pps = stats && stats.prompt_s > 0 ? (stats.n_prompt / stats.prompt_s).toFixed(1) : "-";
              const tps = stats && stats.gen_s > 0 ? (stats.n_gen / stats.gen_s).toFixed(1) : "-";
              statusOut.textContent = `完了 (${wall.toFixed(1)} 秒 / prefill ${stats.n_prompt} tok ${pps} tok/s / 生成 ${stats.n_gen} tok ${tps} tok/s)`;
            },
            error: (_code, message) => {
              setTestBusy(false);
              statusOut.textContent = `エラー: ${message}`;
            },
          }
        );
      });
      btnStop.addEventListener("click", () => {
        if (!llmTestRunning) return;
        LLM.cancel(`engine-ui-test-${llmTestSeq}`, "__engine_ui__");
        setTestBusy(false);
        statusOut.textContent = "停止しました";
      });
    }
  }

  // LLM の選択肢とライセンス表示
  function renderLlmNote() {
    const M = LLM.model;
    const note = $("llm-model-note");
    note.textContent = `約 ${M.sizeGb} GB・ライセンス: `;
    const a = document.createElement("a");
    a.href = M.licenseUrl;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    a.textContent = M.license;
    note.appendChild(a);
  }
  {
    const sel = $("llm-model-select");
    for (const m of LLM.models) {
      const o = document.createElement("option");
      o.value = m.id;
      o.textContent = `${m.label}（約 ${m.sizeGb} GB）`;
      sel.appendChild(o);
    }
    sel.value = LLM.model.id;
    renderLlmNote();
    sel.addEventListener("change", () => {
      LLM.selectModel(sel.value).catch((e) => {
        log("[LLM][ERROR] " + e.message);
        sel.value = LLM.model.id;
      });
    });
  }
  $("btn-llm-load").addEventListener("click", async () => {
    const M = LLM.model;
    if (LLM.state !== "standby") {
      if (!window.confirm(`要約用 LLM（${M.label}）を読み込みます。\n未取得の場合は約 ${M.sizeGb} GB をダウンロードしてブラウザ内 (OPFS) に保存します。続行しますか？`)) return;
    }
    if (lowMemoryMode && (state === "ready" || workerDirty)) {
      await waitTtsIdle();
      await unloadTts();
    }
    LLM.load(true);
  });
  $("btn-llm-abort").addEventListener("click", () => LLM.abortDownload());
  if ($("btn-llm-unload")) {
    $("btn-llm-unload").addEventListener("click", () => {
      LLM.unload("手動操作により").catch((e) => log("[LLM][ERROR] メモリ/VRAM 解放失敗: " + e.message));
    });
  }
  const btnLlmDelete = $("btn-llm-delete");
  if (btnLlmDelete) {
    btnLlmDelete.addEventListener("click", () => {
      const M = LLM.model;
      if (!window.confirm(`要約用 LLM（${M.label}）をブラウザ内 (OPFS) から削除しますか？\n次回利用時は再ダウンロード（約 ${M.sizeGb} GB）が必要です。`)) return;
      LLM.deleteModel().catch((e) => log("[LLM][ERROR] モデル削除失敗: " + e.message));
    });
  }

  // ---- 外部 API ----
  window.addEventListener("message", (ev) => {
    if (ev.source !== window) return;
    const m = ev.data;
    if (!m || m.channel !== "irodori-client") return;
    const clientId = typeof m.clientId === "string" && m.clientId ? m.clientId : undefined;
    if (m.type === "hello" || m.type === "status") {
      send(statusMsg());
    } else if (m.type === "synthesize") {
      const text = String(m.text || "").trim();
      if (!text) {
        send(withClient({ type: "error", id: m.id, jobId: m.jobId, code: "bad_request", message: "text が空です" }, clientId));
        return;
      }
      if (state === "no_model" || state === "no_coi" || state === "error") {
        send(withClient({ type: "error", id: m.id, jobId: m.jobId, code: state, message: stateEl.textContent }, clientId));
        return;
      }
      queue.push({
        id: m.id,
        jobId: m.jobId,
        clientId,
        text,
        style: typeof m.style === "string" ? m.style.trim() : "",
        voiceCaption: typeof m.voiceCaption === "string" ? m.voiceCaption.trim() : "",
        lockVoice: !!m.lockVoice,
        saveVoiceFromCaption: !!m.saveVoiceFromCaption,
        seed: m.seed || 0,
        steps: m.steps || 0,
      });
      updateStats();
      if (lowMemoryMode && (state === "standby" || LLM.state === "ready" || LLM.state === "busy" || LLM.state === "loading")) {
        ensureExclusive("tts").then(() => pump());
      } else if (state === "standby") {
        loadModel(false).then(() => pump());
      } else {
        pump();
      }
    } else if (m.type === "podcast") {
      // ページ本文を LLM で要約し、ポッドキャスト風の原稿を 1 文ずつ返す（音声合成は呼び出し側が synthesize で行う）
      const text = String(m.text || "").trim();
      if (!text) {
        send(withClient({ type: "error", id: m.id, jobId: m.jobId, code: "bad_request", message: "text が空です" }, clientId));
        return;
      }
      lastTextEl.textContent = "原稿生成中: " + String(m.title || text).slice(0, 80);
      LLM.podcast(
        { id: m.id, jobId: m.jobId, clientId, title: String(m.title || ""), text },
        {
          prefill: (done, total, reused) => {
            if (!processing) lastTextEl.textContent = `LLM 読込中 ${done} / ${total} tok (${Math.round((done / Math.max(1, total)) * 100)}%)`;
            send(withClient({ type: "llm_prefill", id: m.id, jobId: m.jobId, done, total, reused }, clientId));
          },
          sentence: (index, s) => send(withClient({ type: "script_sentence", id: m.id, jobId: m.jobId, index, text: s }, clientId)),
          done: (full, stats) => send(withClient({ type: "script_done", id: m.id, jobId: m.jobId, text: full, stats }, clientId)),
          error: (code, message) => send(withClient({ type: "error", id: m.id, jobId: m.jobId, code, message }, clientId)),
        }
      );
    } else if (m.type === "llm_generate") {
      // 汎用プロンプト生成（1 行または 1 文ごとに llm_line、完了時に llm_done を返す）。
      // user（ユーザー発話のみ。テンプレートはエンジンが付ける）か prompt（テンプレート込み）のどちらか。検証は LLM.generate で行う
      if (!processing) lastTextEl.textContent = "LLM 生成中...";
      LLM.generate(
        {
          id: m.id,
          jobId: m.jobId,
          clientId,
          user: m.user,
          prompt: m.prompt,
          sampling: m.sampling,
          maxTokens: m.maxTokens,
          priority: m.priority,
          split: m.split,
        },
        {
          prefill: (done, total, reused) => {
            if (!processing) lastTextEl.textContent = `LLM 読込中 ${done} / ${total} tok (${Math.round((done / Math.max(1, total)) * 100)}%)`;
            send(withClient({ type: "llm_prefill", id: m.id, jobId: m.jobId, done, total, reused }, clientId));
          },
          line: (index, text) => send(withClient({ type: "llm_line", id: m.id, jobId: m.jobId, index, text }, clientId)),
          done: (text, stats) => {
            if (!processing && lastTextEl.textContent === "LLM 生成中...") lastTextEl.textContent = "";
            send(withClient({ type: "llm_done", id: m.id, jobId: m.jobId, text, stats }, clientId));
          },
          error: (code, message) => {
            if (!processing && lastTextEl.textContent === "LLM 生成中...") lastTextEl.textContent = "";
            send(withClient({ type: "error", id: m.id, jobId: m.jobId, code, message }, clientId));
          },
        }
      );
    } else if (m.type === "set_voice") {
      // 声色参照 gguf を設定（data: ArrayBuffer / null で解除）。以後の synthesize 全件に効く
      const data = m.data == null ? null : m.data instanceof ArrayBuffer ? m.data : ArrayBuffer.isView(m.data) ? m.data.buffer : undefined;
      if (data === undefined || (data && (data.byteLength === 0 || data.byteLength > 64 * 1048576))) {
        send(withClient({ type: "error", id: m.id, code: "bad_request", message: "data は 64 MiB 以下の ArrayBuffer か null です" }, clientId));
        return;
      }
      voiceBytes = data;
      autoVoiceBytes = null;
      voiceDirty = true;
      if (state === "ready") {
        voiceReplies.push({ id: m.id, clientId });
        pump();
      } else {
        // モデル読込後に適用される
        send(withClient({ type: "voice_result", id: m.id, ok: true, applied: false }, clientId));
      }
    } else if (m.type === "make_voice") {
      // 参照音声（WAV。16/24/32-bit PCM か 32-bit float、最長はモデルの上限 120 秒）から .voice.gguf を作る
      const wav = m.wav instanceof ArrayBuffer ? m.wav : ArrayBuffer.isView(m.wav) ? m.wav.buffer : null;
      if (!wav || wav.byteLength < 44 || wav.byteLength > 64 * 1048576) {
        send(withClient({ type: "error", id: m.id, code: "bad_request", message: "wav は 64 MiB 以下の ArrayBuffer です" }, clientId));
        return;
      }
      if (state === "no_model" || state === "no_coi" || state === "error") {
        send(withClient({ type: "error", id: m.id, code: state, message: stateEl.textContent }, clientId));
        return;
      }
      queue.push({ kind: "make_voice", id: m.id, clientId, wav, normalizeLufs: m.normalizeLufs });
      updateStats();
      if (lowMemoryMode && (state === "standby" || LLM.state === "ready" || LLM.state === "busy" || LLM.state === "loading")) {
        ensureExclusive("tts").then(() => pump());
      } else if (state === "standby") {
        loadModel(false).then(() => pump());
      } else {
        pump();
      }
    } else if (m.type === "set_config") {
      const hasLowMem = typeof m.lowMemoryMode === "boolean";
      const hasWebGpu = typeof m.useWebGpu === "boolean";
      const hasDecoder = typeof m.codecDecoder === "string";
      const hasChibiVoice = typeof m.chibiVoice === "string";
      if (!hasLowMem && !hasWebGpu && !hasDecoder && !hasChibiVoice) {
        send(withClient({ type: "error", id: m.id, code: "bad_request", message: "lowMemoryMode / useWebGpu（boolean）または codecDecoder / chibiVoice（文字列）を指定してください" }, clientId));
        return;
      }
      if (hasChibiVoice && !chibiVoices.includes(m.chibiVoice)) {
        send(withClient({ type: "error", id: m.id, code: "bad_request", message: `chibiVoice は ${chibiVoices.join(" / ")} のいずれかを指定してください` }, clientId));
        return;
      }
      if (hasDecoder && !CODEC_DECODERS.includes(m.codecDecoder)) {
        send(withClient({ type: "error", id: m.id, code: "bad_request", message: `codecDecoder は ${CODEC_DECODERS.join(" / ")} のいずれかを指定してください` }, clientId));
        return;
      }
      Promise.resolve()
        .then(() => (hasLowMem ? setLowMemoryMode(m.lowMemoryMode) : null))
        .then(() => (hasWebGpu ? setUseWebGpu(m.useWebGpu) : null))
        .then(() => (hasDecoder ? setCodecDecoder(m.codecDecoder) : null))
        .then(() => (hasChibiVoice ? setChibiVoice(m.chibiVoice) : null))
        .then(() => send(withClient({ type: "config_result", id: m.id, ok: true, lowMemoryMode, useWebGpu, codecDecoder, chibiVoice }, clientId)))
        .catch((e) => send(withClient({ type: "error", id: m.id, code: "error", message: e.message }, clientId)));
    } else if (m.type === "set_model") {
      const modelId = typeof m.modelId === "string" && Object.hasOwn(C.MODELS, m.modelId) ? m.modelId : "";
      if (!modelId) {
        send(withClient({ type: "error", id: m.id, code: "bad_request", message: `modelId は ${Object.keys(C.MODELS).join(" / ")} のいずれかを指定してください` }, clientId));
        return;
      }
      if (!C.modelAvailable(C.MODELS[modelId])) {
        send(withClient({ type: "error", id: m.id, code: "unavailable", message: `${modelId} はこの配信では取得先が未設定です` }, clientId));
        return;
      }
      if (state === "loading" || !worker) {
        send(withClient({ type: "error", id: m.id, code: "busy", message: "エンジンが初期化または読み込み中です" }, clientId));
        return;
      }
      if (modelSelectEl.value === modelId && state === "ready") {
        send(withClient({ type: "model_result", id: m.id, ok: true, modelId, state }, clientId));
        return;
      }
      switchModel(modelId)
        .then(() => send(withClient({ type: "model_result", id: m.id, ok: true, modelId, state }, clientId)))
        .catch((e) => send(withClient({ type: "error", id: m.id, code: "error", message: e.message }, clientId)));
    } else if (m.type === "embed") {
      requestEmbed(m, clientId);
    } else if (m.type === "cancel") {
      LLM.cancel(m.jobId, clientId);
      // 指定 jobId（省略時は全件。clientId 指定時はそのクライアント分のみ）の待ち行列を破棄する。実行中の合成 1 文は止められない。
      for (let i = queue.length - 1; i >= 0; i--) {
        if (clientId !== undefined && queue[i].clientId !== clientId) continue;
        if (m.jobId === undefined || queue[i].jobId === m.jobId) queue.splice(i, 1);
      }
      updateStats();
    }
  });

  btnLoad.addEventListener("click", async () => {
    const s = spec();
    if (state !== "standby") {
      if (!window.confirm(`モデル ${s.label} を読み込みます。\n未取得の場合は${C.sizeText ? C.sizeText(s) : `約 ${s.sizeGb} GB`}をダウンロードしてブラウザ内 (OPFS) に保存します。続行しますか？`)) return;
    }
    if (lowMemoryMode && LLM.state === "ready" && !isChibi()) {
      await LLM.waitIdle();
      await LLM.unload();
    }
    loadModel(true);
  });
  if (lowMemToggleEl) {
    lowMemToggleEl.addEventListener("change", () => {
      setLowMemoryMode(lowMemToggleEl.checked).catch((e) => log("[ERROR] 省メモリ設定切替失敗: " + e.message));
    });
  }
  if (decoderSelectEl) {
    decoderSelectEl.addEventListener("change", () => {
      setCodecDecoder(decoderSelectEl.value).catch((e) => log("[ERROR] codec decoder 切替失敗: " + e.message));
    });
  }
  if (webGpuToggleEl) {
    webGpuToggleEl.addEventListener("change", () => {
      setUseWebGpu(webGpuToggleEl.checked).catch((e) => log("[ERROR] WebGPU 設定切替失敗: " + e.message));
    });
  }
  if (llmWebGpuToggleEl) {
    llmWebGpuToggleEl.addEventListener("change", () => {
      llmUseWebGpu = !!llmWebGpuToggleEl.checked;
      try { localStorage.setItem(LLM_WEBGPU_STORE_KEY, llmUseWebGpu ? "1" : "0"); } catch {}
      log(`[LLM] 実験的 WebGPU オプションを ${llmUseWebGpu ? "ON" : "OFF"} にしました`);
      if (LLM.setUseWebGpu) {
        LLM.setUseWebGpu(llmUseWebGpu).catch((e) => log("[LLM][WARN] WebGPU 切替失敗: " + e.message));
      }
    });
  }
  if (btnUnload) {
    btnUnload.addEventListener("click", () => {
      unloadTts("手動操作により").catch((e) => log("[ERROR] TTS メモリ/VRAM 解放失敗: " + e.message));
    });
  }
  btnAbort.addEventListener("click", () => {
    btnAbort.disabled = true;
    worker.postMessage({ type: "abort_download" });
  });
  async function deleteModel() {
    if (!worker || state === "loading" || processing) return;
    const s = spec();
    setState("loading", `${s.label} を削除中...`);
    try {
      await callWorker({ type: "clear_opfs", opfsKey: s.opfsKey }, ["opfs_status"]);
      try {
        worker.terminate();
      } catch {}
      autoVoiceBytes = null;
      await startWorker();
      log(`モデルを削除しました: ${s.label}`);
      setState("no_model", `${s.label} を削除しました`);
    } catch (e) {
      log("[ERROR] モデル削除失敗: " + e.message);
      setState("error", e.message);
    }
  }
  if (btnDelete) {
    btnDelete.addEventListener("click", () => {
      const s = spec();
      if (!window.confirm(`TTS モデル（${s.label}）をブラウザ内 (OPFS) から削除しますか？\n次回利用時は再ダウンロード（${C.sizeText ? C.sizeText(s) : `約 ${s.sizeGb} GB`}）が必要です。`)) return;
      deleteModel();
    });
  }
  async function switchModel(modelId) {
    if (state === "loading" || !worker) return;
    const wasStandby = state === "standby";
    modelSelectEl.value = modelId;
    renderChibiVoice();
    autoVoiceBytes = null;
    // Irodori と chibi は別の Worker で動くので、種類が替わるなら先に Worker を作り直す（OPFS の確認も新しい Worker で行う）
    if (workerEngine !== engineOf()) {
      try {
        worker.terminate();
      } catch {}
      if (current) {
        const c = current;
        current = null;
        c.reject(new Error("モデル切替のため Worker を再起動しました"));
      }
      await startWorker();
    }
    if (await checkCached()) {
      if (lowMemoryMode && wasStandby) {
        setState("standby", `${spec().label} / 省メモリ待機中`);
        return;
      }
      if (lowMemoryMode && !isChibi() && (LLM.state === "ready" || LLM.state === "busy" || LLM.state === "loading")) {
        await LLM.waitIdle();
        if (LLM.state === "ready") await LLM.unload();
      }
      await loadModel(false);
    } else {
      if (workerDirty) {
        try {
          worker.terminate();
        } catch {}
        await startWorker();
      }
      setState("no_model");
    }
  }
  if (chibiVoiceSelectEl) {
    chibiVoiceSelectEl.addEventListener("change", () => {
      setChibiVoice(chibiVoiceSelectEl.value).catch((e) => log("[ERROR] chibi の声の切替失敗: " + e.message));
    });
  }
  modelSelectEl.addEventListener("change", () => {
    switchModel(modelSelectEl.value).catch((e) => log("[ERROR] モデル切替失敗: " + e.message));
  });

  // ループバック (127.x.x.x / localhost / [::1]) で配信されているか
  const IS_LOCAL_HOST = /^(127(\.\d{1,3}){3}|localhost|\[::1\])$/.test(location.hostname);

  async function boot() {
    // 第三者サイトの iframe に埋め込まれての誤操作誘導（クリックジャッキング）や
    // 資源消費を防ぐため、トップレベル以外では起動しない
    if (window.top !== window) {
      setState("error", "iframe 内では動作しません。engine.html を直接開いてください");
      return;
    }
    const isolated = await C.ensureCrossOriginIsolation(log);
    if (!isolated) {
      if (window.crossOriginIsolated !== true) setState("no_coi", "HTTPS か localhost で、COOP/COEP 付きで配信してください");
      return;
    }
    C.markUnavailableModels(modelSelectEl);
    const qModel = params.get("model");
    if (qModel && Object.hasOwn(C.MODELS, qModel) && C.modelAvailable(C.MODELS[qModel])) modelSelectEl.value = qModel;
    renderChibiVoice();
    try {
      await startWorker();
    } catch (e) {
      setState("error", "Worker 初期化エラー: " + e.message);
      return;
    }
    // 要約用 LLM（別 Worker）。通常は OPFS にあれば自動ロード、省メモリモード時は standby で待機
    LLM.init({
      log,
      onChange: onLlmChange,
      autoload: params.get("autoload") === "1" && IS_LOCAL_HOST,
      skipAutoload: lowMemoryMode && !(params.get("autoload") === "1" && IS_LOCAL_HOST),
      useWebGpu: llmUseWebGpu,
      beforeRun: () => (lowMemoryMode ? ensureExclusive("llm") : Promise.resolve()),
      shouldYield: () => lowMemoryMode && ttsWanted,
    });
    // OPFS に保存済みなら自動ロード（通信なし）。省メモリモード時は standby で待機し、最初の要求時にロードする。
    // ?autoload=1 は未取得でも確認なしでダウンロードする開発・自動テスト用のため、ローカルホスト配信時のみ有効
    // （公開サイトで有効だと、第三者がリンクを踏ませるだけで訪問者に 1.65 GB を取得させられる）
    if (await checkCached()) {
      if (lowMemoryMode) setState("standby", `${spec().label} / 省メモリ待機中`);
      else loadModel(false);
    } else if (params.get("autoload") === "1" && IS_LOCAL_HOST) {
      loadModel(true);
    } else {
      if (params.get("autoload") === "1") log("autoload=1 はローカルホストでのみ有効です（無視しました）");
      setState("no_model");
    }
    if (worker) worker.postMessage({ type: "probe_webgpu" });
  }

  // ---- 文章のベクトル化（embed。拡張のページ内検索が使う） ----
  // TTS / LLM とは別の Worker で、最初の要求のときに起動する（モデル約 44 MB も未取得ならそのとき取得する）。
  // しばらく使わなければ Worker を終了してメモリを空ける
  const EMBED_IDLE_MS = 5 * 60 * 1000;
  const EMBED_MAX_TEXTS = 4000;
  const EMBED_MAX_CHARS = 2000; // 1 件の最大文字数（Worker 側でも 512 トークンで切る）
  const embedStateEl = $("embed-state");
  const embedJobs = new Map(); // 内部 id -> { id, clientId }
  let embedWorker = null;
  let embedSeq = 0;
  let embedTimer = null;

  function setEmbedState(text) {
    if (embedStateEl) embedStateEl.textContent = text;
  }

  function stopEmbedWorker() {
    clearTimeout(embedTimer);
    if (embedWorker) embedWorker.terminate();
    embedWorker = null;
  }

  function failEmbedJobs(message) {
    for (const j of embedJobs.values()) send(withClient({ type: "error", id: j.id, code: "embed_failed", message }, j.clientId));
    embedJobs.clear();
  }

  function startEmbedWorker() {
    embedWorker = C.createEmbedWorker();
    embedWorker.onmessage = (ev) => {
      const d = ev.data;
      if (d.type === "log") {
        log(d.message);
        return;
      }
      const j = embedJobs.get(d.id);
      if (!j) return;
      if (d.type === "progress") {
        if (d.phase === "download") setEmbedState(`モデル取得中 ${(d.done / 1048576).toFixed(0)} / ${(d.total / 1048576).toFixed(0)} MiB`);
        send(withClient({ type: "embed_progress", id: j.id, phase: d.phase, done: d.done, total: d.total }, j.clientId));
        return;
      }
      embedJobs.delete(d.id);
      if (d.type === "embedded") {
        setEmbedState("準備完了");
        send(withClient({ type: "embed_result", id: j.id, vectors: d.vectors, dim: d.dim }, j.clientId), [d.vectors.buffer]);
      } else {
        setEmbedState("エラー: " + d.message);
        log("[ERROR] embed: " + d.message);
        send(withClient({ type: "error", id: j.id, code: "embed_failed", message: d.message }, j.clientId));
      }
      if (!embedJobs.size) {
        clearTimeout(embedTimer);
        embedTimer = setTimeout(() => {
          stopEmbedWorker();
          setEmbedState("待機中（次の検索で読み込みます）");
        }, EMBED_IDLE_MS);
      }
    };
    embedWorker.onerror = (e) => {
      const message = "検索用 Worker のエラー: " + (e.message || "起動できませんでした");
      log("[ERROR] " + message);
      setEmbedState(message);
      stopEmbedWorker();
      failEmbedJobs(message);
    };
  }

  function requestEmbed(m, clientId) {
    const texts = Array.isArray(m.texts) ? m.texts : [];
    if (!texts.length || texts.length > EMBED_MAX_TEXTS || !texts.every((t) => typeof t === "string" && t.trim()) || !["query", "document"].includes(m.kind)) {
      send(withClient({ type: "error", id: m.id, code: "bad_request", message: `texts（空でない文字列 1〜${EMBED_MAX_TEXTS} 件）と kind（"query" / "document"）を指定してください` }, clientId));
      return;
    }
    if (window.crossOriginIsolated !== true) {
      send(withClient({ type: "error", id: m.id, code: "no_coi", message: "エンジンページが crossOriginIsolated ではありません" }, clientId));
      return;
    }
    clearTimeout(embedTimer);
    if (!embedWorker) startEmbedWorker();
    const wid = ++embedSeq;
    embedJobs.set(wid, { id: m.id, clientId });
    embedWorker.postMessage({ type: "embed", id: wid, kind: m.kind, texts: texts.map((t) => t.slice(0, EMBED_MAX_CHARS)) });
  }

  setState("init");
  boot();
})();

// irodori エンジンページ: window.postMessage 経由で外部（拡張機能の content script 等）から合成要求を受け付ける。
// プロトコルは docs/engine-api.md を参照。
//   受信: { channel: "irodori-client", type: "hello" | "synthesize" | "podcast" | "llm_generate" | "set_voice" | "make_voice" | "cancel", clientId?, ... }
//   送信: { channel: "irodori-engine", type: "status" | "result" | "script_sentence" | "script_done" | "llm_line" | "llm_done" | "voice_result" | "voice_made" | "error", clientId?, ... }

(function () {
  const API_VERSION = 5; // 3: 汎用 llm_generate（優先度付きキュー）と clientId（複数拡張混線防止）を追加
  //                         4: LLM の選択（status の llmModelId / llmModel）と llm_generate の user（テンプレートはエンジンが付ける）
  //                         5: set_model の modelId に "pdd2"（v5-Small-PDD 2step）を追加
  const C = window.IrodoriCommon;
  const LLM = window.IrodoriEngineLLM;
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);

  const stateEl = $("state");
  const detailEl = $("detail");
  const modelSelectEl = $("model-select");
  const btnLoad = $("btn-load");
  const btnAbort = $("btn-abort");
  const btnDelete = $("btn-delete");
  const progressWrap = $("progress-wrap");
  const progressEl = $("progress");
  const progressText = $("progress-text");
  const statsEl = $("stats");
  const lastTextEl = $("last-text");
  const logEl = $("log");

  // state: init | no_coi | no_model | loading | ready | error
  let state = "init";
  let info = "";
  let worker = null;
  let workerDirty = false; // 1 度でもモデルをロードした Worker は WASM ヒープ断片化による OOM を防ぐため切替時に作り直す
  let current = null; // 実行中の worker 呼び出し { expect, resolve, reject }
  const queue = []; // 合成待ち { id, jobId, text, style, seed, steps }
  let processing = false;
  let doneCount = 0;
  const threads = Math.max(1, Math.min(12, navigator.hardwareConcurrency || 4));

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
      loading: "モデル読み込み中...",
      ready: "準備完了（合成要求を待機中）",
      error: "エラー",
    };
    stateEl.textContent = labels[s] || s;
    stateEl.className = s === "ready" ? "ready" : s === "error" || s === "no_coi" ? "err" : s === "init" ? "" : "busy";
    detailEl.textContent = info || "";
    btnLoad.disabled = !(s === "no_model" || s === "error" || s === "ready");
    btnLoad.textContent = s === "ready" ? "モデルを読み直す" : "モデルを読み込む";
    if (btnDelete) btnDelete.disabled = !(s === "ready" || s === "error");
    modelSelectEl.disabled = s === "loading";
    send(statusMsg());
    if (s === "ready") pump();
    if (s === "no_model" || s === "no_coi" || s === "error") rejectQueued(s);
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
    const st = await callWorker({ type: "check_opfs", opfsKey: spec().opfsKey }, ["opfs_status"]);
    return !!st.cached;
  }

  // allowDownload: OPFS に無ければ取得（約 1.65 GB）も行う。ユーザー操作か ?autoload=1 の時のみ true。
  async function loadModel(allowDownload) {
    const s = spec();
    setState("loading", `${s.label} / ${threads} スレッド`);
    try {
      // 既に別モデルをロード済みの Worker で 1.66 GB を再確保すると WASM ヒープ断片化で OOM するため、
      // クリーンな Worker を作り直してからロードする
      if (workerDirty && worker) {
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
      setState("ready", `${s.label} / ${d.kernelInfo} / 読込 ${d.totalSeconds.toFixed(1)} 秒`);
    } catch (e) {
      progressWrap.style.display = "none";
      btnAbort.disabled = true;
      log("[ERROR] " + e.message);
      setState("error", e.message);
    }
  }

  async function startWorker() {
    worker = await C.createWorker();
    workerDirty = false;
    worker.onmessage = onWorkerMessage;
    worker.onerror = (e) => {
      log("[Worker Error] " + (e.message || e));
      setState("error", "Worker エラー: " + (e.message || e));
    };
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
    }
  }

  // ---- LLM の表示 ----
  const LLM_LABELS = {
    init: "初期化中...",
    unavailable: "利用不可",
    no_model: "未取得（「要約用 LLM を読み込む」を押してください）",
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
    el.className = st === "ready" ? "ready" : st === "error" || st === "unavailable" ? "err" : st === "init" ? "" : "busy";
    $("llm-detail").textContent = LLM.info || "";
    $("btn-llm-load").disabled = !["no_model", "error"].includes(st);
    $("llm-model-select").disabled = !["no_model", "ready", "error", "unavailable"].includes(st);
    $("llm-model-select").value = LLM.model.id;
    renderLlmNote();
    const btnLlmDel = $("btn-llm-delete");
    if (btnLlmDel) btnLlmDel.disabled = !["ready", "error"].includes(st);
    if (st !== "loading") {
      pw.style.display = "none";
      $("btn-llm-abort").disabled = true;
    }
    send(statusMsg());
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
  $("btn-llm-load").addEventListener("click", () => {
    const M = LLM.model;
    if (!window.confirm(`要約用 LLM（${M.label}）を読み込みます。\n未取得の場合は約 ${M.sizeGb} GB をダウンロードしてブラウザ内 (OPFS) に保存します。続行しますか？`)) return;
    LLM.load(true);
  });
  $("btn-llm-abort").addEventListener("click", () => LLM.abortDownload());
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
      pump();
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
      pump();
    } else if (m.type === "set_model") {
      const modelId = typeof m.modelId === "string" && Object.hasOwn(C.MODELS, m.modelId) ? m.modelId : "";
      if (!modelId) {
        send(withClient({ type: "error", id: m.id, code: "bad_request", message: "modelId は mf / small / pdd2 のいずれかを指定してください" }, clientId));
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

  btnLoad.addEventListener("click", () => {
    const s = spec();
    if (!window.confirm(`モデル ${s.label} を読み込みます。\n未取得の場合は約 ${s.sizeGb} GB をダウンロードしてブラウザ内 (OPFS) に保存します。続行しますか？`)) return;
    loadModel(true);
  });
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
      if (!window.confirm(`TTS モデル（${s.label}）をブラウザ内 (OPFS) から削除しますか？\n次回利用時は再ダウンロード（約 ${s.sizeGb} GB）が必要です。`)) return;
      deleteModel();
    });
  }
  async function switchModel(modelId) {
    if (state === "loading" || !worker) return;
    modelSelectEl.value = modelId;
    autoVoiceBytes = null;
    if (await checkCached()) {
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
    try {
      await startWorker();
    } catch (e) {
      setState("error", "Worker 初期化エラー: " + e.message);
      return;
    }
    // 要約用 LLM（別 Worker）。TTS と同様に OPFS にあれば自動ロード
    LLM.init({ log, onChange: onLlmChange, autoload: params.get("autoload") === "1" && IS_LOCAL_HOST });
    // OPFS に保存済みなら自動ロード（通信なし）。
    // ?autoload=1 は未取得でも確認なしでダウンロードする開発・自動テスト用のため、ローカルホスト配信時のみ有効
    // （公開サイトで有効だと、第三者がリンクを踏ませるだけで訪問者に 1.65 GB を取得させられる）
    if (await checkCached()) loadModel(false);
    else if (params.get("autoload") === "1" && IS_LOCAL_HOST) loadModel(true);
    else {
      if (params.get("autoload") === "1") log("autoload=1 はローカルホストでのみ有効です（無視しました）");
      setState("no_model");
    }
  }

  setState("init");
  boot();
})();

// irodori エンジンページ: window.postMessage 経由で外部（拡張機能の content script 等）から合成要求を受け付ける。
// プロトコルは docs/engine-api.md を参照。
//   受信: { channel: "irodori-client", type: "hello" | "synthesize" | "cancel", ... }
//   送信: { channel: "irodori-engine", type: "status" | "result" | "error", ... }

(function () {
  const API_VERSION = 1;
  const C = window.IrodoriCommon;
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);

  const stateEl = $("state");
  const detailEl = $("detail");
  const modelSelectEl = $("model-select");
  const btnLoad = $("btn-load");
  const btnAbort = $("btn-abort");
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
  }

  function spec() {
    return C.MODELS[modelSelectEl.value] || C.MODELS.mf;
  }

  function send(msg, transfer) {
    window.postMessage({ channel: "irodori-engine", ...msg }, location.origin, transfer || []);
  }

  function statusMsg() {
    return {
      type: "status",
      version: API_VERSION,
      state,
      info,
      model: spec().label,
      queued: queue.length,
      threads,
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
      send({ type: "error", id: q.id, code, message: stateEl.textContent });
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
      setState("ready", `${s.label} / ${d.kernelInfo} / 読込 ${d.totalSeconds.toFixed(1)} 秒`);
    } catch (e) {
      progressWrap.style.display = "none";
      btnAbort.disabled = true;
      log("[ERROR] " + e.message);
      setState("error", e.message);
    }
  }

  async function pump() {
    if (processing || state !== "ready") return;
    processing = true;
    try {
      while (queue.length && state === "ready") {
        const q = queue.shift();
        updateStats();
        lastTextEl.textContent = "合成中: " + q.text.slice(0, 80);
        try {
          const r = await callWorker(
            {
              type: "synthesize",
              text: q.text,
              style: q.style || "",
              voiceCaption: "",
              seed: q.seed >>> 0,
              steps: q.steps | 0,
              threads,
            },
            ["result"]
          );
          doneCount++;
          send(
            { type: "result", id: q.id, jobId: q.jobId, pcm: r.pcm, sampleRate: r.sampleRate, stats: r.stats },
            [r.pcm.buffer]
          );
        } catch (e) {
          send({ type: "error", id: q.id, jobId: q.jobId, code: "synth_failed", message: e.message });
        }
        updateStats();
      }
    } finally {
      processing = false;
      lastTextEl.textContent = "";
    }
  }

  // ---- 外部 API ----
  window.addEventListener("message", (ev) => {
    if (ev.source !== window) return;
    const m = ev.data;
    if (!m || m.channel !== "irodori-client") return;
    if (m.type === "hello" || m.type === "status") {
      send(statusMsg());
    } else if (m.type === "synthesize") {
      const text = String(m.text || "").trim();
      if (!text) {
        send({ type: "error", id: m.id, jobId: m.jobId, code: "bad_request", message: "text が空です" });
        return;
      }
      if (state === "no_model" || state === "no_coi" || state === "error") {
        send({ type: "error", id: m.id, jobId: m.jobId, code: state, message: stateEl.textContent });
        return;
      }
      queue.push({ id: m.id, jobId: m.jobId, text, style: m.style, seed: m.seed || 0, steps: m.steps || 0 });
      updateStats();
      pump();
    } else if (m.type === "cancel") {
      // 指定 jobId（省略時は全件）の待ち行列を破棄する。実行中の 1 文は止められない。
      for (let i = queue.length - 1; i >= 0; i--) {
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
  modelSelectEl.addEventListener("change", async () => {
    if (state === "loading" || !worker) return;
    if (await checkCached()) loadModel(false);
    else setState("no_model");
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
    if (params.get("model") === "small") modelSelectEl.value = "small";
    try {
      worker = await C.createWorker();
      worker.onmessage = onWorkerMessage;
      worker.onerror = (e) => {
        log("[Worker Error] " + (e.message || e));
        setState("error", "Worker エラー: " + (e.message || e));
      };
    } catch (e) {
      setState("error", "Worker 初期化エラー: " + e.message);
      return;
    }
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

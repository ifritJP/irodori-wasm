// エンジンページの LLM 部分: ポッドキャスト風の要約原稿生成（podcast）と、汎用プロンプト生成（generate）を扱う。
// LLM は TTS とは別の Worker（llm-worker.js + wasm/lfm_web.js）で動く。

(function () {
  const C = window.IrodoriCommon;
  const MODELS = C.LLM_MODELS;
  const MODEL_STORE_KEY = "irodori.llmModelId"; // engine.html で選んだ LLM（オリジンの localStorage に保存）

  // チャットテンプレート: 呼び出し側は「ユーザー発話」だけを渡し、モデルごとの書式はエンジンが付ける。
  // いずれも思考（thinking）を空にして、すぐ回答を書かせる。
  // Qwen3.5 は短い指示だと中国語で答えることがある（実測: 和訳指示に中国語訳を返した）ため、日本語を指定する system を付ける
  const QWEN_SYSTEM = "あなたは日本語で回答するアシスタントです。指示がない限り、必ず日本語で出力してください。";
  const CHAT_TEMPLATES = {
    lfm: (u) => `<|im_start|>user\n${u}<|im_end|>\n<|im_start|>assistant\n<think></think>`,
    qwen35: (u) =>
      `<|im_start|>system\n${QWEN_SYSTEM}<|im_end|>\n<|im_start|>user\n${u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    gemma: (u) => `<start_of_turn>user\n${u}<end_of_turn>\n<start_of_turn>model\n`,
  };

  function storedModel() {
    let id = null;
    try {
      id = localStorage.getItem(MODEL_STORE_KEY);
    } catch {}
    return MODELS.find((m) => m.id === id) || MODELS[0];
  }
  let M = storedModel();
  for (const m of MODELS) {
    if (!CHAT_TEMPLATES[m.template]) throw new Error(`LLM ${m.id}: 未知のチャットテンプレート ${m.template}`);
  }

  function wrapUser(user) {
    return CHAT_TEMPLATES[M.template](user);
  }
  const N_CTX = 8192;
  const MAX_INPUT_CHARS = 6000; // podcast で要約対象にする本文の最大文字数（先頭から）
  const MAX_PROMPT_CHARS = 16000; // 汎用 llm_generate のプロンプト最大文字数（n_ctx=8192 からの安全上限）
  const DEFAULT_MAX_TOKENS = 900;
  const MAX_TOKENS_LIMIT = 2000; // 汎用 llm_generate の maxTokens 上限
  const DEFAULT_SAMPLING = { temp: 0.2, topK: 50, topP: 0.95, repeatPenalty: 1.1, seed: 1 };
  const threads = Math.max(1, Math.min(12, Math.floor((navigator.hardwareConcurrency || 4) / 2)));

  // state: unavailable | init | no_model | standby | loading | ready | busy | error
  let state = "init";
  let info = "";
  let worker = null;
  let current = null; // { expect, resolve, reject, onToken }
  const highQueue = []; // 高優先度キュー（利用者が待つ要求: podcast / 翻訳 / 振り返り質問）
  const lowQueue = []; // 低優先度キュー（裏処理: 閲覧メモ要約など）
  let running = null; // 実行中の要求
  let log = () => {};
  let onChange = () => {};
  let beforeRun = null; // 省メモリモード時の排他切替フック async () => void
  let shouldYield = null; // 省メモリモード時に TTS 待機中なら次アイテム開始を譲る () => boolean
  const idleWaiters = [];
  const SUPPORTS_WEBGPU_JSPI =
    typeof navigator !== "undefined" &&
    !!navigator.gpu &&
    typeof WebAssembly !== "undefined" &&
    typeof WebAssembly.Suspending === "function";
  let gpuWasmAvailable = false;
  let useWebGpu = false; // 実験的機能のため既定 OFF
  let gpuFailed = false;
  let activeBackend = "cpu";

  function notifyIdle() {
    if (running || state === "loading" || state === "busy") return;
    while (idleWaiters.length) idleWaiters.shift()();
  }

  function waitIdle() {
    if (!running && state !== "loading" && state !== "busy") return Promise.resolve();
    return new Promise((resolve) => idleWaiters.push(resolve));
  }

  function rejectQueued(code, message) {
    for (const q of [highQueue, lowQueue]) {
      while (q.length) {
        const item = q.shift();
        if (!item.cancelled) item.cb.error(code, message);
      }
    }
  }

  function setState(s, detail) {
    state = s;
    if (detail !== undefined) info = detail;
    onChange();
    if (s !== "loading" && s !== "busy") notifyIdle();
  }

  function call(msg, expect, onToken, onPrefill) {
    return new Promise((resolve, reject) => {
      current = { expect: [...expect, "error"], resolve, reject, onToken, onPrefill };
      worker.postMessage(msg);
    });
  }

  function onMessage(ev) {
    const d = ev.data;
    if (d.type === "log") return log("[LLM] " + d.message);
    if (d.type === "progress") return onChange(d);
    if (d.type === "prefill") {
      if (current && current.onPrefill) current.onPrefill(d);
      return;
    }
    if (d.type === "token") {
      if (current && current.onToken) current.onToken(d.text);
      return;
    }
    if (current && current.expect.includes(d.type)) {
      const c = current;
      current = null;
      if (d.type === "error") c.reject(new Error(d.message));
      else c.resolve(d);
    }
  }

  async function cached() {
    const st = await call({ type: "opfs_status", opfsKey: M.opfsKey }, ["opfs_status"]);
    return st.cached && st.size === M.knownBytes;
  }

  // allowDownload: OPFS に無ければ取得（約 1 GB）も行う。ユーザー操作か autoload（ローカルホスト）の時のみ true
  async function load(allowDownload) {
    if (!worker) return;
    if (!allowDownload && !(await cached())) {
      setState("no_model", "");
      return;
    }
    setState("loading", `${M.label} / ${activeBackend === "webgpu" ? "WebGPU" : `${threads} スレッド`}`);
    try {
      const res = await call(
        { type: "load_opfs", url: C.modelFetchUrl(M), opfsKey: M.opfsKey, knownBytes: M.knownBytes, threads, nCtx: N_CTX },
        ["loaded"]
      );
      const bk = (res && res.backend) || activeBackend;
      setState("ready", `${M.label} / ${bk === "webgpu" ? "WebGPU" : `CPU ${threads} スレッド`} / n_ctx ${N_CTX}`);
      pump();
    } catch (e) {
      if (activeBackend === "webgpu" && !/中断/.test(e.message)) {
        log("[LLM][WARN] WebGPU 版のロードに失敗したため CPU 版へフォールバックします: " + e.message);
        gpuFailed = true;
        try { worker.terminate(); } catch {}
        worker = null;
        await spawnWorker();
        await load(false);
        return;
      }
      log("[LLM][ERROR] " + e.message);
      const nextState = /中断/.test(e.message) ? "no_model" : "error";
      setState(nextState, e.message);
      rejectQueued("llm_" + nextState, e.message);
    }
  }

  // Worker ごと破棄して WASM リニアメモリと WebGPU VRAM を OS/GPU へ返し、OPFS キャッシュがあれば standby にする
  async function unload(reason = "省メモリのため") {
    if (!worker || running || state === "loading" || state === "busy") return false;
    if (state !== "ready" && state !== "error") return false;
    try {
      worker.terminate();
    } catch {}
    if (current) {
      const c = current;
      current = null;
      c.reject(new Error(`${reason} LLM Worker を終了しました`));
    }
    worker = null;
    await spawnWorker();
    const isCached = await cached();
    setState(isCached ? "standby" : "no_model", isCached ? `${M.label} / メモリ解放済み・待機中` : "");
    log(`[LLM] ${reason} メモリ/VRAM を解放しました: ${M.label}`);
    return true;
  }

  function abortDownload() {
    if (worker) worker.postMessage({ type: "abort_download" });
  }

  async function spawnWorker() {
    const wantGpu = useWebGpu && SUPPORTS_WEBGPU_JSPI && gpuWasmAvailable && !gpuFailed;
    activeBackend = wantGpu ? "webgpu" : "cpu";
    worker = await C.createWorker(wantGpu ? "lfm_web_gpu.js" : "lfm_web.js", "llm-worker.js");
    worker.onmessage = onMessage;
    worker.onerror = (e) => setState("error", "LLM Worker エラー: " + (e.message || e));
    await new Promise((r) => {
      const f = (ev) => {
        if (ev.data && ev.data.type === "ready") {
          worker.removeEventListener("message", f);
          r();
        }
      };
      worker.addEventListener("message", f);
    });
  }

  async function setUseWebGpu(enabled) {
    const next = !!enabled;
    useWebGpu = next;
    if (next) gpuFailed = false;
    const wantBackend = useWebGpu && SUPPORTS_WEBGPU_JSPI && gpuWasmAvailable && !gpuFailed ? "webgpu" : "cpu";
    if (!worker || running || state === "loading" || state === "busy" || state === "unavailable" || state === "init") return;
    if (activeBackend === wantBackend) return;
    const wasReady = state === "ready";
    try { worker.terminate(); } catch {}
    if (current) {
      const c = current;
      current = null;
      c.reject(new Error("WebGPU 設定切替のため LLM Worker を再起動しました"));
    }
    worker = null;
    await spawnWorker();
    log(`[LLM] バックエンドを ${activeBackend === "webgpu" ? "WebGPU" : "CPU"} に切り替えました`);
    if (wasReady) await load(false);
  }

  async function deleteModel() {
    if (!worker || state === "loading" || state === "busy") return;
    setState("loading", `${M.label} を削除中...`);
    try {
      await call({ type: "opfs_clear", opfsKey: M.opfsKey }, ["opfs_status"]);
      try {
        worker.terminate();
      } catch {}
      await spawnWorker();
      log(`[LLM] モデルを削除しました: ${M.label}`);
      setState("no_model", `${M.label} を削除しました`);
    } catch (e) {
      log("[LLM][ERROR] モデル削除失敗: " + e.message);
      setState("error", e.message);
    }
  }

  // LLM を切り替える。読み込み済みのモデルは Worker ごと破棄し、新しいモデルが OPFS にあれば読み込む（通信なし）。
  // 生成中・読み込み中は切り替えない（呼び出し側でボタンを無効にしている）
  async function selectModel(id) {
    const next = MODELS.find((m) => m.id === id);
    if (!next) throw new Error(`未知の LLM: ${id}`);
    if (next === M) return;
    if (state === "loading" || state === "busy" || running) throw new Error("LLM の読み込み中・生成中は切り替えられません");
    const wasStandby = state === "standby";
    M = next;
    try {
      localStorage.setItem(MODEL_STORE_KEY, M.id);
    } catch {}
    log(`[LLM] モデルを切り替えます: ${M.label}`);
    if (!worker) return; // unavailable / init 前: init で読み込まれる
    try {
      worker.terminate();
    } catch {}
    if (current) {
      const c = current;
      current = null;
      c.reject(new Error("LLM モデル切替のため Worker を終了しました"));
    }
    worker = null;
    setState("init", `${M.label} に切り替え中...`);
    try {
      await spawnWorker();
      if (wasStandby) {
        if (await cached()) setState("standby", `${M.label} / 省メモリ待機中`);
        else setState("no_model", "");
      } else {
        await load(false);
      }
    } catch (e) {
      log("[LLM][ERROR] モデル切り替え失敗: " + e.message);
      setState("error", e.message);
    }
  }

  // ---- ポッドキャスト原稿 ----
  function buildPrompt(title, text) {
    const body = text.length > MAX_INPUT_CHARS ? text.slice(0, MAX_INPUT_CHARS) + "\n（以下省略）" : text;
    const user =
      "あなたはポッドキャストのパーソナリティです。下のウェブページを読んで、リスナーに語りかける読み上げ原稿を書いてください。\n\n" +
      "条件:\n" +
      "- そのまま声に出して読む文章だけを書く。「あいさつ：」「要点：」のようなラベル、見出し、箇条書き、記号、URL は書かない\n" +
      "- 「こんにちは」で始め、何の話かを一言で紹介する\n" +
      "- 本文の文章をそのまま書き写さない。要点だけを選び、自分の言葉で短く言い換える\n" +
      "- 大事なポイントを3つほど、「まず」「次に」「そして」でつないで説明する\n" +
      "- 最後に一言でまとめて、「ではまた次回」で終える\n" +
      "- です・ます調の話し言葉で、全体で300〜500文字\n\n" +
      `# タイトル\n${title || "（なし）"}\n\n# ページ本文\n${body}`;
    return wrapUser(user);
  }

  // 読み上げに向かない記号・ラベルを落とす
  function cleanSentence(s) {
    return s
      .replace(/^[\s#>*・•\-－–—]+/, "")
      .replace(/^(あいさつ|挨拶|導入|要点\d*|ポイント\d*|まとめ|結び|締め)\s*[:：]\s*/, "")
      .replace(/[*_`#]/g, "")
      .replace(/https?:\/\/\S+/g, "")
      .trim();
  }

  // 生成中のテキストから、文末（。！？ / 改行）までできた文を順に取り出す（podcast 用）
  function makePodcastSplitter(emit) {
    let buf = "";
    return {
      push(t) {
        buf += t;
        let m;
        while ((m = buf.match(/^[\s\S]*?([。！？!?]+|\n)/))) {
          const sent = cleanSentence(m[0]);
          buf = buf.slice(m[0].length);
          if (/[\p{L}\p{N}]/u.test(sent)) emit(sent);
        }
      },
      flush() {
        const sent = cleanSentence(buf);
        buf = "";
        if (/[\p{L}\p{N}]/u.test(sent)) emit(sent);
      },
    };
  }

  // 汎用 generate 用: 改行区切り（split="line"）
  function makeLineSplitter(emit) {
    let buf = "";
    return {
      push(t) {
        buf += t;
        let nl;
        while ((nl = buf.indexOf("\n")) !== -1) {
          const line = buf.slice(0, nl).replace(/\r$/, "").trim();
          buf = buf.slice(nl + 1);
          if (line) emit(line);
        }
      },
      flush() {
        const line = buf.replace(/\r$/, "").trim();
        buf = "";
        if (line) emit(line);
      },
    };
  }

  // 汎用 generate 用: 文末区切り（split="sentence"、記号除去は行わない）
  function makeSentenceSplitter(emit) {
    let buf = "";
    return {
      push(t) {
        buf += t;
        let m;
        while ((m = buf.match(/^[\s\S]*?([。！？!?]+|\n)/))) {
          const sent = m[0].replace(/\r/g, "").trim();
          buf = buf.slice(m[0].length);
          if (sent) emit(sent);
        }
      },
      flush() {
        const sent = buf.replace(/\r/g, "").trim();
        buf = "";
        if (sent) emit(sent);
      },
    };
  }

  function clampNum(v, min, max, fallback) {
    const n = Number(v);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(min, Math.min(max, n));
  }

  function normalizeSampling(s) {
    if (!s || typeof s !== "object") return { ...DEFAULT_SAMPLING };
    return {
      temp: clampNum(s.temp, 0, 2, DEFAULT_SAMPLING.temp),
      topK: Math.floor(clampNum(s.topK, 1, 200, DEFAULT_SAMPLING.topK)),
      topP: clampNum(s.topP, 0.01, 1, DEFAULT_SAMPLING.topP),
      repeatPenalty: clampNum(s.repeatPenalty, 1.0, 2.0, DEFAULT_SAMPLING.repeatPenalty),
      seed: Number.isFinite(Number(s.seed)) ? Number(s.seed) >>> 0 : DEFAULT_SAMPLING.seed,
    };
  }

  function checkAvailable(cb) {
    if (state === "unavailable" || state === "no_model" || state === "error") {
      cb.error("llm_" + state, state === "no_model" ? "要約用 LLM が未取得です（エンジンタブで読み込んでください）" : "要約用 LLM が使えません: " + (info || state));
      return false;
    }
    return true;
  }

  function enqueue(item) {
    if (item.priority === "low") lowQueue.push(item);
    else highQueue.push(item);
    pump();
  }

  function dequeue() {
    if (highQueue.length) return highQueue.shift();
    if (lowQueue.length) return lowQueue.shift();
    return null;
  }

  // req: { id, jobId, clientId?, title, text } / cb: { sentence(index, text), done(fullText, stats), error(code, message) }
  function podcast(req, cb) {
    if (!checkAvailable(cb)) return;
    enqueue({
      kind: "podcast",
      req,
      prompt: buildPrompt(req.title, String(req.text || "")),
      sampling: { ...DEFAULT_SAMPLING },
      maxTokens: DEFAULT_MAX_TOKENS,
      priority: "high",
      split: "podcast",
      cb,
    });
  }

  // req: { id, jobId, clientId?, user | prompt, sampling?, maxTokens?, priority?: "high"|"low", split?: "line"|"sentence" }
  //   user: ユーザー発話のみ（version 4 以降）。選択中のモデルのチャットテンプレートで包んで実行する
  //   prompt: テンプレート込みの生プロンプト（version 3 互換。LFM3 の書式なので他のモデルでは品質が落ちる）
  // cb: { line(index, text), done(fullText, stats), error(code, message) }
  function generate(req, cb) {
    if (!checkAvailable(cb)) return;
    const hasUser = typeof req.user === "string";
    const hasPrompt = typeof req.prompt === "string";
    if (hasUser && hasPrompt) {
      cb.error("bad_request", "user と prompt は同時に指定できません");
      return;
    }
    const raw = hasUser ? req.user : hasPrompt ? req.prompt : "";
    if (!raw.trim()) {
      cb.error("bad_request", hasUser ? "user が空です" : "prompt が空です");
      return;
    }
    const prompt = hasUser ? wrapUser(raw) : raw;
    if (prompt.length > MAX_PROMPT_CHARS) {
      cb.error("bad_request", `prompt が長すぎます（上限 ${MAX_PROMPT_CHARS} 文字、受信 ${prompt.length} 文字）`);
      return;
    }
    const maxTokens = Math.floor(clampNum(req.maxTokens, 1, MAX_TOKENS_LIMIT, DEFAULT_MAX_TOKENS));
    const sampling = normalizeSampling(req.sampling);
    const priority = req.priority === "low" ? "low" : "high";
    const split = req.split === "sentence" ? "sentence" : "line";
    enqueue({ kind: "generate", req, prompt, sampling, maxTokens, priority, split, cb });
  }

  function matchesCancel(req, jobId, clientId) {
    if (clientId !== undefined && req.clientId !== clientId) return false;
    if (jobId !== undefined && req.jobId !== jobId) return false;
    return true;
  }

  function cancel(jobId, clientId) {
    for (const q of [highQueue, lowQueue]) {
      for (let i = q.length - 1; i >= 0; i--) {
        if (matchesCancel(q[i].req, jobId, clientId)) q.splice(i, 1);
      }
    }
    if (running && matchesCancel(running.req, jobId, clientId)) {
      running.cancelled = true;
      if (stopFlag) Atomics.store(stopFlag, 0, 1); // 生成ループは譲らずに回るので、メッセージではなく共有フラグで止める
      if (worker) worker.postMessage({ type: "stop" });
    }
  }

  // SharedArrayBuffer は crossOriginIsolated の時だけ存在する。GitHub Pages では初回表示時は未有効で
  // coi-sw.js によるリロード後に有効になるため、読み込み時ではなく最初の生成時に作る
  // （読み込み時に作ると例外で LLM 自体が未定義になり、engine.js の起動とリロードまで止まる）。
  let stopFlag = null;
  function getStopFlag() {
    if (!stopFlag) stopFlag = new Int32Array(new SharedArrayBuffer(4));
    return stopFlag;
  }

  async function pump() {
    if (running || (state !== "ready" && state !== "standby")) return;
    if (!highQueue.length && !lowQueue.length) {
      notifyIdle();
      return;
    }
    if (shouldYield && shouldYield()) {
      notifyIdle();
      return;
    }
    if (beforeRun) {
      running = { preparing: true, req: {} };
      try {
        await beforeRun();
      } finally {
        running = null;
      }
    }
    if (state === "standby") {
      running = { preparing: true, req: {} };
      try {
        await load(false);
      } finally {
        running = null;
      }
    }
    if (state !== "ready") {
      notifyIdle();
      return;
    }
    if (!highQueue.length && !lowQueue.length) {
      notifyIdle();
      return;
    }
    if (state !== "ready") return;
    const item = dequeue();
    if (!item) {
      notifyIdle();
      return;
    }
    running = item;
    const { kind, req, prompt, sampling, maxTokens, priority, split, cb } = item;
    setState("busy");
    const tWall = performance.now();
    log(`[LLM] ${kind === "podcast" ? "原稿生成" : "汎用生成"}開始 (priority=${priority}, split=${split}, prompt=${prompt.length}文字, maxTokens=${maxTokens})`);
    let index = 0;
    let full = "";
    let rawFull = "";
    const splitter =
      kind === "podcast"
        ? makePodcastSplitter((s) => {
            full += s;
            if (!item.cancelled) cb.sentence(index++, s);
          })
        : (split === "sentence" ? makeSentenceSplitter : makeLineSplitter)((s) => {
            if (!item.cancelled) cb.line(index++, s);
          });
    try {
      worker.postMessage({ type: "set_threads", threads });
      Atomics.store(getStopFlag(), 0, 0);
      const d = await call(
        {
          type: "generate",
          prompt,
          sampling,
          maxTokens,
          stopFlag: stopFlag.buffer,
        },
        ["done"],
        (t) => {
          rawFull += t;
          splitter.push(t);
        },
        (p) => {
          if (!item.cancelled && cb.prefill) cb.prefill(p.done, p.total, p.reused || 0);
        }
      );
      splitter.flush();
      log(`[LLM] ${kind === "podcast" ? "原稿生成" : "汎用生成"}完了: ${index} 件 / prefill ${d.stats.n_prompt} tok ${d.stats.prompt_s.toFixed(1)} 秒 / 生成 ${d.stats.n_gen} tok ${d.stats.gen_s.toFixed(1)} 秒 / 実時間 ${((performance.now() - tWall) / 1000).toFixed(1)} 秒`);
      if (!item.cancelled) {
        if (kind === "podcast") {
          if (index === 0) cb.error("llm_empty", "原稿を生成できませんでした");
          else cb.done(full, d.stats);
        } else {
          if (!rawFull.trim()) cb.error("llm_empty", "出力が空でした");
          else cb.done(rawFull, d.stats);
        }
      }
    } catch (e) {
      if (!item.cancelled) cb.error("llm_failed", e.message);
    } finally {
      running = null;
      setState("ready");
      if (!(shouldYield && shouldYield())) pump();
    }
  }

  async function init(opts) {
    log = opts.log;
    onChange = opts.onChange;
    beforeRun = typeof opts.beforeRun === "function" ? opts.beforeRun : null;
    shouldYield = typeof opts.shouldYield === "function" ? opts.shouldYield : null;
    if (typeof opts.useWebGpu === "boolean") useWebGpu = opts.useWebGpu;
    try {
      const head = await fetch(C.BASE_URL + "wasm/lfm_web.wasm", { method: "HEAD" });
      if (!head.ok) {
        setState("unavailable", "lfm_web.wasm が配信されていません（Docker ビルドの out/dist を使ってください）");
        return;
      }
      if (SUPPORTS_WEBGPU_JSPI) {
        try {
          const ghead = await fetch(C.BASE_URL + "wasm/lfm_web_gpu.wasm", { method: "HEAD" });
          gpuWasmAvailable = !!(ghead && ghead.ok);
        } catch {
          gpuWasmAvailable = false;
        }
      }
      await spawnWorker();
      if (opts.skipAutoload) {
        if (await cached()) setState("standby", `${M.label} / 省メモリ待機中`);
        else setState("no_model", "");
      } else {
        await load(!!opts.autoload);
      }
    } catch (e) {
      setState("error", e.message);
    }
  }

  window.IrodoriEngineLLM = {
    init,
    load,
    unload,
    waitIdle,
    cached,
    resumePump: () => pump(),
    deleteModel,
    abortDownload,
    podcast,
    generate,
    cancel,
    get state() {
      return state;
    },
    get info() {
      return info;
    },
    get queued() {
      return highQueue.length + lowQueue.length;
    },
    get model() {
      return M;
    },
    models: MODELS,
    selectModel,
    setUseWebGpu,
    get backend() {
      return activeBackend;
    },
    wrapUser,
  };
})();

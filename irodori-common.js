// irodori-wasm: デモページ (index.html) とエンジンページ (engine.html) の共通処理
// - モデル定義、重みの取得 URL、COOP/COEP 有効化、Worker 起動

(function () {
  const MODELS = {
    mf: {
      opfsKey: "irodori-v5-mf-q8.gguf",
      localPath: "models/irodori-v5-mf-q8.gguf",
      hfUrl: "https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF/resolve/main/Irodori-TTS-1.3B-MF-v5-Q8_0.gguf",
      label: "v5-Small-MF (4 step)",
      sizeGb: "1.65",
      knownBytes: 1647491296,
    },
    small: {
      opfsKey: "irodori-v5-small-q8.gguf",
      localPath: "models/irodori-v5-small-q8.gguf",
      hfUrl: "https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF/resolve/main/Irodori-TTS-1.3B-v5-Q8_0.gguf",
      label: "v5-Small (40 step・Voice Design 対応)",
      sizeGb: "1.66",
      knownBytes: 1658369632,
    },
    // DeNA の PDD 蒸留（dena-ai/Irodori-TTS-v5-Small-PDD-2step、MIT）の公式 GGUF（irodori-cpu 0.2.0 の catalog と
    // 同じリビジョン）。codec の蒸留 decoder（w768-48k / w384-48k）も同梱する。hfUrl を null にすると HF 配信モードでは選べなくなる。
    // 以前の自作 GGUF（ifritJP/…-PDD-2step-GGUF、蒸留 decoder なし）とは中身が違うので OPFS のキーも分けている
    // （旧キーのファイルは worker.js の LEGACY_OPFS_KEYS で自動削除する）。
    pdd2: {
      opfsKey: "irodori-v5-pdd2-official-q8.gguf",
      localPath: "models/irodori-v5-pdd2-q8.gguf",
      hfUrl: "https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF/resolve/e74afc94f947742e59ffbbcd85f5ce6c851b72a5/Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf",
      label: "v5-Small-PDD (2 step・Voice Design 対応)",
      sizeGb: "1.76",
      knownBytes: 1759669920,
    },
    // chibi-tts（Simulacra、Apache-2.0）。450 万パラメータの軽量 TTS で、読み（chibi-yomi）と合わせても約 10 MB。
    // chibi-worker.js（module Worker）で動かし、ファイルは chibi-runtime の catalog が固定する HF のリビジョンから取る
    // （配信モードに関係なく HF から取得）。声は yamato / mio の 2 種のみで、声色参照・Voice Design・感情指定は使えない。
    // engine.html だけが選べる（デモページ index.html には出さない）
    chibi: {
      engine: "chibi",
      opfsKey: "chibi-tts-int4.gguf",
      localPath: null,
      hfUrl: "https://huggingface.co/simulacra-inc/chibi-tts",
      label: "chibi-tts (軽量・2 声)",
      sizeGb: "0.01",
      sizeText: "約 10 MB",
      knownBytes: 3100096 + 6764960 + 193974,
    },
  };

  // codec の decoder。original は codec 本来のもの。w768-48k / w384-48k は DeNA が蒸留した小さな decoder で、PDD モデルの
  // GGUF だけが持つ（他のモデルでは original で合成する）。w768-48k は original と同じように聞こえ、w384-48k は少し自然さが
  // 落ちる代わりに最も速い（irodori-cpu 0.2.0 の docs/options.md）。
  const CODEC_DECODERS = ["original", "w768-48k", "w384-48k"];

  // 要約・ポッドキャスト原稿の生成に使う LLM（llm/ の lfm_web）
  // 選択できる LLM。template はエンジン側で付けるチャットテンプレートの種類（engine-llm.js の CHAT_TEMPLATES）。
  // 先頭が既定（未選択の人は Qwen3.5-2B。Apache-2.0 で商用制限が無く、セバスちゃん拡張の既定に合わせる）。
  // id は engine.html の選択の保存と status の llmModelId に使う
  const LLM_MODELS = [
    {
      // 公式（Qwen）の GGUF 配布が無いため、unsloth の変換版（同じ Apache-2.0）を使う
      id: "qwen3.5-2b",
      opfsKey: "qwen3.5-2b-q4_0.gguf",
      localPath: "models/Qwen3.5-2B-Q4_0.gguf",
      hfUrl: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_0.gguf",
      label: "Qwen3.5-2B Q4_0",
      sizeGb: "1.21",
      knownBytes: 1214873856,
      template: "qwen35",
      license: "Apache-2.0（商用利用の制限なし）",
      licenseUrl: "https://huggingface.co/Qwen/Qwen3.5-2B",
    },
    {
      id: "lfm3-1.7b",
      opfsKey: "lfm3-1.7b-qad-q4_0.gguf",
      localPath: "models/LFM3-1.7B-QAD-Q4_0.gguf",
      hfUrl: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-QAD-Q4_0.gguf",
      label: "LFM3-1.7B QAD-Q4_0",
      sizeGb: "1.05",
      knownBytes: 1049615680,
      template: "lfm",
      license: "LFM Open License v1.0（年間売上 1,000 万米ドル以上の企業は商用利用不可）",
      licenseUrl: "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/main/LICENSE",
    },
  ];
  const LLM_MODEL = LLM_MODELS[0];

  const CFG = window.IRODORI_CONFIG || { source: "local" };
  const IS_HF_MODE = CFG.source === "huggingface";
  const BASE_URL = new URL(".", window.location.href).href;

  function modelFetchUrl(spec) {
    return IS_HF_MODE ? spec.hfUrl : BASE_URL + spec.localPath;
  }

  // 現在の配信モードで取得先があるか（HF 未登録のモデルは HF 配信モードでは選べない）
  function modelAvailable(spec) {
    return !IS_HF_MODE || !!spec.hfUrl;
  }

  // 既定の TTS モデル。v5-Small-PDD（2 step・Voice Design 対応）を使い、取得先が無い配信では MF にする
  function defaultModelId() {
    return modelAvailable(MODELS.pdd2) ? "pdd2" : "mf";
  }

  // <select> のうち取得先のないモデルを選べなくし、選択中がそれなら既定へ戻す
  function markUnavailableModels(selectEl) {
    for (const opt of selectEl.options) {
      const spec = MODELS[opt.value];
      if (spec && !modelAvailable(spec)) {
        opt.disabled = true;
        opt.textContent += "（準備中）";
      }
    }
    const cur = selectEl.options[selectEl.selectedIndex];
    if (!cur || cur.disabled) selectEl.value = defaultModelId();
  }

  // 取得サイズの表示（chibi は MB 単位）
  function sizeText(spec) {
    return spec.sizeText || `約 ${spec.sizeGb} GB`;
  }

  function modelDownloadUrl(spec) {
    return IS_HF_MODE ? spec.hfUrl + "?download=true" : BASE_URL + spec.localPath + "?download=1";
  }

  // crossOriginIsolated でなければ coi-sw.js を登録して 1 回だけ自動リロードする。
  // 戻り値 true: 既に有効 / false: 無効（リロード待ちまたは非対応）
  async function ensureCrossOriginIsolation(log) {
    if (window.crossOriginIsolated === true) {
      try {
        sessionStorage.removeItem("coi_sw_reloaded");
      } catch {}
      return true;
    }
    if (!window.isSecureContext || !("serviceWorker" in navigator)) {
      return false;
    }
    try {
      const reg = await navigator.serviceWorker.register("./coi-sw.js");
      const sw = reg.installing || reg.waiting || reg.active;
      if (sw && sw.state !== "activated") {
        await new Promise((resolve) => {
          sw.addEventListener("statechange", () => {
            if (sw.state === "activated" || sw.state === "redundant") resolve();
          });
        });
      }
      const alreadyReloaded = sessionStorage.getItem("coi_sw_reloaded") === "1";
      if (!alreadyReloaded) {
        sessionStorage.setItem("coi_sw_reloaded", "1");
        log("COOP/COEP 有効化のため Service Worker を登録しました。ページを自動リロードします...");
        window.location.reload();
        return false;
      }
    } catch (e) {
      log("[WARN] Service Worker 登録失敗: " + (e && e.message ? e.message : String(e)));
    }
    return false;
  }

  // wasm の JS ローダ + worker スクリプトを 1 つの Blob URL に結合して Worker を起動する
  // （pthread 用ネスト Worker もネットワーク通信なしでメモリ内起動できる）
  //   TTS: createWorker()  /  LLM: createWorker("lfm_web.js", "llm-worker.js")
  async function createWorker(wasmJs = "irodori_web.js", workerJs = "worker.js") {
    const fetches = [fetch(BASE_URL + "wasm/" + wasmJs), fetch(BASE_URL + workerJs)];
    if (workerJs === "worker.js") fetches.push(fetch(BASE_URL + "codec-webgpu.js"));
    const resList = await Promise.all(fetches);
    if (!resList[0].ok) throw new Error(`${wasmJs} 取得失敗: ${resList[0].status}`);
    if (!resList[1].ok) throw new Error(`${workerJs} 取得失敗: ${resList[1].status}`);
    const texts = await Promise.all(resList.map((r) => (r.ok ? r.text() : Promise.resolve(""))));
    const extra = workerJs === "worker.js" && texts[2] ? texts[2] + "\n;\n" : "";
    const combined = `const BASE_URL = ${JSON.stringify(BASE_URL)};\n` + texts[0] + "\n;\n" + extra + texts[1];
    const blob = new Blob([combined], { type: "application/javascript" });
    return new Worker(URL.createObjectURL(blob));
  }

  // chibi-tts 用の module Worker（vendor/chibi-runtime を import するため Blob 結合はしない）
  function createChibiWorker() {
    return new Worker(BASE_URL + "chibi-worker.js", { type: "module" });
  }

  // ページ内の自然言語検索（embed）用の module Worker
  function createEmbedWorker() {
    return new Worker(BASE_URL + "embed-worker.js", { type: "module" });
  }

  window.IrodoriCommon = {
    MODELS,
    CODEC_DECODERS,
    LLM_MODEL,
    LLM_MODELS,
    CFG,
    IS_HF_MODE,
    BASE_URL,
    modelFetchUrl,
    modelDownloadUrl,
    modelAvailable,
    defaultModelId,
    markUnavailableModels,
    ensureCrossOriginIsolation,
    createWorker,
    createChibiWorker,
    createEmbedWorker,
    sizeText,
  };
})();

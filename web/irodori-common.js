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
  };

  const CFG = window.IRODORI_CONFIG || { source: "local" };
  const IS_HF_MODE = CFG.source === "huggingface";
  const BASE_URL = new URL(".", window.location.href).href;

  function modelFetchUrl(spec) {
    return IS_HF_MODE ? spec.hfUrl : BASE_URL + spec.localPath;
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

  // irodori_web.js + worker.js を 1 つの Blob URL に結合して Worker を起動する
  // （pthread 用ネスト Worker もネットワーク通信なしでメモリ内起動できる）
  async function createWorker() {
    const [wasmJsRes, workerJsRes] = await Promise.all([
      fetch(BASE_URL + "wasm/irodori_web.js"),
      fetch(BASE_URL + "worker.js"),
    ]);
    if (!wasmJsRes.ok) throw new Error(`irodori_web.js 取得失敗: ${wasmJsRes.status}`);
    if (!workerJsRes.ok) throw new Error(`worker.js 取得失敗: ${workerJsRes.status}`);
    const [wasmJsText, workerJsText] = await Promise.all([wasmJsRes.text(), workerJsRes.text()]);
    const combined = `const BASE_URL = ${JSON.stringify(BASE_URL)};\n` + wasmJsText + "\n;\n" + workerJsText;
    const blob = new Blob([combined], { type: "application/javascript" });
    return new Worker(URL.createObjectURL(blob));
  }

  window.IrodoriCommon = {
    MODELS,
    CFG,
    IS_HF_MODE,
    BASE_URL,
    modelFetchUrl,
    modelDownloadUrl,
    ensureCrossOriginIsolation,
    createWorker,
  };
})();

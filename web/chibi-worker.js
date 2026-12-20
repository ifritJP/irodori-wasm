// chibi-tts（軽量 TTS）用の Worker。engine.js からは worker.js（Irodori）と同じメッセージで呼ばれる。
// - chibi-runtime 0.1.0（Simulacra、Apache-2.0）を vendor/chibi-runtime/ に無改変で置き、その tts / yomi を使う
// - モデル 3 ファイル（chibi-tts int4・chibi-yomi int4・英単語辞書）は chibi-runtime の catalog が固定する HF のリビジョンから
//   取得し、サイズと SHA-256 を照合して OPFS に保存する（Irodori のモデルと同じく 2 回目以降は通信なし）
// - 1 スレッド・SharedArrayBuffer 不使用。声は yamato / mio の 2 種のみで、声色参照・Voice Design・感情指定は使えない
// module Worker として起動する（new Worker(url, { type: "module" })）

import { catalog, urlOf } from "./vendor/chibi-runtime/js/fetch.mjs";
import { load as loadTts } from "./vendor/chibi-runtime/js/tts.mjs";
import { load as loadYomi } from "./vendor/chibi-runtime/js/yomi.mjs";
import { build } from "./vendor/chibi-runtime/js/load.mjs";

const FILES = [
  { name: "chibi-tts:int4", opfsKey: "chibi-tts-int4.gguf" },
  { name: "chibi-yomi:int4", opfsKey: "chibi-yomi-int4.gguf" },
  { name: "chibi-yomi:words", opfsKey: "chibi-yomi-words.tsv" },
];

function catalogFile(name) {
  const [model, type] = name.split(":");
  const entry = catalog.models.find((m) => m.name === model);
  const file = entry && entry.files.find((f) => f.type === type);
  if (!file) throw new Error(`chibi-runtime の catalog に ${name} がありません`);
  return file;
}

const post = (type, payload = {}, transfer = []) => self.postMessage({ type, ...payload }, transfer);
const log = (message) => post("log", { message: "[chibi] " + message });

let speaker = null;
let reader = null;
let abortController = null;

async function opfsRoot() {
  return navigator.storage.getDirectory();
}

async function opfsSize(key) {
  try {
    const f = await (await (await opfsRoot()).getFileHandle(key)).getFile();
    return f.size;
  } catch {
    return -1;
  }
}

// 3 ファイルとも catalog のサイズで揃っていれば保存済み。size は合計（engine.js の knownBytes と比べる）
async function checkCached() {
  let total = 0;
  for (const f of FILES) {
    const size = await opfsSize(f.opfsKey);
    if (size !== catalogFile(f.name).size) return { cached: false, size: 0 };
    total += size;
  }
  return { cached: true, size: total };
}

async function sha256Hex(bytes) {
  const d = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(d), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function readOpfs(key) {
  const f = await (await (await opfsRoot()).getFileHandle(key)).getFile();
  return new Uint8Array(await f.arrayBuffer());
}

async function writeOpfs(key, bytes) {
  const h = await (await opfsRoot()).getFileHandle(key, { create: true });
  const w = await h.createWritable();
  await w.write(bytes);
  await w.close();
}

// 1 ファイルを HF から取得して照合する（進捗は 3 ファイル合計で通知）
async function download(f, done, total) {
  const want = catalogFile(f.name);
  const url = urlOf(f.name);
  if (!url) throw new Error(`${f.name} の取得先がありません`);
  const res = await fetch(url, { signal: abortController.signal });
  if (!res.ok || !res.body) throw new Error(`${f.name} の取得に失敗: ${res.status} ${res.statusText}`);
  const reader = res.body.getReader();
  const bytes = new Uint8Array(want.size);
  let at = 0;
  for (;;) {
    const { done: end, value } = await reader.read();
    if (end) break;
    if (at + value.length > bytes.length) throw new Error(`${f.name} のサイズが catalog（${want.size} bytes）を超えました`);
    bytes.set(value, at);
    at += value.length;
    post("progress", { phase: "chibi モデル取得", loaded: done + at, total, abortable: true });
  }
  if (at !== want.size) throw new Error(`${f.name} のサイズが違います（${at} / ${want.size} bytes）`);
  const got = await sha256Hex(bytes);
  if (got !== want.sha256) throw new Error(`${f.name} の SHA-256 が catalog と一致しません`);
  return bytes;
}

async function init(msg) {
  const t0 = performance.now();
  const st = await checkCached();
  const files = {};
  if (!st.cached) {
    if (msg.sourceMode === "opfs_only") throw new Error("chibi モデルがブラウザ内 (OPFS) にありません");
    abortController = new AbortController();
    const total = FILES.reduce((n, f) => n + catalogFile(f.name).size, 0);
    let done = 0;
    try {
      for (const f of FILES) {
        if ((await opfsSize(f.opfsKey)) === catalogFile(f.name).size) {
          done += catalogFile(f.name).size;
          continue;
        }
        const bytes = await download(f, done, total);
        await writeOpfs(f.opfsKey, bytes);
        files[f.opfsKey] = bytes;
        done += bytes.length;
      }
    } catch (e) {
      if (e && e.name === "AbortError") {
        post("download_aborted");
        return;
      }
      throw e;
    } finally {
      abortController = null;
    }
    log(`モデルを取得して保存しました（${(total / 1048576).toFixed(1)} MiB）`);
  }
  for (const f of FILES) if (!files[f.opfsKey]) files[f.opfsKey] = await readOpfs(f.opfsKey);
  const words = new TextDecoder().decode(files["chibi-yomi-words.tsv"]);
  reader = await loadYomi(files["chibi-yomi-int4.gguf"], { words });
  speaker = await loadTts(files["chibi-tts-int4.gguf"], { reader });
  const totalSeconds = (performance.now() - t0) / 1000;
  log(`読み込み完了: 声 ${speaker.voices.join(" / ")}、${speaker.sampleRate} Hz、${build === "relaxed" ? "relaxed SIMD" : "SIMD"}`);
  post("ready", {
    kernelInfo: `chibi-runtime ${build === "relaxed" ? "relaxed SIMD" : "SIMD"} / 1 スレッド`,
    totalSeconds,
    codecDecoders: ["original"],
  });
}

function synthesize(msg) {
  if (!speaker) throw new Error("chibi モデルが読み込まれていません");
  const voice = speaker.voices.includes(msg.chibiVoice) ? msg.chibiVoice : speaker.voices[0];
  const t0 = performance.now();
  let r;
  try {
    r = speaker.speak(String(msg.text || ""), { voice });
  } catch (e) {
    // 日本語として読める部分が無い文（記号だけ・英字だけ等）は chibi-tts が例外にする。読み上げを止めないよう短い無音を返す
    if (!/Japanese sentences only/.test(String(e && e.message))) throw e;
    log(`読める部分が無いため無音にしました: ${String(msg.text || "").slice(0, 40)}`);
    r = { audio: new Float32Array(Math.round(speaker.sampleRate * 0.2)), sampleRate: speaker.sampleRate };
  }
  const took = (performance.now() - t0) / 1000;
  const audio = r.audio.length / r.sampleRate;
  post("result", { pcm: r.audio, sampleRate: r.sampleRate, stats: { audio, took, rtfx: took > 0 ? audio / took : 0, voice } }, [r.audio.buffer]);
}

async function clearOpfs() {
  const root = await opfsRoot();
  for (const f of FILES) {
    try {
      await root.removeEntry(f.opfsKey);
    } catch {}
  }
  speaker = null;
  post("opfs_status", { cached: false, size: 0 });
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    switch (msg.type) {
      case "abort_download":
        if (abortController) abortController.abort();
        break;
      case "check_opfs":
        post("opfs_status", await checkCached());
        break;
      case "clear_opfs":
        await clearOpfs();
        break;
      case "init":
        await init(msg);
        break;
      case "synthesize":
        synthesize(msg);
        break;
      case "load_voice":
        // 声色参照は chibi では使えない（固定 2 声）。engine.js の流れを止めないよう成功として返す
        post("voice_loaded");
        break;
      case "make_voice":
        throw new Error("chibi（軽量）では参照音声からの声色作成は使えません");
      case "set_webgpu":
        post("webgpu_updated", { useWebGpu: false });
        break;
      case "set_codec_decoder":
        post("codec_decoder_updated", { codecDecoder: "original" });
        break;
      case "probe_webgpu":
        break;
      default:
        throw new Error(`chibi Worker は ${msg.type} に対応していません`);
    }
  } catch (e) {
    post("error", { message: e && e.message ? e.message : String(e) });
  }
};

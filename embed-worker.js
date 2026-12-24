// ページ内の自然言語検索（embed）用の Worker。文章を「意味の近さを比べられる数値（ベクトル）」に変える。
// - モデルは日本語の文埋め込み ruri-v3-30m（名古屋大学、Apache-2.0）の int8 ONNX 変換版。推論は onnxruntime-web
//   （vendor/onnxruntime-web/、CPU）、トークナイザは @huggingface/tokenizers（vendor/hf-tokenizers/）
// - 最初の要求のときだけ、固定したリビジョンの 3 ファイルを HF から取得し、サイズと SHA-256 を照合して OPFS に保存する
// - 1 スレッドで動かす（300 段落で約 3 秒。読み上げや LLM と CPU を取り合わず、入れ子の Worker も要らない）
// module Worker として起動する（new Worker(url, { type: "module" })）

import * as ort from "./vendor/onnxruntime-web/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/hf-tokenizers/tokenizers.min.mjs";

const ONNX_BASE = "https://huggingface.co/onnx-community/ruri-v3-30m-ONNX/resolve/1b41a27f31213fc55a9c4653c067770e39406408/";
const TOK_BASE = "https://huggingface.co/cl-nagoya/ruri-v3-30m/resolve/24899e5de370b56d179604a007c0d727bf144504/";
const FILES = {
  model: { opfsKey: "ruri-v3-30m-int8.onnx", url: ONNX_BASE + "onnx/model_int8.onnx", size: 37048575, sha256: "bd07545fa4eb8e7765939536944da1138a7e61441d81633adfa1faf218df6bb1" },
  tokenizer: { opfsKey: "ruri-v3-30m-tokenizer.json", url: TOK_BASE + "tokenizer.json", size: 6724873, sha256: "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062" },
  config: { opfsKey: "ruri-v3-30m-tokenizer-config.json", url: TOK_BASE + "tokenizer_config.json", size: 3779, sha256: "34004511993472f15c7202074284c57788c161fb6567de164b8e0c0266f155e4" },
};
const PREFIX = { query: "検索クエリ: ", document: "検索文書: " }; // モデルが学習時に使った接頭辞
const PAD_ID = 3;
const MAX_TOKENS = 512;
const BATCH = 16;

const post = (type, payload = {}, transfer = []) => self.postMessage({ type, ...payload }, transfer);
let engine = null; // { session, tokenizer }

async function readCached(f) {
  try {
    const root = await navigator.storage.getDirectory();
    const file = await (await root.getFileHandle(f.opfsKey)).getFile();
    return file.size === f.size ? new Uint8Array(await file.arrayBuffer()) : null;
  } catch {
    return null;
  }
}

async function download(f, id, done, total) {
  const res = await fetch(f.url);
  if (!res.ok || !res.body) throw new Error(`検索用モデルの取得に失敗: ${res.status} ${res.statusText}`);
  const reader = res.body.getReader();
  const bytes = new Uint8Array(f.size);
  let at = 0;
  for (;;) {
    const { done: end, value } = await reader.read();
    if (end) break;
    if (at + value.length > f.size) throw new Error(`${f.opfsKey} のサイズが想定（${f.size} bytes）を超えました`);
    bytes.set(value, at);
    at += value.length;
    post("progress", { id, phase: "download", done: done + at, total });
  }
  if (at !== f.size) throw new Error(`${f.opfsKey} のサイズが違います（${at} / ${f.size} bytes）`);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("") !== f.sha256) throw new Error(`${f.opfsKey} の SHA-256 が一致しません`);
  const root = await navigator.storage.getDirectory();
  const w = await (await root.getFileHandle(f.opfsKey, { create: true })).createWritable();
  await w.write(bytes);
  await w.close();
  return bytes;
}

async function load(id) {
  if (engine) return;
  const data = {};
  for (const [k, f] of Object.entries(FILES)) data[k] = await readCached(f);
  const missing = Object.keys(FILES).filter((k) => !data[k]);
  const total = missing.reduce((n, k) => n + FILES[k].size, 0);
  let done = 0;
  for (const k of missing) {
    data[k] = await download(FILES[k], id, done, total);
    done += FILES[k].size;
  }
  if (missing.length) post("log", { message: `[embed] 検索用モデルを取得して保存しました（${(total / 1048576).toFixed(1)} MiB）` });
  const json = (b) => JSON.parse(new TextDecoder().decode(b));
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("./vendor/onnxruntime-web/", self.location.href).href;
  const t0 = performance.now();
  const tokenizer = new Tokenizer(json(data.tokenizer), json(data.config));
  const session = await ort.InferenceSession.create(data.model, { executionProviders: ["wasm"] });
  engine = { session, tokenizer };
  post("log", { message: `[embed] 検索用モデルを読み込みました（${((performance.now() - t0) / 1000).toFixed(1)} 秒）` });
}

// texts を順番どおりのベクトル（長さ 1 に正規化済み）にし、1 本の Float32Array（texts.length × dim）で返す
async function embed({ id, texts, kind }) {
  await load(id);
  const { session, tokenizer } = engine;
  const items = texts
    .map((t, i) => {
      let ids = tokenizer.encode(PREFIX[kind] + t).ids;
      if (ids.length > MAX_TOKENS) ids = [...ids.slice(0, MAX_TOKENS - 1), ids[ids.length - 1]];
      return { i, ids };
    })
    .sort((a, b) => a.ids.length - b.ids.length); // 長さの近いものをまとめて詰め物を減らす
  let out = null;
  let dim = 0;
  for (let k = 0; k < items.length; k += BATCH) {
    const b = items.slice(k, k + BATCH);
    const len = b[b.length - 1].ids.length;
    const ids = new BigInt64Array(b.length * len).fill(BigInt(PAD_ID));
    const mask = new BigInt64Array(b.length * len);
    b.forEach((x, r) =>
      x.ids.forEach((v, c) => {
        ids[r * len + c] = BigInt(v);
        mask[r * len + c] = 1n;
      })
    );
    const res = await session.run({
      input_ids: new ort.Tensor("int64", ids, [b.length, len]),
      attention_mask: new ort.Tensor("int64", mask, [b.length, len]),
    });
    const h = res[session.outputNames[0]];
    dim = h.dims[2];
    if (!out) out = new Float32Array(texts.length * dim);
    b.forEach((x, r) => {
      const v = out.subarray(x.i * dim, (x.i + 1) * dim); // 詰め物を除いた平均
      for (let c = 0; c < x.ids.length; c++) for (let j = 0; j < dim; j++) v[j] += h.data[(r * len + c) * dim + j];
      const norm = Math.hypot(...v) || 1;
      for (let j = 0; j < dim; j++) v[j] /= norm;
    });
    post("progress", { id, phase: "embed", done: Math.min(k + BATCH, items.length), total: items.length });
  }
  post("embedded", { id, vectors: out, dim }, [out.buffer]);
}

let chain = Promise.resolve();
self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type !== "embed") return;
  chain = chain.then(() => embed(m)).catch((e) => post("error", { id: m.id, message: e && e.message ? e.message : String(e) }));
};

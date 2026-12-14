# エンジンページ連携 API（engine.html）

`engine.html` は、拡張機能など外部から音声合成を受け付けるための常駐ページです。
デモ（`index.html`）と同じオリジンに置くため、デモで OPFS に保存したモデルをそのまま共有します。

## なぜ別ページか

pthreads 版 wasm は `SharedArrayBuffer` を使うため、ページが **crossOriginIsolated**（COOP/COEP）である必要があります。
Firefox 162 で実測したところ、拡張機能の内部（拡張ページ・バックグラウンド）や、一般の Web ページに注入した content script では、
どの方法でも crossOriginIsolated にできず、共有メモリを Worker に渡せませんでした（`DataCloneError`）。

| 試した方法 | 結果 |
|:--|:--|
| manifest の `cross_origin_embedder_policy` / `cross_origin_opener_policy`（MV2/MV3） | 効かない |
| 拡張ページで COI Service Worker | 拡張ページでは Service Worker 自体が使えない |
| about:config `dom.postMessage.sharedArrayBuffer.bypassCOOP_COEP.insecure.enabled` | それでも DataCloneError |
| 一般ページの content script | ページ側が COOP/COEP なしなら不可 |

1 スレッド（共有メモリなし）なら動きますが、RTFx 0.64（12 スレッドだと 5.4。Node 実測、MF Q8_0、7.3 秒の音声）で実用に届きません。
そこで、COOP/COEP 付きで配信される `engine.html` を「エンジンタブ」として開き、拡張からテキストを渡して合成する構成にしています。

## URL パラメータ

| パラメータ | 意味 |
|:--|:--|
| `model=small` | v5-Small（40 step）を使う（既定は MF） |
| `autoload=1` | OPFS にモデルが無い場合でも、確認なしでダウンロードして読み込む（開発・自動テスト用） |

OPFS にモデルが保存済みなら、`autoload` を付けなくても通信なしで自動的に読み込みます。

## プロトコル（window.postMessage）

ページと同じ window 上で `postMessage` をやり取りします（拡張では content script から送受信）。
`event.source === window` のメッセージだけを受け付けます。

### クライアント → エンジン（`channel: "irodori-client"`）

| type | フィールド | 説明 |
|:--|:--|:--|
| `hello` | – | 現在の `status` を返させる |
| `synthesize` | `id`, `text`, `jobId?`, `seed?`, `style?`, `steps?` | 1 件の合成要求。待ち行列に積まれ、順に処理される |
| `cancel` | `jobId?` | 指定した `jobId` の待ち行列を破棄する（省略時は全件）。実行中の 1 件は止まらない |

### エンジン → クライアント（`channel: "irodori-engine"`）

| type | フィールド | 説明 |
|:--|:--|:--|
| `status` | `version`, `state`, `info`, `model`, `queued`, `threads` | 状態が変わるたびに送信される |
| `result` | `id`, `jobId`, `pcm` (Float32Array, mono), `sampleRate`, `stats` | 合成結果 |
| `error` | `id`, `jobId`, `code`, `message` | `code`: `no_model` / `no_coi` / `error` / `bad_request` / `synth_failed` |

`state` は `init` → `no_coi` / `no_model` / `loading` → `ready`（失敗時は `error`）と変わります。
`no_model` の間に届いた要求は、すぐ `error`（`code: "no_model"`）で返されます。
`loading` 中に届いた要求は、読み込みが終わるまで待ち行列に残ります。

### 例（content script から）

```js
window.addEventListener("message", (ev) => {
  if (ev.source === window && ev.data?.channel === "irodori-engine" && ev.data.type === "result") {
    play(ev.data.pcm, ev.data.sampleRate);
  }
});
window.postMessage({ channel: "irodori-client", type: "synthesize", id: 1, text: "こんにちは。" }, location.origin);
```

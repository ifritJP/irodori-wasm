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
| `autoload=1` | OPFS にモデルが無い場合でも、確認なしでダウンロードして読み込む（開発・自動テスト用。**127.0.0.1 / localhost で配信している場合のみ有効**） |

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

## セキュリティ・悪用対策

| 想定される悪用 | 対策 |
|:--|:--|
| 他サイトが engine.html を操作して合成させる | `event.source === window` のメッセージだけを受け付ける。iframe の親や `window.open` 元からのメッセージは届かない。OPFS（モデル）もオリジンごとに分離されている |
| `engine.html?autoload=1` へのリンクや iframe を仕込み、訪問者に 1.65 GB のダウンロードと 3.6 GB のメモリ確保をさせる | `autoload` はローカルホスト配信時のみ有効。公開サイトでは常に確認ダイアログを経由する |
| iframe に埋め込んで「モデルを読み込む」を押させる（クリックジャッキング） | トップレベル以外では起動しない（JS 側）。加えて `frame-ancestors 'none'` と `X-Frame-Options: DENY` を付ける（`dist/_headers`・`coi-sw.js`・`serve.py`） |
| 拡張に偽のエンジンページを接続させ、読み上げ対象のテキストを受け取る | 拡張の background で接続元の URL を検証し、設定したエンジン URL と一致しない接続は切断する |

前提と限界:
- engine.html と同じページで動くスクリプト（ページ自身と、そのオリジンに注入される他の拡張機能）は API を使えます。これらはもともとページを自由に操作できるため、新たな権限は与えません。
- 読み上げるテキストはエンジンタブ内（利用者自身のブラウザ）で処理され、サーバーには送られません。
  ただし engine.html の JS は配信元（GitHub Pages 等）から読み込まれるため、配信元のリポジトリが改ざんされた場合は信頼できなくなります。
  気になる場合は、ローカル配信（`make serve`）のエンジンを選んでください。
- 第三者が自前の拡張から公開中の engine.html を使うこと自体は防げません。ただし計算もモデルの通信も利用者側で行われるため、
  配信元の負担は静的ファイルの配信だけです（デモページを公開しているのと同じ）。

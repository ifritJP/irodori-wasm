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
| `model=mf` | v5-Small-MF（4 step）を使う |
| `model=small` | v5-Small（40 step）を使う |
| `model=pdd2` | v5-Small-PDD（2 step、Voice Design 対応）を使う。**既定**（取得先が未設定の配信では MF が既定） |
| `model=chibi` | 軽量 TTS chibi-tts（約 10 MB、24 kHz、声は 2 種のみ）を使う（`version` 9 以降）。声色参照・Voice Design・`style`・`make_voice` は使えない（`set_voice` は受け付けるが効かない） |
| `chibivoice=mio` / `chibivoice=yamato` | chibi-tts の声を選ぶ（`version` 9 以降。指定が無い場合は `localStorage` の設定、既定 `mio`） |
| `decoder=original` / `decoder=w768-48k` / `decoder=w384-48k` | codec の decoder を選ぶ（`version` 8 以降。指定が無い場合は `localStorage` の設定、既定 `original`）。`w768-48k` / `w384-48k` は PDD モデルだけが持つ蒸留 decoder で、他のモデルでは `original` で合成する |
| `lowmem=1` / `lowmem=0` | 省メモリモード（TTS と LLM を交互にロード）を有効／無効にする（`version` 6 以降。指定が無い場合は `localStorage` の設定、既定 OFF） |
| `webgpu=1` / `webgpu=0` | WebGPU による音声デコード（codec）高速化を有効／無効にする（`version` 7 以降。指定が無い場合は `localStorage` の設定、既定 ON。非対応ブラウザでは自動で CPU 実行） |
| `autoload=1` | OPFS にモデル（TTS・要約用 LLM）が無い場合でも、確認なしでダウンロードして読み込む（開発・自動テスト用。**127.0.0.1 / localhost で配信している場合のみ有効**） |

OPFS にモデルが保存済みなら、`autoload` を付けなくても通信なしで自動的に読み込みます。

## プロトコル（window.postMessage）

ページと同じ window 上で `postMessage` をやり取りします（拡張では content script から送受信）。
`event.source === window` のメッセージだけを受け付けます。

### クライアント → エンジン（`channel: "irodori-client"`）

各要求には任意の文字列 `clientId` を付けられます（`version` 3 以降）。同じ `engine.html` タブを複数の拡張機能が同時に共有する場合、エンジンは要求に含まれていた `clientId` をそのまま応答（`status` 以外）に付けて返し、`cancel` もその `clientId` の要求だけに適用します。

| type | フィールド | 説明 |
|:--|:--|:--|
| `hello` | – | 現在の `status` を返させる |
| `synthesize` | `id`, `text`, `jobId?`, `clientId?`, `seed?`, `style?`, `voiceCaption?`, `lockVoice?`, `saveVoiceFromCaption?`, `steps?` | 1 件の合成要求。待ち行列に積まれ、順に処理される（`voiceCaption` は v5-Small の Voice Design 用。`saveVoiceFromCaption: true` で 1 ピース目のキャプション生成から `.voice.gguf` を作成・即適用し `result.voiceBytes` で返す） |
| `podcast` | `id`, `text`, `title?`, `jobId?`, `clientId?` | ページ本文を要約用 LLM でポッドキャスト風の読み上げ原稿にする。原稿は 1 文できるたびに `script_sentence` で返る（音声合成はしない。各文を `synthesize` に回すのは呼び出し側） |
| `llm_generate` | `id`, `user` または `prompt`, `jobId?`, `clientId?`, `sampling?`, `maxTokens?`, `priority?`, `split?` | 汎用 LLM 生成（`version` 3 以降）。`user`（`version` 4 以降、推奨）はユーザー発話だけのテキストで、エンジンが選択中の LLM のチャットテンプレートを付けて実行する。`prompt` はテンプレート込みの生プロンプトをそのまま実行する（`version` 3 互換。LFM3 の書式で書かれたものは他の LLM では品質が落ちる）。両方の指定はエラー。上限 16,000 文字（テンプレート込み）。1 行（`split="line"`、既定）または 1 文（`split="sentence"`）できるたびに `llm_line`、完了時に `llm_done` を返す。`maxTokens` は 1〜2000（既定 900）。`priority` は `"high"`（既定）または `"low"`（`high` の待ちが空のときだけ実行。実行中に `high` が来ても中断しない）。`sampling` は `{ temp?, topK?, topP?, repeatPenalty?, seed? }` |
| `set_voice` | `id`, `data` (ArrayBuffer / `null`), `clientId?` | 声色参照（`.voice.gguf`）を設定する。以後の `synthesize` すべてに効く。`null` で解除。モデル再読込後も自動で付け直す。画面には表示しない |
| `set_model` | `id`, `modelId` (`"mf"` / `"small"` / `"pdd2"`（`version` 5 以降）/ `"chibi"`（`version` 9 以降）), `clientId?` | TTS モデルを切り替える。OPFS に保存済みならそのまま自動ロード（省メモリモードかつ `standby` 時は `standby` のまま選択のみ更新）、未取得なら `no_model` 状態へ遷移する。取得先が未設定のモデル（HF 登録前の `pdd2` など）は `unavailable` エラー |
| `set_config` | `id`, `lowMemoryMode?` (boolean), `useWebGpu?` (boolean), `codecDecoder?` (`"original"` / `"w768-48k"` / `"w384-48k"`), `chibiVoice?` (`"mio"` / `"yamato"`), `clientId?` | 省メモリモード（`version` 6 以降）、WebGPU codec 高速化（`version` 7 以降）、codec decoder（`version` 8 以降。次の合成から効く。モデルに無い decoder は `original` で合成）、chibi-tts の声（`version` 9 以降。次の合成から効く）を切り替える。chibi-tts 選択中は省メモリモードでも LLM をアンロードしない（chibi は約 20 MB しか使わないため）。省メモリ ON 時はアイドル中の LLM をアンロードして即解放、OFF 時は `standby` のモデルを自動ロードする。`useWebGpu` はモデル再読込なしで動的に GPU 展開／破棄を切り替える |
| `make_voice` | `id`, `wav` (ArrayBuffer), `normalizeLufs?`, `clientId?` | 参照音声（16/24/32-bit PCM か 32-bit float の WAV、最長 120 秒）から `.voice.gguf` を作る。作った声はそのまま適用される。画面には表示しない |
| `cancel` | `jobId?`, `clientId?` | 指定した `jobId` の待ち行列（合成・LLM 生成）を破棄する（省略時は全件、`clientId` 指定時はそのクライアントの要求のみ）。実行中の合成 1 件は止まらない。LLM 生成は途中で止まる |

### エンジン → クライアント（`channel: "irodori-engine"`）

| type | フィールド | 説明 |
|:--|:--|:--|
| `status` | `version`, `state`, `info`, `modelId`, `model`, `queued`, `threads`, `lowMemoryMode`, `useWebGpu`, `codecDecoder`, `codecDecoders`, `ttsEngine`, `chibiVoice`, `chibiVoices`, `llmState`, `llmInfo`, `llmQueued`, `llmModelId`, `llmModel` | 状態が変わるたびに送信される。`version` 2 以降で `podcast` / `set_voice`、`version` 3 以降で `llm_generate` / `clientId` / `set_model`、`version` 4 以降で `llm_generate` の `user` と `llmModelId`（選択中の LLM の id）/ `llmModel`（表示名）、`version` 5 以降で `set_model` の `"pdd2"`、`version` 6 以降で `lowMemoryMode`・`standby` 状態・`set_config`、`version` 7 以降で `useWebGpu`、`version` 8 以降で `codecDecoder`（選択中の decoder）/ `codecDecoders`（読み込んだモデルが持つ decoder）、`version` 9 以降で `ttsEngine`（`"irodori"` / `"chibi"`）/ `chibiVoice` / `chibiVoices`に対応 |
| `result` | `id`, `jobId`, `clientId?`, `pcm` (Float32Array, mono), `sampleRate`, `stats`, `voiceBytes?` | 合成結果（`saveVoiceFromCaption: true` 時は生成した `.voice.gguf` の ArrayBuffer を `voiceBytes` に含む） |
| `script_sentence` | `id`, `jobId`, `clientId?`, `index`, `text` | `podcast` の原稿 1 文 |
| `script_done` | `id`, `jobId`, `clientId?`, `text`, `stats` | `podcast` の原稿が完成した（`text` は全文） |
| `llm_prefill` | `id`, `jobId`, `clientId?`, `done`, `total`, `reused` | `podcast` / `llm_generate` の prefill 進捗（1 バッチ＝256 tok ごとに通知） |
| `llm_line` | `id`, `jobId`, `clientId?`, `index`, `text` | `llm_generate` の出力 1 行または 1 文 |
| `llm_done` | `id`, `jobId`, `clientId?`, `text`, `stats` | `llm_generate` の生成が完了した（`text` は生出力全文） |
| `voice_result` | `id`, `clientId?`, `ok`, `applied` | `set_voice` の結果。`applied: false` はモデル読込後に適用されることを表す |
| `model_result` | `id`, `clientId?`, `ok`, `modelId`, `state` | `set_model` の結果 |
| `config_result` | `id`, `clientId?`, `ok`, `lowMemoryMode`, `useWebGpu`, `codecDecoder`, `chibiVoice` | `set_config` の結果（`version` 6 以降、`useWebGpu` は `version` 7 以降、`codecDecoder` は `version` 8 以降、`chibiVoice` は `version` 9 以降） |
| `voice_made` | `id`, `clientId?`, `data` (ArrayBuffer, .voice.gguf), `tookSeconds` | `make_voice` の結果 |
| `error` | `id`, `jobId`, `clientId?`, `code`, `message` | `code`: `no_model` / `no_coi` / `error` / `bad_request` / `synth_failed` / `bad_voice` / `llm_unavailable` / `llm_no_model` / `llm_error` / `llm_empty` / `llm_failed` / `unavailable`（`set_model` で取得先のないモデル）|

`state` は `init` → `no_coi` / `no_model` / `standby`（省メモリ ON・OPFS 取得済み）/ `loading` → `ready`（失敗時は `error`）と変わります。
`no_model` の間に届いた要求は、すぐ `error`（`code: "no_model"`）で返されます。
`standby` や `loading` 中に届いた要求は、必要な切替・読み込みが終わるまで待ち行列に残ります。
長い `text` はエンジンが句読点で約 60 字ずつに区切って順に合成し、PCM をつなげて 1 件の `result` で返します
（1 回の合成が長いと、固定 3.6 GB の wasm メモリを使い切って落ちるため。実測では声色ありで約 80 字、なしで約 110 字から失敗）。
それでも wasm が異常終了した場合は、その要求に `error` を返し、Worker を作り直してモデルと声色を読み直します（数秒）。

`llmState`（要約用 LLM）は `unavailable`（`wasm/lfm_web.wasm` が無い）/ `init` / `no_model` / `standby`（省メモリ ON・OPFS 取得済み）/ `loading` / `ready` / `busy` / `error` です。
LLM は TTS とは別の Worker で動き、エンジンタブの「モデル」で選んで「要約用 LLM を読み込む」で取得します（選択はエンジンページのオリジンに保存）。
モデルごとに OPFS に別々に保存されるので、切り替えても再ダウンロードは不要です。切り替えは読み込み中・生成中にはできません。
選べる LLM と各ライセンスは `web/irodori-common.js` の `LLM_MODELS` を参照してください（既定は LFM3-1.7B QAD-Q4_0、約 1.05 GB）。
OPFS に保存済みなら自動で読み込みます。入力は先頭 6000 文字までです。原稿生成と音声合成は並行して進みます。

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
| iframe に埋め込んで「モデルを読み込む」を押させる（クリックジャッキング） | トップレベル以外では起動しない（JS 側）。加えて `frame-ancestors 'none'` と `X-Frame-Options: DENY` を付ける（`out/dist/_headers`・`coi-sw.js`・`serve.py`） |
| 拡張に偽のエンジンページを接続させ、読み上げ対象のテキストを受け取る | 拡張の background で接続元の URL を検証し、設定したエンジン URL と一致しない接続は切断する |

前提と限界:
- engine.html と同じページで動くスクリプト（ページ自身と、そのオリジンに注入される他の拡張機能）は API を使えます。これらはもともとページを自由に操作できるため、新たな権限は与えません。
- 読み上げるテキストはエンジンタブ内（利用者自身のブラウザ）で処理され、サーバーには送られません。
  ただし engine.html の JS は配信元（GitHub Pages 等）から読み込まれるため、配信元のリポジトリが改ざんされた場合は信頼できなくなります。
  気になる場合は、ローカル配信（`make serve`）のエンジンを選んでください。
- 第三者が自前の拡張から公開中の engine.html を使うこと自体は防げません。ただし計算もモデルの通信も利用者側で行われるため、
  配信元の負担は静的ファイルの配信だけです（デモページを公開しているのと同じ）。

# irodori-wasm

日本語音声合成モデル **Irodori-TTS v5** (`v5-Small-PDD 2step`（既定） / `v5-Small-MF` / `v5-Small`) を、サーバー側推論なしで **Web ブラウザ単体（WebAssembly SIMD128 + Relaxed SIMD + pthreads + OPFS）** で高速動作させるランタイム＆デモページです。

[nyosegawa/irodori-cpu](https://github.com/nyosegawa/irodori-cpu)（Apache License 2.0）をベースに、WASM SIMD カーネル・4 GiB メモリ上限対策・ブラウザ用フロントエンドを追加した派生版です。
現在のランタイムは irodori-cpu 0.2.0 以降（`37305ce`）の `src/` に追従しています（音声エンコーダ MP3/AAC/Opus・HTTP サーバー・ネイティブ ISA 用カーネルは含みません）。

## オンラインデモ

- **GitHub Pages デモ**: https://ifritjp.github.io/irodori-wasm/
  - PC 版 Chrome / Edge / Firefox（空き RAM 16 GB 以上推奨）でそのまま試せます（初回のみモデル重み約 1.65 GB をブラウザへダウンロード）。

## 主な特徴

- **100% ブラウザ内推論**: 入力テキストや生成音声は外部サーバーへ一切送信されません。
- **高速な WASM SIMD128 / Relaxed SIMD カーネル**:
  - `i32x4.relaxed_dot_i8x16_i7x16_add`、FMA (`relaxed_madd`)、SIMD 7-bit 量子化、Fused Snake+量子化、8ch×6行 2D レジスタブロッキングを実装。
  - Ryzen 9 9900X（12 スレッド、MF Q8_0）で **RTFx 4.9x〜5.6x**（10 秒の音声を約 1.8〜2.0 秒で生成）。
- **4 GiB メモリ上限への最適化**:
  - MEMFS への 1.65 GB 二重保持を避け、OPFS / `fetch` / ローカルファイルから 16 MiB チャンクで直接 WASM リニアメモリ（固定 3600 MiB）へ読み込みます。
- **2 通りの重み管理**:
  - **ブラウザストレージ (OPFS)**: 初回ダウンロード後にキャッシュし、2 回目以降は通信なし・1 秒未満でロード。途中中断（`AbortController`）対応。
  - **ローカルファイルシステム**: `.gguf` をダウンロード保存し、OPFS を経由せず直接ファイルからロード。
- **codec decoder の選択**（irodori-cpu 0.2.0 の `codec_decoder`）:
  - PDD モデルの GGUF に同梱されている DeNA の蒸留 decoder `w768-48k` / `w384-48k` を選べます（デモの「codec decoder」、エンジンページの設定・`set_config.codecDecoder`）。`w768-48k` は original と同じように聞こえ、`w384-48k` は少し自然さが落ちる代わりに最速です。
  - Node 実測（PDD-2step Q8_0、int8、8 スレッド、2 文 8.2 秒）: codec は original 0.93 秒 → w768-48k 0.43 秒 → w384-48k 0.24 秒、全体の RTFx は 3.1x → 4.8x → 6.4x。
  - WebGPU codec でも同じ decoder を使います（CPU f32 との差: SwiftShader で 73〜77 dB）。
- **軽量 TTS chibi-tts（エンジンページのみ）**:
  - エンジンページのモデル選択「chibi-tts (軽量・約 10 MB・2 声)」（`set_model` の `"chibi"`、API `version` 9）で、Simulacra の [chibi-tts](https://github.com/simulacra-inc/chibi-tts)（450 万パラメータ）と読み推定の [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) を使えます。初回取得は約 10 MB、メモリは約 20 MB、1 スレッドで動きます。
  - ランタイムは npm の [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) 0.1.0 の tts / yomi を `web/vendor/chibi-runtime/` に無改変で置き、`web/chibi-worker.js`（module Worker）から使います。モデルは chibi-runtime の catalog が固定する HF のリビジョンから取り、SHA-256 を照合して OPFS に保存します。
  - 声は `mio` / `yamato` の 2 種（`set_config.chibiVoice`）。声色参照・Voice Design・感情スタイルは使えません。
- **Voice Design ＆ 特徴量履歴**:
  - `v5-Small` によるテキストからの声質デザイン（`voice_caption`）に対応。
  - 生成時の潜在特徴量（`latent`）を自動で OPFS 履歴に保存し、`v5-Small-MF`（5 倍速モデル）へ切り替えた後も同じ声で高速生成できます。

## 推奨動作環境

- **PC 版 Chrome / Edge / Firefox（最新版）**
- **空き RAM 16 GB 以上推奨**（WASM 固定リニアメモリ 3600 MiB を使用）
- **非対応**: Safari（WebAssembly Relaxed SIMD 非対応）、スマートフォン（メモリ上限のため）
- 配信サーバーには `Cross-Origin-Opener-Policy: same-origin` および `Cross-Origin-Embedder-Policy: require-corp` ヘッダが必要です（`out/dist/_headers` に同梱）。

## ビルド手順

Docker で、Emscripten 7.0.5 をイメージの digest で固定してビルドします（ホストに emsdk は不要です）。誰がビルドしても同一のバイナリになります。

```bash
make docker-build    # out/ に wasm（TTS・要約用 LLM）・Web 一式 (out/dist)・Firefox 拡張 zip・SHA256SUMS を出力
make docker-verify   # 任意: キャッシュなしで再ビルドし、バイト一致するか検証
make serve           # out/dist を http://127.0.0.1:8765/ で配信（ローカルプレビュー）
```

詳細は [docs/docker-build.md](docs/docker-build.md) を参照してください。
（`make dist` は Docker の中で使う内部ターゲットです。emsdk を有効にしたホストで直接実行することもできます。）

### エンジンページ（ブラウザ拡張との連携）

`engine.html` は、ブラウザ拡張などから閲覧中のページの選択範囲や本文を読み上げるための「エンジンページ」です。
Firefox の拡張内部では SharedArrayBuffer が使えないため、COOP/COEP 付きの「エンジンページ」（`engine.html`）をタブで開いて合成させます。
ページを要約し、ポッドキャスト風の原稿にしてから読み上げるモードもあります。要約にはブラウザ内の LLM（llama.cpp の WASM 版。ソースは [llm/](llm/README.md)）を使い、エンジンページで LFM3-1.7B（LFM Open License v1.0。年間売上 1,000 万米ドル以上の企業は商用利用不可）と Qwen3.5-2B（Apache-2.0）から選べます。
外部連携 API は [docs/engine-api.md](docs/engine-api.md) を参照してください。

Node.js でのベンチマーク用バイナリ（`build-simd/bench.js`）をビルドする場合：

```bash
make build-node
```

## Cloudflare Pages / GitHub Pages へのデプロイ

`make docker-build` で生成される `out/dist/` ディレクトリ（計 14 ファイル）をそのままデプロイできます。モデルの重み（約 1.65 GB）はブラウザから Hugging Face へ直接ダウンロードされます。

### Cloudflare Pages（推奨）
`_headers` によりサーバー側で `COOP` / `COEP` ヘッダが付与されるため、リロードなしで即座に動作します。

```bash
npx wrangler pages deploy out/dist
```

### GitHub Pages
GitHub Pages はカスタム HTTP ヘッダを設定できませんが、`out/dist/coi-sw.js`（同一オリジン専用の軽量 COOP/COEP 付与 Service Worker）と相対パス構成・`.nojekyll` を同梱しているため、プロジェクトページ（`https://<user>.github.io/<repo>/`）でもそのまま動作します。

- 初回アクセス時のみ Service Worker 登録後に自動で 1 回リロードされ、`crossOriginIsolated` が有効になります（Hugging Face への 1.65 GB ダウンロードは Service Worker を素通りします）。
- `out/dist/` の内容を `gh-pages` ブランチ等へ公開してください。

## ベンチマーク（参考実測）

環境: AMD Ryzen 9 9900X（12 スレッド）、モデル: `Irodori-TTS-1.3B-MF-v5-Q8_0.gguf`（int8 高速版）

| 実行環境 | RTFx ↑ | CER ↓ (20 文) | 話者類似度 ↑ |
|:--|--:|--:|--:|
| WASM SIMD（Node, 20 文計 169.2 秒） | **5.58x** | 0.0491 | 0.9181 |
| WASM SIMD（Chromium ブラウザ, 長文 12.76 秒） | **5.22x** | - | - |
| 参考: ネイティブ AVX-512 int8 (`irodori-cpu`) | 9.68x | 0.0577 | 0.9167 |

## 免責・利用上の注意

- 本ツールで生成される音声には、本家 PyTorch 版の電子透かし（SilentCipher）は付与されません。
- 生成音声のなりすまし・権利侵害・悪用は禁止されています。

## ライセンス・クレジット

- **ランタイム**: Apache License 2.0（[LICENSE](LICENSE) / [NOTICE.txt](NOTICE.txt)）
  - ベース: [nyosegawa/irodori-cpu](https://github.com/nyosegawa/irodori-cpu)
- **モデル重み**: MIT License
  - [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) / [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)
  - [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)
  - [dena-ai/Irodori-TTS-v5-Small-PDD-2step](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step)（v5-Small の DiT を 2 step に蒸留。Voice Design 対応。codec の蒸留 decoder `w768-48k` / `w384-48k` を含む）
  - GGUF 変換: [sakasegawa/Irodori-TTS-v5-Small-MF-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-MF-GGUF) / [sakasegawa/Irodori-TTS-v5-Small-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF) / [sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF)
  - chibi-tts / chibi-yomi / chibi-runtime（Simulacra、Apache-2.0）: [simulacra-inc/chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) / [simulacra-inc/chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi)（ランタイムは `web/vendor/chibi-runtime/` に同梱、LICENSE 同梱）
  - 以前の自作 PDD-2step GGUF（`tools/pdd_to_gguf.py` で作成、[ifritJP/Irodori-TTS-v5-Small-PDD-2step-GGUF](https://huggingface.co/ifritJP/Irodori-TTS-v5-Small-PDD-2step-GGUF)。蒸留 decoder なし）もローカルファイルとして読み込めます

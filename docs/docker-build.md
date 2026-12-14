# Docker による再現ビルド

ホストに emsdk を入れずに、誰がどこでビルドしても **バイト単位で同一の**
`irodori_web.js` / `irodori_web.wasm` を得るための手順です。
Firefox 拡張（addons.mozilla.org / AMO）へ提出する際の「ソースコードとビルド手順」としてそのまま使えます。

## 必要なもの

- Docker（BuildKit / buildx 有効。Docker Engine 23 以降は既定で有効）
- `make`（無い場合は下記「make を使わない場合」を参照）
- 初回のみ `emscripten/emsdk:7.0.5` イメージ（約 3.3 GB）のダウンロード

## 手順

```bash
make docker-build      # → out/ に成果物を出力
make docker-verify     # 任意: キャッシュなしで再ビルドし、SHA256SUMS が一致するか検証
```

### make を使わない場合

```bash
docker build -f docker/Dockerfile --target artifact --output type=local,dest=out .
```

## 出力 (`out/`)

| パス | 内容 |
|:--|:--|
| `wasm/irodori_web.js`, `wasm/irodori_web.wasm` | Firefox 拡張などに組み込む WASM 本体と Emscripten ローダ |
| `wasm/lfm_web.js`, `wasm/lfm_web.wasm` | 要約・ポッドキャスト原稿用 LLM（llama.cpp + LFM3。ソースは [llm/](../llm/README.md)） |
| `dist/` | Web デモ一式（`make dist` と同じ内容。拡張連携用の `engine.html` を含む） |
| `firefox-ext/irodori-firefox-ext-<ver>.zip` | Firefox 拡張サンプル（[firefox-ext/src/README.md](../firefox-ext/src/README.md)） |
| `SHA256SUMS` | 全成果物の sha256 |
| `BUILD_INFO.txt` | emcc / cmake バージョン、使用イメージ（digest 付き）、ソースツリーのハッシュ |
| `LICENSE`, `NOTICE.txt` | ライセンス表記（拡張へ同梱すること） |

拡張へ組み込む際は `out/wasm/` の 2 ファイルをコピーし、`sha256sum -c` 等で
`SHA256SUMS` と一致することを確認してください。

## 再現性のための固定事項

- **ツールチェーン**: `emscripten/emsdk:7.0.5` を **イメージ digest で固定**（`docker/Dockerfile` の `EMSDK_IMAGE`）。
  タグの再 push があっても中身が変わりません。
- **ビルドパス**: コンテナ内の `/src` に固定（ホストのチェックアウト場所に依存しない）。
- **llama.cpp**: `llm` ステージで GitHub から固定コミット（`LLAMA_CPP_COMMIT`）を取得し、
  `git rev-parse HEAD` で一致を確かめてから `llm/patches/llama.cpp-wasm.patch` を当てます。このステージだけネットワークを使います。
- **環境**: `LC_ALL=C.UTF-8`, `TZ=UTC`, `SOURCE_DATE_EPOCH=0`。
- **ビルドコンテキスト**: `.dockerignore` で `.git`・ビルド生成物・モデル重み・証明書・ログを除外し、
  ホストの状態が成果物へ混入しないようにしています。

実測（2026-12-14）: Docker ビルド結果は、ホストの emsdk 7.0.5 でビルドした既存成果物と sha256 が完全一致。
キャッシュなし再ビルドでも一致。

```
f41fa0cd28409d22384f88db89404784148f14c99db13a43f630f02e6b3634d5  irodori_web.js
4bca21feee472097304ae0626e9f1089c079f58067fb5af10e986b6dfcf89999  irodori_web.wasm
```
（ソース変更で当然変わります。上記はコミット時点の値）

## Emscripten を更新する場合

1. `docker pull emscripten/emsdk:<新バージョン>`
2. `docker inspect --format '{{index .RepoDigests 0}}' emscripten/emsdk:<新バージョン>` で digest を取得
3. `docker/Dockerfile` の `EMSDK_IMAGE` を `emscripten/emsdk:<新バージョン>@sha256:...` に更新
4. `make docker-verify` → ブラウザで動作確認 → コミット

一時的に試すだけなら `docker build --build-arg EMSDK_IMAGE=emscripten/emsdk:<ver> ...` でも差し替え可能です
（`BUILD_INFO.txt` に使用イメージが記録されます）。

## AMO 提出時のメモ

- Firefox の拡張内部では pthreads 版 wasm が動きません（crossOriginIsolated にできないため。[docs/engine-api.md](engine-api.md) を参照）。
  そのため拡張サンプルには wasm を同梱せず、COOP/COEP 付きで配信する `engine.html`（`out/dist/`）に合成させる構成にしています。
- 拡張 zip は `make docker-build` でバイト一致まで再現できます。zip の中身はすべて手書きの JS/HTML なので、
  AMO のソース提出は基本的に不要です（ミニファイも生成物もありません）。

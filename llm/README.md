# llm/ — 要約・ポッドキャスト原稿生成用 LLM（LFM3-1.7B, llama.cpp の WASM 版）

lfm3-wasm（このリポジトリ外の試作）から、ブラウザ用モジュール `lfm_web` のビルドに必要な部分だけを取り込んだものです。

- `wasm/lfm_api.cpp` / `lfm_api.h` / `web_main.cpp`: 最小 C API（読み込み・プロンプト処理・1 トークンずつ生成・KV の先頭再利用）
- `patches/llama.cpp-wasm.patch`: llama.cpp（コミット `a10292098171621ff1daae85e880f6db0c0aeea4`）に当てるパッチ
  （Q4_0×Q8_0 の 2×2 タイルカーネル（Relaxed SIMD）、op 別の時間計測（既定では無効））
- ビルドは `docker/Dockerfile` の `llm` ステージで行います（llama.cpp を固定コミットで取得 → パッチ適用 → `lfm_web.{js,wasm}`）。
  出力は `out/dist/wasm/lfm_web.{js,wasm}` です。

モデル: [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) の `LFM3-1.7B-QAD-Q4_0.gguf`（約 1.0 GB）。
重みは配布物に含めず、利用者のブラウザが Hugging Face から直接取得します（モデルのライセンスはモデルカードを参照）。

実測（Ryzen 9 9900X、12 スレッド、Node）: prefill 約 190〜230 tok/s、生成 約 42 tok/s。
約 400 字の記事からポッドキャスト原稿（約 200 トークン）を作るのに 約 6.5 秒。

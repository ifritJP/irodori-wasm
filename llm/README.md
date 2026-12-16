# llm/ — 要約・ポッドキャスト原稿生成用 LLM（LFM3-1.7B, llama.cpp の WASM 版）

lfm3-wasm（このリポジトリ外の試作）から、ブラウザ用モジュール `lfm_web` のビルドに必要な部分だけを取り込んだものです。

- `wasm/lfm_api.cpp` / `lfm_api.h` / `web_main.cpp`: 最小 C API（読み込み・プロンプト処理・1 トークンずつ生成・KV の先頭再利用）
- `patches/llama.cpp-wasm.patch`: llama.cpp（コミット `a10292098171621ff1daae85e880f6db0c0aeea4`）に当てるパッチ
  （Q4_0×Q8_0 の 2×2 タイルカーネル（Relaxed SIMD）、op 別の時間計測（既定では無効））
- ビルドは `docker/Dockerfile` の `llm` ステージで行います（llama.cpp を固定コミットで取得 → パッチ適用 → `lfm_web.{js,wasm}`）。
  出力は `out/dist/wasm/lfm_web.{js,wasm}` です。

モデル（エンジンページで選択）:
- [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) の `LFM3-1.7B-QAD-Q4_0.gguf`（約 1.0 GB、LFM Open License v1.0）
- [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) の `Qwen3.5-2B-Q4_0.gguf`（約 1.2 GB、Apache-2.0）。
  同じ WASM ビルドで動作確認済み（Node・12 スレッドで prefill 約 157 tok/s、生成 約 35 tok/s。LFM3 は約 216 / 44 tok/s）
重みは配布物に含めず、利用者のブラウザが Hugging Face から直接取得します（モデルのライセンスはモデルカードを参照）。

実測（Ryzen 9 9900X、12 スレッド、Node）: prefill 約 190〜230 tok/s、生成 約 42 tok/s。
約 400 字の記事からポッドキャスト原稿（約 200 トークン）を作るのに 約 6.5 秒。

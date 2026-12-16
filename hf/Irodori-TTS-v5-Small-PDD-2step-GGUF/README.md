---
license: mit
language:
  - ja
pipeline_tag: text-to-speech
base_model:
  - dena-ai/Irodori-TTS-v5-Small-PDD-2step
  - Aratako/Irodori-TTS-v5-Small
  - Aratako/Semantic-DACVAE-Japanese-32dim
base_model_relation: quantized
tags:
  - gguf
  - irodori-tts
  - irodori-wasm
  - distillation
  - few-step
---

# Irodori-TTS-v5-Small-PDD-2step GGUF (for irodori-wasm)

[dena-ai/Irodori-TTS-v5-Small-PDD-2step](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) を、ブラウザ内で動く音声合成エンジン [irodori-wasm](https://github.com/ifritJP/irodori-wasm) 用に 1 ファイルの GGUF（Q8_0）へ変換したものです。

PDD-2step は Aratako 氏の [Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) の DiT を、DeNA が Parallel Decoding Distillation で **2 step** に蒸留したモデルです。参照音声による声のクローンと、文章による声質指定（Voice Design）にそのまま対応します。

> [!IMPORTANT]
> このファイルは irodori-wasm 専用です。speech.cpp の GGUF レイアウトに、PDD 用の拡張（`irodori-tts.flow = "pdd"` と step ごとの出力ヘッド）を加えています。そのため **speech.cpp・irodori-cpu・llama.cpp などでは読み込めません**。

## ファイル

| ファイル | サイズ | SHA-256 |
|---|---|---|
| `Irodori-TTS-1.3B-v5-PDD2-Q8_0.gguf` | 1,658,412,896 B | `10d981ec2930173030dc12ce43be0b41ab3ed0a47bab4489224e4de3fa59f8ff` |

## 作り方

DiT 以外（テキストエンコーダ、話者・キャプションのエンコーダ、duration predictor、codec）は元モデルと同じなので、それらは [sakasegawa/Irodori-TTS-v5-Small-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF) の Q8_0 からそのまま複製しています。DiT の重みだけを PDD-2step のものに差し替え、元の型（Q8_0 / F32）に合わせて量子化しました。

- 変換スクリプト: irodori-wasm の `tools/pdd_to_gguf.py`
- 入力:
  - `sakasegawa/Irodori-TTS-v5-Small-GGUF`（revision `2ee8d8a2446038ea34ef09d55f5c0ad51251af33`）の `Irodori-TTS-1.3B-v5-Q8_0.gguf`（SHA-256 `b7e32a22df96c0de6c720b8f1fefcb44e4f4f2660e8e55d1ca310e703ac6cda7`）
  - `dena-ai/Irodori-TTS-v5-Small-PDD-2step`（revision `13233a00063cfd5fd7b8252fcc9a489771fba70e`）の `model.safetensors`（SHA-256 `d4743f3fd21c94ac15458dd920a7ba5c62a19f872676c2a886f3f2539fcb05e7`）
- 実行: `python tools/pdd_to_gguf.py <v5-Small Q8_0.gguf> <PDD model.safetensors> Irodori-TTS-1.3B-v5-PDD2-Q8_0.gguf 2`
- 同じ入力からは同じバイト列が得られます（再実行で SHA-256 の一致を確認済み）。

サンプリングはモデルカードの参照実装どおりです。

- cosine の時刻格子（t = 1, 0.7071, 0）の上で 2 step 進めます。
- 各 step は条件付きの forward を 1 回行うだけです（ガイダンスは蒸留済みのため CFG を使いません）。
- 出力層の step ごとのヘッドを使い分けます。

## 性能（irodori-wasm、WASM SIMD・int8・12 スレッド、Node での計測）

| モデル | step | 合成時間（39.6 秒分の 5 文） | RTFx |
|---|---|---|---|
| v5-Small-MF（sakasegawa Q8_0） | 4 | 7.2〜7.4 秒 | 5.3〜5.5 |
| **v5-Small-PDD-2step（本ファイル）** | 2 | 5.8〜6.0 秒 | 6.6〜6.8 |

- Voice Design（声質の説明文）を使う場合、40 step の v5-Small に比べて約 7.6 倍速く合成できます（RTFx 6.3 対 0.83）。
- 時間の大半は codec が占めるため、MF 4 step と比べた短縮は約 2 割です。
- 読みの正確さと音質の評価は[元のモデルカード](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step)を参照してください。元モデルより話者類似度と音質がやや下がる、とされています。

## ライセンスと利用上の制限

- Irodori-TTS v5-Small とその蒸留版 PDD-2step: Aratako 氏の著作物で、MIT License です（[LICENSE-MIT](LICENSE-MIT)）。PDD-2step は DeNA が元の重みから DiT を蒸留したもので、同じく MIT です。
- Semantic-DACVAE-Japanese-32dim（codec）: Aratako 氏の著作物で、モデルカード上は MIT です。Meta の [facebook/dacvae-watermarked](https://huggingface.co/facebook/dacvae-watermarked)（Apache License 2.0、[LICENSE-APACHE-2.0](LICENSE-APACHE-2.0)）からファインチューニングされています。
- テキスト・キャプションのエンコーダには [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m)（MIT）の重みとトークナイザが含まれます。
- GGUF への変換（DiT 以外のテンソルの配置）は [sakasegawa/Irodori-TTS-v5-Small-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF)（MIT）によるものです。

元モデルの倫理上の制限がそのまま適用されます。

1. **なりすまし禁止**: 本人（声優・著名人・公人などを含む）の明示的な同意なく、その声をクローンしたり、なりすましたりしないでください。
2. **偽情報の禁止**: 他人を欺くことや偽情報の拡散を目的としたディープフェイク・合成音声を生成しないでください。
3. **声の偶然の類似**: 参照音声を使わずに文章や説明文だけから生成した声が、偶然実在の人物に似ることがあります。これは潜在空間上の確率的な結果であり、特定の個人を再現する意図で学習したものではありません。
4. **免責**: 開発者は本モデルの悪用について責任を負いません。生成物の利用が各地域の法令に従っているかどうかは、利用者が責任を持って確認してください。

## 謝辞

- [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（元モデルと codec）
- [dena-ai/Irodori-TTS-v5-Small-PDD-2step](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step)（PDD 蒸留）
- [nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) と [sakasegawa/Irodori-TTS-v5-Small-GGUF](https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-GGUF)（GGUF レイアウトと変換済みの重み）

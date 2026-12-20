<p align="center"><img src="assets/banner.png" alt="chibi-runtime" width="768"></p>

<p align="center">The chibi speech and language models in the browser, as small WebAssembly modules written in Rust.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#your-own-model">Your own model</a> · <a href="#development">Development</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Models: asr, tts, yomi and llm" src="assets/badges/models.svg">
  <img alt="WebAssembly: 160 to 286 KB per model" src="assets/badges/wasm.svg">
  <img alt="SIMD on one thread" src="assets/badges/simd.svg">
  <img alt="Rust 2024 edition" src="assets/badges/rust.svg">
</p>

chibi-runtime is in development, and the model files are not published yet.

## Benchmarks

Each model in Chrome on an Apple M5, on one thread: chibi-asr on 500 sentences of JSUT, chibi-tts reading sentences with
chibi-yomi, and chibi-llm replying to 60 prompts. The SIMD column is for browsers without relaxed SIMD.

<table><tr>
<td><img src="assets/benchmarks-speed.png" alt="Times faster than real time in the browser" width="420"></td>
<td><img src="assets/benchmarks-memory.png" alt="WebAssembly memory and model file size" width="420"></td>
</tr></table>

| Model | Weights | Relaxed SIMD | SIMD | Memory | Model file | Module |
|---|---|---|---|---|---|---|
| chibi-asr | int8 | 29.7× real time | 20.6× real time | 61.3 MB | 30.0 MB | 286 KB |
| chibi-tts with chibi-yomi | int4 | 57.1× real time | 40.9× real time | 10.3 MB | 3.1 MB | 160 KB |
| chibi-yomi | int4 | 10.1 ms per sentence | 14.2 ms | 10.7 MB | 6.8 MB | 210 KB |
| chibi-llm | int8 | 16.1 ms per token | 16.3 ms | 88.9 MB | 71.3 MB | 195 KB |

Times faster than real time is the length of the audio divided by the time it took. chibi-asr's includes the half second
of silence it reads on each side of an utterance, and chibi-llm reads a prompt at 1.16 ms per token (1.87 ms with SIMD).

## Architecture

<p align="center"><img src="assets/architecture.png" alt="How chibi-runtime runs the models in a page" width="900"></p>

Each model is a WebAssembly module that runs one model file on one thread, with relaxed SIMD where the browser has it
and SIMD elsewhere; chibi-tts reads its text with chibi-yomi's module. The modules share chibi-core, which reads GGUF
files and multiplies matrices with weights in float32, float16, int8 or int4. Nothing is sent to a server.

## Install

```sh
npm install chibi-runtime
```

The package holds the four modules (1.9 MB in all). In the browser it needs WebAssembly SIMD; Node.js 22 or later also
runs it.

## Quick start

Each model has its own entry, so that a bundler takes only the modules a page uses. `load` fetches the model file from
Hugging Face by name, checks its SHA-256 and keeps it in the browser's cache, so a second visit downloads nothing:

```js
import { load as loadAsr } from "chibi-runtime/asr";
import { load as loadTts } from "chibi-runtime/tts";
import { load as loadLlm } from "chibi-runtime/llm";

const recognizer = await loadAsr("chibi-asr");               // int8; "chibi-asr:int4" for the smaller file
const result = JSON.parse(recognizer.recognize(samples));    // samples: an Int16Array at 16 kHz
console.log(result.sel, result.kana);                        // the text, and its reading in katakana

const speaker = await loadTts("chibi-tts");                  // reads the text with chibi-yomi
const { audio, sampleRate } = speaker.speak("今日はいい天気ですね。", { voice: "mio" });

const chat = await loadLlm("chibi-llm");
const reply = chat.reply(card, [{ role: "user", content: "ただいま、今日めっちゃ疲れた。" }]);   // card: the character
```

A name alone means int8 for chibi-asr and chibi-llm and int4 for chibi-tts and chibi-yomi; `:int8` or `:int4` picks the
other. `chibi-runtime/yomi` gives chibi-yomi's Reader on its own. Run each model in a Web Worker, as `web/*.worker.mjs`
does, so that the page stays responsive.

To serve the files from your own server, download them in the layout of the Hugging Face repositories, at the revision
`catalog` gives for each, and pass the folder as `base`. Every file a model needs then comes from there, chibi-yomi's
dictionary included, and is checked all the same:

```sh
hf download simulacra-inc/chibi-tts chibi-runtime/chibi-tts-int4.gguf --revision <revision> --local-dir models/chibi-tts
hf download simulacra-inc/chibi-yomi chibi-runtime/chibi-yomi-int4.gguf words.tsv --revision <revision> --local-dir models/chibi-yomi
```

```js
const speaker = await loadTts("chibi-tts", { base: "/models" });
```

`hub` names a mirror of Hugging Face with the same paths and API instead.

## Your own model

A model you trained or fine-tuned with chibi-asr, chibi-tts (`add-voice` too), chibi-yomi or chibi-llm runs the same
way. Convert its checkpoint with the model's converter in `reference/` of a clone of this repository (uv sets up its
environment), upload the file to a repository on the Hub under `chibi-runtime/`, as the catalog's repositories have it,
and load the repository by its ID:

```sh
cd reference/tts
uv run python convert.py <your checkpoint> chibi-tts-int4.gguf --weights q4
hf upload you/your-chibi-tts chibi-tts-int4.gguf chibi-runtime/chibi-tts-int4.gguf
```

```js
const speaker = await loadTts("you/your-chibi-tts");          // main; { revision } for a branch, tag or commit
```

The converter takes any checkpoint whose config.json the pinned reference package reads, and refuses the others; for
chibi-llm, convert what `chibi-llm vocab` writes. `load` checks the file against the size and SHA-256 the Hub's API
gives and keeps it in the cache as it does the catalog's. A chibi-yomi repository may hold its own `words.tsv`; without
one, the Reader uses chibi-yomi's dictionary. To try a file before uploading it, pass its bytes, as in
`loadTts(new Uint8Array(await file.arrayBuffer()))`. Writing `base_model: simulacra-inc/chibi-tts` and the tag
`chibi-runtime` in the repository's card lets others find it.

## Development

```sh
git clone https://github.com/simulacra-inc/chibi-runtime.git
cd chibi-runtime
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
node tools/build.mjs        # dist/<model>/web/<simd|relaxed>/
node tools/serve.mjs        # http://127.0.0.1:8800/, a page that tries the models
```

The page lists the model files written in `models.local.json`, which stays out of Git:

```json
[{ "id": "tts-small", "family": "tts", "label": "int4", "path": "~/models/chibi-tts-int4.gguf" }]
```

The model repositories, [chibi-asr](https://github.com/simulacra-inc/chibi-asr),
[chibi-tts](https://github.com/simulacra-inc/chibi-tts), [chibi-yomi](https://github.com/simulacra-inc/chibi-yomi) and
[chibi-llm](https://github.com/simulacra-inc/chibi-llm), give the checkpoints and the Python package that is the
reference for what each model computes. `reference/<model>/` pins that package by commit and converts a checkpoint to
this repository's GGUF file, and its `dump.py` writes what the reference computes on fixed inputs, which a check
compares the runtime with:

```sh
cd reference/asr
uv run python convert.py ~/chibi-asr/runs/base out/chibi-asr-int8.gguf --weights q8
uv run python dump.py ~/chibi-asr/runs/base out/clips clips/*.wav
cd ../..
cargo run --release -p chibi-asr --example check-asr -- reference/asr/out/chibi-asr-int8.gguf reference/asr/out/clips
node tools/bench/browser.mjs asr --file model=<model.gguf> --file audio=<audio.bin> --file meta=<audio.json>
```

With float32 files the runtimes give what the reference gives: the same texts, readings, durations and replies.

## Acknowledgements

- The model files use the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) format of ggml (MIT) and its
  Q8_0 and Q4_1 blocks.
- [wasm-bindgen](https://github.com/wasm-bindgen/wasm-bindgen) and [serde_json](https://github.com/serde-rs/json) (MIT or
  Apache-2.0).
- The page uses [M PLUS Rounded 1c](https://fonts.google.com/specimen/M+PLUS+Rounded+1c) (SIL Open Font License).
- The benchmarks use [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut) basic5000.

## License

The code is under the Apache License 2.0 ([LICENSE](LICENSE)). Each model's weights have the license of its repository.

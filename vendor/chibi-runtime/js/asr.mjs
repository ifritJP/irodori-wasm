// chibi-asr from the npm package: its build for this browser, a model file, and a Recognizer of it.
import { modelFile } from "./fetch.mjs";
import { initialised, place, relaxed } from "./load.mjs";

/** chibi-asr's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/asr/web/relaxed/chibi_asr.js"), new URL("../dist/asr/web/relaxed/chibi_asr_bg.wasm", import.meta.url))
  : initialised(await import("../dist/asr/web/simd/chibi_asr.js"), new URL("../dist/asr/web/simd/chibi_asr_bg.wasm", import.meta.url));

/**
 * A Recognizer of `model`: "chibi-asr" or "chibi-asr:int4", a repository on the Hub laid out as chibi-asr's, or the
 * file's bytes; `options` say where the file comes from.
 */
export async function load(model = "chibi-asr", options = {}) {
  const asr = await runtime();
  place(asr, await modelFile("chibi-asr", model, options));
  return asr.Recognizer.from_reserved();
}

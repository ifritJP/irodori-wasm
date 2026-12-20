import type { FetchOptions, Model } from "./index.js";
import type * as Asr from "../dist/asr/web/simd/chibi_asr.js";

/** chibi-asr's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Asr>;
/** A Recognizer of `model`, "chibi-asr" by default. */
export declare function load(model?: Model, options?: FetchOptions): Promise<Asr.Recognizer>;

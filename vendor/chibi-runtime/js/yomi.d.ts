import type { FetchOptions, Model } from "./index.js";
import type * as Yomi from "../dist/yomi/web/simd/chibi_yomi.js";

/** chibi-yomi's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Yomi>;
/**
 * A Reader of `model`, "chibi-yomi" by default, with the English word dictionary: a Hub repository's own words.tsv
 * where it has one, and the catalog's otherwise. `words` is the dictionary's text instead, or false for none.
 */
export declare function load(model?: Model, options?: FetchOptions & { words?: string | false }): Promise<Yomi.Reader>;

import type { FetchOptions, Model } from "./index.js";
import type * as Tts from "../dist/tts/web/simd/chibi_tts.js";
import type { Reader } from "../dist/yomi/web/simd/chibi_yomi.js";

export interface Utterance { ids: number[]; stress: number[]; text: string }
export interface SpeakOptions { voice?: string | number; speed?: number }

export declare class Speaker {
  constructor(synthesizer: Tts.Synthesizer, reader: Reader);
  readonly synthesizer: Tts.Synthesizer;
  readonly reader: Reader;
  readonly voices: string[];
  readonly sampleRate: number;
  /** A sentence's utterances: one, or more where it has more phonemes than the model takes. */
  utterances(sentence: string): Utterance[];
  /** The samples of one utterance. */
  synthesize(utterance: Utterance, options?: SpeakOptions): Float32Array;
  /** Text, split into sentences, spoken. */
  speak(text: string, options?: SpeakOptions): { audio: Float32Array; sampleRate: number; phonemes: { sentence: string; text: string }[] };
}

/** chibi-tts's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Tts>;
/** A Speaker of `model`, "chibi-tts" by default, reading with `reader` or chibi-yomi int4 from `base` or `hub`. */
export declare function load(model?: Model, options?: FetchOptions & { reader?: Reader }): Promise<Speaker>;

/** Scales the whole clip down where it peaks above 0.99, which would clip in a 16-bit file. */
export declare function limitPeak(audio: Float32Array): void;

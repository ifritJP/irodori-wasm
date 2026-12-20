/// <reference lib="esnext.disposable" />
/* tslint:disable */
/* eslint-disable */

export class Synthesizer {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * The frames of each token in the last call.
     */
    durations(): Uint32Array;
    /**
     * The model in the GGUF file written where `reserve` pointed.
     */
    static from_reserved(): Synthesizer;
    /**
     * The most ids an utterance may have, edge tokens included.
     */
    max_tokens(): number;
    /**
     * Values of the pitch mark the model reads.
     */
    pitch_values(): number;
    sample_rate(): number;
    /**
     * The input symbols in id order, for js/frontend.js's reader.
     */
    symbols(): string[];
    /**
     * Audio at the model's sample rate. `noise` and `phase_white`, when not empty, replace the generated noise and the
     * white noise of the phase noise, for comparing with PyTorch.
     */
    synthesize(ids: Uint32Array | number[], stress: Uint32Array | number[], voice: number, speed: number, pitch_shift: number, pitch_range: number, seed: number, noise: Float32Array | number[], phase_white: Float32Array | number[]): Float32Array;
    /**
     * The voices' names, by the index `synthesize` takes.
     */
    voices(): string[];
}

export function heap(): Float64Array;

export function reserve(length: number): number;

export function reset_peak(): void;

export function wasm_memory(): any;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_synthesizer_free: (a: number, b: number) => void;
    readonly heap: () => [number, number];
    readonly reserve: (a: number) => [number, number, number];
    readonly reset_peak: () => void;
    readonly synthesizer_durations: (a: number) => [number, number];
    readonly synthesizer_from_reserved: () => [number, number, number];
    readonly synthesizer_max_tokens: (a: number) => number;
    readonly synthesizer_pitch_values: (a: number) => number;
    readonly synthesizer_sample_rate: (a: number) => number;
    readonly synthesizer_symbols: (a: number) => [number, number];
    readonly synthesizer_synthesize: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => [number, number, number, number];
    readonly synthesizer_voices: (a: number) => [number, number];
    readonly wasm_memory: () => any;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __externref_drop_slice: (a: number, b: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;

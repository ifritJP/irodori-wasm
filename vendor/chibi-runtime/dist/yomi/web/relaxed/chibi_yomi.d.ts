/// <reference lib="esnext.disposable" />
/* tslint:disable */
/* eslint-disable */

export class Reader {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Adds a word of four or more Latin letters, or a phrase of words joined by single spaces, or replaces its
     * reading; the reading is katakana and ー.
     */
    add_word(word: string, reading: string): void;
    /**
     * The model in the GGUF file written where `reserve` pointed.
     */
    static from_reserved(): Reader;
    /**
     * A sentence in NFKC -> {"tokens": the readings with their marks, "reading": the kana, "long": whether each mora is
     * long} as JSON. A sentence longer than the model reads gives empty readings and an "error".
     */
    read(text: string): string;
    /**
     * A sentence in NFKC -> layer 1 of layout ja-l1-1 as JSON: {"layout": "ja-l1-1", "symbols", "pitch" (0 to 3),
     * "tokens"}. Vowels are not devoiced: the voice model's rule devoice-v2 does that. A sentence that cannot be read
     * gives no symbols and an "error".
     */
    read_layer1(text: string): string;
    /**
     * Replaces the English words with those of a dictionary file (the line chibi-yomi-words 2, then a word or phrase, a
     * tab and its kana a line) and returns how many there are. A file that is not one throws and leaves the words as
     * they were.
     */
    set_dictionary(tsv: string): number;
}

export function heap(): Float64Array;

export function reserve(length: number): number;

export function reset_peak(): void;

export function wasm_memory(): any;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_reader_free: (a: number, b: number) => void;
    readonly heap: () => [number, number];
    readonly reader_add_word: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly reader_from_reserved: () => [number, number, number];
    readonly reader_read: (a: number, b: number, c: number) => [number, number];
    readonly reader_read_layer1: (a: number, b: number, c: number) => [number, number];
    readonly reader_set_dictionary: (a: number, b: number, c: number) => [number, number, number];
    readonly reserve: (a: number) => [number, number, number];
    readonly reset_peak: () => void;
    readonly wasm_memory: () => any;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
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

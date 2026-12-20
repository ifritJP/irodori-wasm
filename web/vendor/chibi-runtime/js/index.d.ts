export interface CatalogFile { type: string; file: string; size: number; sha256: string }
export interface CatalogModel { name: string; crate: string; repository: string; type: string; revision: string | null; files: CatalogFile[] }
export declare const catalog: { models: CatalogModel[] };

/**
 * A model to load: a name of the catalog ("chibi-tts", "chibi-tts:int8"), a repository on the Hugging Face Hub laid out
 * as the catalog's ("you/your-chibi-tts", "you/your-chibi-tts:int8", with chibi-runtime/chibi-tts-int4.gguf in it), or
 * the model file itself.
 */
export type Model = string | Uint8Array | ArrayBuffer;

export interface FetchOptions {
  /** A catalog name's model file from here instead (a file: URL in Node), checked against the catalog all the same. */
  url?: string | URL;
  /**
   * A folder laid out as the Hugging Face repositories are, <model>/<file> (chibi-tts/chibi-runtime/chibi-tts-int4.gguf,
   * chibi-yomi/words.tsv): every file a catalog name needs comes from there, checked against the catalog.
   */
  base?: string | URL;
  /** The Hugging Face host, or a mirror with the same paths and API; https://huggingface.co by default. */
  hub?: string;
  /** The branch, tag or commit of a repository on the Hub; main by default. The catalog pins its own names. */
  revision?: string;
  /** Gets the fraction received, where the length is known. */
  progress?: (fraction: number) => void;
  /** false neither reads nor keeps the file in Cache Storage. */
  cache?: boolean;
}

/** The catalog's model and file for a name: "chibi-asr", "chibi-asr:int4", or "chibi-yomi:words". */
export declare function resolve(name: string): { entry: CatalogModel; file: CatalogFile };
/** Where a catalog name's file is fetched from: `url`, `base`, or the Hub (null while its model is not uploaded). */
export declare function urlOf(name: string, options?: Pick<FetchOptions, "url" | "base" | "hub">): string | null;
/** The bytes of a catalog name's file, checked against the catalog's size and SHA-256. */
export declare function fetchModel(name: string, options?: FetchOptions): Promise<Uint8Array>;
/** The text of a catalog name's file, such as "chibi-yomi:words". */
export declare function fetchText(name: string, options?: FetchOptions): Promise<string>;
/** The bytes of a file in a repository on the Hub, checked against the size and hash its API gives; null if absent. */
export declare function repositoryFile(repository: string, file: string, options?: FetchOptions): Promise<Uint8Array | null>;

/** Whether this browser has relaxed SIMD, and so which build the model modules load. */
export declare const relaxed: boolean;
export declare const build: "relaxed" | "simd";
export declare function fetchBytes(url: string | URL, progress?: (fraction: number) => void): Promise<Uint8Array>;
/** Writes a model file into a model module's memory, for its from_reserved to read. */
export declare function place(module: { reserve(length: number): number; wasm_memory(): WebAssembly.Memory }, bytes: Uint8Array): void;
export declare function memoryMB(module: { wasm_memory(): WebAssembly.Memory }): number;

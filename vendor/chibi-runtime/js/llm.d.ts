import type { FetchOptions, Model } from "./index.js";
import type * as Llm from "../dist/llm/web/simd/chibi_llm.js";

export interface Message { role: "user" | "assistant"; content: string }
export interface ChatFormat { head: string; user: string; assistant: string; end: string; first_user: string; turns: number }
export interface ReplyOptions { temperature?: number; topK?: number; topP?: number; penalty?: number; max?: number; greedy?: boolean }

/** The prompt for `messages`, as chibi_llm.infer.prompt writes it with the chat format of the model file. */
export declare function prompt(chat: ChatFormat, card: string, messages: Message[]): string;

export declare class Chat {
  constructor(llm: Llm.Llm);
  readonly llm: Llm.Llm;
  readonly chat: ChatFormat;
  readonly sampling: { temperature: number; top_k: number; top_p: number; repetition_penalty: number; max_new_tokens: number };
  /** The reply to `messages`, with the file's sampling settings or `options`. */
  reply(card: string, messages: Message[], options?: ReplyOptions): string;
}

/** chibi-llm's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export declare function runtime(): Promise<typeof Llm>;
/** A Chat of `model`, "chibi-llm" by default; `seed` seeds its sampling. */
export declare function load(model?: Model, options?: FetchOptions & { seed?: number }): Promise<Chat>;

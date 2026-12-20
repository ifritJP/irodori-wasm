// chibi-llm from the npm package: its build for this browser, a model file, and a Chat that replies in the chat
// format and with the sampling settings the model file holds, as the chibi-llm package's infer.reply does.
import { modelFile } from "./fetch.mjs";
import { initialised, place, relaxed } from "./load.mjs";

/** chibi-llm's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/llm/web/relaxed/chibi_llm.js"), new URL("../dist/llm/web/relaxed/chibi_llm_bg.wasm", import.meta.url))
  : initialised(await import("../dist/llm/web/simd/chibi_llm.js"), new URL("../dist/llm/web/simd/chibi_llm_bg.wasm", import.meta.url));

// Python's str.format with named fields, as chibi_llm.infer.render fills chat.first_user.
const format = (template, fields) => template.replace(/\{\{|\}\}|\{(\w+)\}/g, (all, name) => (name === undefined ? all[0] : fields[name]));

/**
 * The prompt for `messages`, [{role, content}] alternating user and assistant and ending with the user, the card in
 * the first user turn, keeping the last `chat.turns` exchanges: chibi_llm.infer.prompt with `chat` from the model file.
 */
export function prompt(chat, card, messages) {
  if (messages.length % 2 === 0) throw new Error("the conversation must end with the user's utterance");
  let text = chat.head;
  messages.slice(-(2 * chat.turns - 1)).forEach((m, k) => {
    const role = k % 2 === 0 ? "user" : "assistant";
    if (m.role !== role) throw new Error(`message ${k} is ${m.role}, expected ${role}`);
    text += role === "user" ? chat.user + (k === 0 ? format(chat.first_user, { card, text: m.content }) : m.content)
                            : chat.assistant + m.content + chat.end;
  });
  return text + chat.assistant;
}

export class Chat {
  /** `llm` is chibi-llm's Llm. */
  constructor(llm) {
    this.llm = llm;
    const { chat, sampling } = JSON.parse(llm.defaults());
    this.chat = chat;
    this.sampling = sampling;
  }

  /**
   * The reply to `messages` as text. `options` replace the file's sampling settings: temperature, topK, topP, penalty and
   * max; `greedy: true` takes the likeliest token each step. The cache keeps what the next prompt shares with this one.
   */
  reply(card, messages, options = {}) {
    const s = this.sampling;
    const greedy = options.greedy === true;
    const r = JSON.parse(this.llm.reply(this.llm.encode(prompt(this.chat, card, messages)), options.max ?? s.max_new_tokens,
                                        greedy ? 0 : options.temperature ?? s.temperature, greedy ? 0 : options.topK ?? s.top_k,
                                        greedy ? 1 : options.topP ?? s.top_p, greedy ? 1 : options.penalty ?? s.repetition_penalty));
    return r.text.trim();
  }
}

/**
 * A Chat of `model`: "chibi-llm" or "chibi-llm:int4", a repository on the Hub laid out as chibi-llm's, or the file's
 * bytes. `seed` seeds its sampling; the other options say where the file comes from.
 */
export async function load(model = "chibi-llm", { seed, ...options } = {}) {
  const llm = await runtime();
  place(llm, await modelFile("chibi-llm", model, options));
  return new Chat(llm.Llm.from_reserved(seed ?? crypto.getRandomValues(new Uint32Array(1))[0]));
}

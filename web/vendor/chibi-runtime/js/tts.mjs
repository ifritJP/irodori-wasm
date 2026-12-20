// chibi-tts from the npm package: its build for this browser, a model file, and a Speaker that reads Japanese
// text with chibi-yomi and speaks it, sentence by sentence, as chibi-tts's demo does.
import { modelFile } from "./fetch.mjs";
import { finished, reader as symbolReader, sentences, shorter } from "./frontend.js";
import { initialised, place, relaxed } from "./load.mjs";
import { load as loadReader } from "./yomi.mjs";

/** chibi-tts's wasm-bindgen module, built with relaxed SIMD where the browser has it and with SIMD elsewhere. */
export const runtime = async () => relaxed
  ? initialised(await import("../dist/tts/web/relaxed/chibi_tts.js"), new URL("../dist/tts/web/relaxed/chibi_tts_bg.wasm", import.meta.url))
  : initialised(await import("../dist/tts/web/simd/chibi_tts.js"), new URL("../dist/tts/web/simd/chibi_tts_bg.wasm", import.meta.url));

const PITCH = ["", "L", "H", "F"];
// The model sometimes peaks above 1.0, which would clip in a 16-bit file; the whole clip is then scaled down.
const PEAK = 0.99;

export class Speaker {
  /** `synthesizer` is chibi-tts's Synthesizer and `reader` chibi-yomi's Reader, with its dictionary set. */
  constructor(synthesizer, reader) {
    this.synthesizer = synthesizer;
    this.reader = reader;
    this.voices = synthesizer.voices();
    this.sampleRate = synthesizer.sample_rate();
    this.maxTokens = synthesizer.max_tokens();
    this.pitchValues = synthesizer.pitch_values();
    this.frontend = symbolReader(synthesizer.symbols());
  }

  /** A sentence's utterances, {ids, stress, text}: one, or more where it has more phonemes than the model takes. */
  utterances(sentence) {
    const layer = JSON.parse(this.reader.read_layer1(sentence.normalize("NFKC").trim()));
    const result = layer.symbols.length ? this.frontend.fromLayer1(layer.symbols, layer.pitch, this.pitchValues) : null;
    if (!result) return [];
    if (result.ids.length <= this.maxTokens - 12) {
      return [{ ids: result.ids, stress: result.stress, text: result.symbols.map((s, i) => s + PITCH[result.stress[i]]).join(" ") }];
    }
    return shorter(sentence).flatMap((part) => this.utterances(part));
  }

  /** The samples of one utterance. `voice` is a name of `voices` or its index. */
  synthesize(utterance, { voice = 0, speed = 1 } = {}) {
    const index = typeof voice === "number" ? voice : this.voices.indexOf(voice);
    if (index < 0 || index >= this.voices.length) throw new Error(`no voice ${voice}; the voices are ${this.voices.join(", ")}`);
    return this.synthesizer.synthesize(Uint32Array.from(utterance.ids), Uint32Array.from(utterance.stress), index, speed, 0, 1, 0,
                                       new Float32Array(0), new Float32Array(0));
  }

  /** Text, split into sentences, as {audio (Float32Array), sampleRate, phonemes: [{sentence, text}]}. */
  speak(text, options = {}) {
    const chunks = [];
    const phonemes = [];
    for (const sentence of sentences(finished(text))) {
      for (const utterance of this.utterances(sentence)) {
        chunks.push(this.synthesize(utterance, options));
        phonemes.push({ sentence, text: utterance.text });
      }
    }
    if (!chunks.length) throw new Error("chibi-tts reads Japanese sentences only.");
    const audio = new Float32Array(chunks.reduce((sum, c) => sum + c.length, 0));
    let offset = 0;
    for (const chunk of chunks) {
      audio.set(chunk, offset);
      offset += chunk.length;
    }
    limitPeak(audio);
    return { audio, sampleRate: this.sampleRate, phonemes };
  }
}

/** Scales the whole clip down where it peaks above PEAK. */
export function limitPeak(audio) {
  let loudest = 0;
  for (const v of audio) loudest = Math.max(loudest, Math.abs(v));
  if (loudest > PEAK) for (let i = 0; i < audio.length; i++) audio[i] *= PEAK / loudest;
}

/**
 * A Speaker of `model`: "chibi-tts" or "chibi-tts:int8", a repository on the Hub laid out as chibi-tts's, or the file's
 * bytes. `reader` is a chibi-yomi Reader to read the text with; by default chibi-yomi int4 with its dictionary, from
 * `base` or `hub` as the voice model is. The other options say where the voice model comes from.
 */
export async function load(model = "chibi-tts", { reader, ...options } = {}) {
  const { base, hub, cache } = options;
  const [tts, chosen, bytes] = await Promise.all([runtime(), reader ?? loadReader("chibi-yomi", { base, hub, cache }),
                                                  modelFile("chibi-tts", model, options)]);
  place(tts, bytes);
  return new Speaker(tts.Synthesizer.from_reserved(), chosen);
}

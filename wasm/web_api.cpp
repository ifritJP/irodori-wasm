// ブラウザ用 WASM C API。
// Worker 内で OPFS / fetch ストリームから直接 WASM ヒープへモデルを読み込み、
// MEMFS への 1.65 GB 複製を回避しつつ音声合成を行う。

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <emscripten/emscripten.h>

#include "gguf.h"
#include "kernels.h"
#include "options.h"
#include "synthesizer.h"
#include "voice-file.h"

namespace {

using namespace irodori;

struct State {
    Kernels kernels;
    std::unique_ptr<Gguf> model;
    std::unique_ptr<Synthesizer> synth;
    std::unique_ptr<Options> options;
    Voice voice;
    std::vector<float> last_samples;
    std::vector<float> last_latent;
    std::vector<float> last_decode_latent;
    int last_target_samples = 0;
    int last_latent_dim = 0;
    double last_audio_seconds = 0.0;
    std::string last_stats_json;
    std::string codec_meta_json;
    std::string codec_meta_decoder;  // the decoder codec_meta_json describes
    std::string last_kernel_info;
    std::string last_error;
    std::string decoder = kOwnDecoder;  // codec_decoder: "original", "w768-48k" or "w384-48k" (PDD files)
    std::string decoders_json;
    double load_seconds = 0.0;
};

State g_state;

void set_error(const std::string & msg) {
    g_state.last_error = msg;
    std::fprintf(stderr, "[irodori-web] error: %s\n", msg.c_str());
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE
void * irodori_alloc(size_t n) {
    return std::malloc(n);
}

EMSCRIPTEN_KEEPALIVE
void irodori_free(void * p) {
    std::free(p);
}

EMSCRIPTEN_KEEPALIVE
const char * irodori_last_error() {
    return g_state.last_error.c_str();
}

EMSCRIPTEN_KEEPALIVE
const char * irodori_kernel_info() {
    return g_state.last_kernel_info.c_str();
}

EMSCRIPTEN_KEEPALIVE
void irodori_destroy() {
    g_state.options.reset();
    g_state.synth.reset();
    g_state.model.reset();
    g_state.voice = Voice{};
    g_state.last_samples.clear();
    g_state.last_latent.clear();
    g_state.last_decode_latent.clear();
    g_state.last_target_samples = 0;
    g_state.last_latent_dim = 0;
    g_state.last_audio_seconds = 0.0;
    g_state.last_stats_json.clear();
    g_state.codec_meta_json.clear();
    g_state.last_kernel_info.clear();
    g_state.last_error.clear();
    g_state.decoders_json.clear();
    g_state.load_seconds = 0.0;
}

// model_buf は irodori_alloc で確保されたバッファ。所有権は Gguf に移る（失敗時も解放される）。
EMSCRIPTEN_KEEPALIVE
int irodori_init(void * model_buf, size_t model_size, const char * precision_str, int n_threads) {
    try {
        irodori_destroy();
        if (n_threads > 0) set_threads(n_threads);
        std::string prec = precision_str ? precision_str : "int8";
        if (prec == "int8-exact") {
            setenv("IRODORI_WASM_EXACT", "1", 1);
            prec = "int8";
        } else {
            unsetenv("IRODORI_WASM_EXACT");
        }
        const char * why = nullptr;
        const Precisions precisions = parse_precisions(prec);
        g_state.kernels = kernels_at(select_kernels(precisions, &why), precisions.dit, precisions.attention);
        char info_buf[256];
        std::snprintf(info_buf, sizeof info_buf, "%s (%s), %s, %d threads",
                      g_state.kernels.name, why ? why : "", precision_name(g_state.kernels.precision), threads());
        g_state.last_kernel_info = info_buf;
        std::fprintf(stderr, "[irodori-web] kernels: %s\n", info_buf);

        const auto t0 = std::chrono::steady_clock::now();
        g_state.model = std::make_unique<Gguf>(model_buf, model_size, "model.gguf", /*owned=*/true);
        g_state.synth = std::make_unique<Synthesizer>(*g_state.model, g_state.kernels, precisions);
        g_state.options = std::make_unique<Options>(*g_state.model, *g_state.synth);
        // The decoder chosen before a model change carries over when the new file holds it.
        const std::vector<std::string> & decoders = g_state.synth->decoders();
        if (std::find(decoders.begin(), decoders.end(), g_state.decoder) == decoders.end()) g_state.decoder = kOwnDecoder;
        g_state.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[irodori-web] model initialized in %.2f s\n", g_state.load_seconds);
        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in irodori_init");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
double irodori_load_seconds() {
    return g_state.load_seconds;
}

EMSCRIPTEN_KEEPALIVE
int irodori_has_caption() {
    return (g_state.synth && g_state.synth->has_caption()) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE
int irodori_is_meanflow() {
    return (g_state.synth && !g_state.synth->guided() && !g_state.synth->fixed_steps()) ? 1 : 0;
}

EMSCRIPTEN_KEEPALIVE
int irodori_is_pdd() {
    return (g_state.synth && g_state.synth->fixed_steps()) ? 1 : 0;
}

// The codec's decoders this model file holds, its own ("original") first, as a JSON array; PDD files also hold DeNA's
// distilled w768-48k and w384-48k.
EMSCRIPTEN_KEEPALIVE
const char * irodori_codec_decoders_json() {
    if (!g_state.synth) return "[]";
    if (g_state.decoders_json.empty()) {
        std::string j = "[";
        for (const std::string & d : g_state.synth->decoders()) j += (j.size() > 1 ? ",\"" : "\"") + d + "\"";
        g_state.decoders_json = j + "]";
    }
    return g_state.decoders_json.c_str();
}

// codec_decoder for the next requests; an empty name or "original" is the codec's own. 0, or -1 for a decoder the
// loaded file does not hold.
EMSCRIPTEN_KEEPALIVE
int irodori_set_codec_decoder(const char * name) {
    const std::string d = name && name[0] ? name : kOwnDecoder;
    if (g_state.synth) {
        const std::vector<std::string> & decoders = g_state.synth->decoders();
        if (std::find(decoders.begin(), decoders.end(), d) == decoders.end()) {
            set_error("このモデルには codec decoder " + d + " がありません（蒸留 decoder は公式の PDD GGUF のみ）");
            return -1;
        }
    }
    g_state.decoder = d;
    return 0;
}

EMSCRIPTEN_KEEPALIVE
const char * irodori_codec_decoder() {
    return g_state.decoder.c_str();
}

EMSCRIPTEN_KEEPALIVE
int irodori_default_steps() {
    return g_state.synth ? g_state.synth->default_steps() : 0;
}

EMSCRIPTEN_KEEPALIVE
void irodori_set_threads(int n_threads) {
    if (n_threads > 0) {
        set_threads(n_threads);
    }
}

EMSCRIPTEN_KEEPALIVE
int irodori_load_voice_path(const char * voice_path) {
    try {
        if (!g_state.synth) {
            set_error("model is not initialized");
            return -1;
        }
        if (!voice_path || voice_path[0] == '\0') {
            g_state.voice = Voice{};
            return 0;
        }
        g_state.voice = g_state.synth->load_voice(voice_path);
        std::fprintf(stderr, "[irodori-web] voice loaded: %s (tokens=%lld)\n",
                     voice_path, (long long) g_state.voice.tokens);
        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int irodori_synthesize(const char * text, const char * style, const char * voice_caption, uint32_t seed, int steps) {
    try {
        if (!g_state.synth || !g_state.options) {
            set_error("model is not initialized");
            return -1;
        }
        if (!text || text[0] == '\0') {
            set_error("text is empty");
            return -1;
        }
        Values vals;
        if (style && style[0] != '\0') {
            if (!g_state.synth->has_style()) {
                set_error("このモデルはスタイル指定 (instructions) に対応していません");
                return -1;
            }
            vals["instructions"] = std::string(style);
        }
        const bool use_voice_design = (voice_caption && voice_caption[0] != '\0');
        if (use_voice_design) {
            if (!g_state.synth->has_caption()) {
                set_error("このモデルは Voice Design (voice_caption) に対応していません。v5-Small モデルを読み込んでください。");
                return -1;
            }
            vals["voice_caption"] = std::string(voice_caption);
        }
        if (steps > 0) {
            vals["steps"] = (double) steps;
        }
        if (g_state.decoder != kOwnDecoder) vals["codec_decoder"] = g_state.decoder;
        Request req = g_state.options->request(text, vals, (uint64_t) seed);
        req.seed = (uint64_t) seed;

        // Voice Design 使用時は仕様上 reference なし (Voice{}) で呼ぶ必要がある
        const Voice empty_voice{};
        const Voice & active_voice = use_voice_design ? empty_voice : g_state.voice;

        const auto t0 = std::chrono::steady_clock::now();
        Synthesizer::Result res = g_state.synth->synthesize(req, active_voice);
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int sr = g_state.synth->sample_rate();
        const double audio = (double) res.samples.size() / (double) sr;
        const double rtfx = took > 0.0 ? (audio / took) : 0.0;

        g_state.last_samples = std::move(res.samples);
        g_state.last_latent = std::move(res.latent);
        g_state.last_latent_dim = res.latent_dim;
        g_state.last_audio_seconds = audio;
        char json_buf[512];
        std::snprintf(json_buf, sizeof json_buf,
                      "{\"audio\":%.3f,\"took\":%.3f,\"rtfx\":%.3f,\"text\":%.3f,\"sampling\":%.3f,\"codec\":%.3f,\"sample_rate\":%d,\"samples\":%zu,\"codec_decoder\":\"%s\"}",
                      audio, took, rtfx, res.text_seconds, res.sampling_seconds, res.codec_seconds,
                      sr, g_state.last_samples.size(), g_state.decoder.c_str());
        g_state.last_stats_json = json_buf;
        std::fprintf(stderr, "[irodori-web] synth done: %s\n", json_buf);
        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in irodori_synthesize");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
const float * irodori_result_samples() {
    return g_state.last_samples.empty() ? nullptr : g_state.last_samples.data();
}

EMSCRIPTEN_KEEPALIVE
int irodori_result_length() {
    return (int) g_state.last_samples.size();
}

EMSCRIPTEN_KEEPALIVE
int irodori_sample_rate() {
    return g_state.synth ? g_state.synth->sample_rate() : 48000;
}

EMSCRIPTEN_KEEPALIVE
const char * irodori_result_stats_json() {
    return g_state.last_stats_json.c_str();
}

// WebGPU codec オフロード用: DiT サンプリングまで実行し、codec 入力の latent と目標サンプル数を返す
EMSCRIPTEN_KEEPALIVE
int irodori_synthesize_latent(const char * text, const char * style, const char * voice_caption, uint32_t seed, int steps) {
    try {
        if (!g_state.synth || !g_state.options) {
            set_error("model is not initialized");
            return -1;
        }
        if (!text || text[0] == '\0') {
            set_error("text is empty");
            return -1;
        }
        Values vals;
        if (style && style[0] != '\0') {
            if (!g_state.synth->has_style()) {
                set_error("このモデルはスタイル指定 (instructions) に対応していません");
                return -1;
            }
            vals["instructions"] = std::string(style);
        }
        const bool use_voice_design = (voice_caption && voice_caption[0] != '\0');
        if (use_voice_design) {
            if (!g_state.synth->has_caption()) {
                set_error("このモデルは Voice Design (voice_caption) に対応していません。v5-Small モデルを読み込んでください。");
                return -1;
            }
            vals["voice_caption"] = std::string(voice_caption);
        }
        if (steps > 0) vals["steps"] = (double) steps;
        if (g_state.decoder != kOwnDecoder) vals["codec_decoder"] = g_state.decoder;
        Request req = g_state.options->request(text, vals, (uint64_t) seed);
        req.seed = (uint64_t) seed;

        const Voice empty_voice{};
        const Voice & active_voice = use_voice_design ? empty_voice : g_state.voice;

        const auto t0 = std::chrono::steady_clock::now();
        Synthesizer::Result res = g_state.synth->synthesize(req, active_voice, nullptr, /*run_codec=*/false);
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int sr = g_state.synth->sample_rate();
        const double audio = (double) res.target_samples / (double) sr;

        g_state.last_samples.clear();
        g_state.last_latent = std::move(res.latent);
        g_state.last_decode_latent = std::move(res.decode_latent);
        g_state.last_target_samples = (int) res.target_samples;
        g_state.last_latent_dim = res.latent_dim;
        g_state.last_audio_seconds = audio;
        const int decode_frames = res.latent_dim > 0 ? (int) (g_state.last_decode_latent.size() / (size_t) res.latent_dim) : 0;
        char json_buf[512];
        std::snprintf(json_buf, sizeof json_buf,
                      "{\"audio\":%.3f,\"took\":%.3f,\"text\":%.3f,\"sampling\":%.3f,\"sample_rate\":%d,\"samples\":%d,\"decode_frames\":%d,\"latent_dim\":%d}",
                      audio, took, res.text_seconds, res.sampling_seconds, sr, g_state.last_target_samples, decode_frames, res.latent_dim);
        g_state.last_stats_json = json_buf;
        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in irodori_synthesize_latent");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
const float * irodori_decode_latent_ptr() {
    return g_state.last_decode_latent.empty() ? nullptr : g_state.last_decode_latent.data();
}

EMSCRIPTEN_KEEPALIVE
int irodori_decode_latent_length() {
    return (int) g_state.last_decode_latent.size();
}

EMSCRIPTEN_KEEPALIVE
int irodori_target_samples() {
    return g_state.last_target_samples;
}

// 保持中の last_decode_latent を CPU codec でデコードする（WebGPU 失敗時フォールバック＆数値比較用）
EMSCRIPTEN_KEEPALIVE
int irodori_decode_cpu() {
    try {
        if (!g_state.synth || g_state.last_decode_latent.empty()) {
            set_error("decode latent is empty");
            return -1;
        }
        g_state.last_samples = g_state.synth->decode_codec(g_state.last_decode_latent, g_state.decoder);
        if (g_state.last_target_samples > 0 && (size_t) g_state.last_target_samples < g_state.last_samples.size()) {
            g_state.last_samples.resize((size_t) g_state.last_target_samples);
        }
        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    }
}

// 選択中の codec decoder の全テンソルメタ情報（型・形状・WASM メモリポインタ・バイト数）を JSON で返す。
// 蒸留 decoder（codec.distilled.<name>.*）は同じ構造でチャンネルが少ないだけなので、codec.dec.* の名前に付け替えて返す。
EMSCRIPTEN_KEEPALIVE
const char * irodori_codec_meta_json() {
    try {
        if (!g_state.model) {
            set_error("model is not initialized");
            return "";
        }
        if (!g_state.codec_meta_json.empty() && g_state.codec_meta_decoder == g_state.decoder) return g_state.codec_meta_json.c_str();
        const std::string prefix = g_state.decoder == kOwnDecoder ? "codec.dec." : "codec.distilled." + g_state.decoder + ".";
        const Gguf & m = *g_state.model;
        const int latent_dim = (int) m.u64("irodori-tts.latent_dim");
        const int hop = (int) m.u64("irodori-tts.codec.hop_length");
        const int sr = (int) m.u64("speech.sample_rate");
        const std::vector<int64_t> rates = m.ints("irodori-tts.codec.decoder_rates");
        std::string j = "{\"latent_dim\":" + std::to_string(latent_dim) +
                        ",\"hop_length\":" + std::to_string(hop) +
                        ",\"sample_rate\":" + std::to_string(sr) +
                        ",\"decoder\":\"" + g_state.decoder + "\"" +
                        ",\"rates\":[";
        for (size_t i = 0; i < rates.size(); i++) {
            if (i > 0) j += ",";
            j += std::to_string(rates[i]);
        }
        j += "],\"tensors\":{";
        bool first = true;
        for (const auto & kv : m.tensors()) {
            if (kv.first.rfind(prefix, 0) != 0) continue;
            const std::string name = "codec.dec." + kv.first.substr(prefix.size());
            const Tensor & t = kv.second;
            const char * tname = t.type == DType::F32 ? "F32" : t.type == DType::F16 ? "F16" : t.type == DType::Q8_0 ? "Q8_0" : "OTHER";
            if (!first) j += ",";
            first = false;
            j += "\"" + name + "\":{\"type\":\"" + tname + "\",\"ne\":[";
            for (size_t i = 0; i < t.ne.size(); i++) {
                if (i > 0) j += ",";
                j += std::to_string(t.ne[i]);
            }
            j += "],\"ptr\":" + std::to_string((uint32_t) reinterpret_cast<uintptr_t>(t.data)) +
                 ",\"bytes\":" + std::to_string(t.bytes) + "}";
        }
        j += "}}";
        g_state.codec_meta_json = std::move(j);
        g_state.codec_meta_decoder = g_state.decoder;
        return g_state.codec_meta_json.c_str();
    } catch (const std::exception & e) {
        set_error(e.what());
        return "";
    }
}

EMSCRIPTEN_KEEPALIVE
int irodori_export_last_voice(const char * out_voice_path) {
    try {
        if (!g_state.model || !g_state.synth) {
            set_error("model is not initialized");
            return -1;
        }
        if (g_state.last_latent.empty() || g_state.last_latent_dim <= 0) {
            set_error("no synthesized latent available");
            return -1;
        }
        if (!out_voice_path || out_voice_path[0] == '\0') {
            set_error("out_voice_path is empty");
            return -1;
        }
        write_voice_from_latent(*g_state.model, g_state.last_latent, g_state.last_latent_dim,
                                g_state.last_audio_seconds, g_state.synth->sample_rate(), out_voice_path);
        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in irodori_export_last_voice");
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE
int irodori_make_voice_from_wav(const char * wav_path, const char * out_voice_path, int normalize_lufs) {
    try {
        if (!g_state.model || !g_state.synth) {
            set_error("model is not initialized");
            return -1;
        }
        if (!wav_path || wav_path[0] == '\0' || !out_voice_path || out_voice_path[0] == '\0') {
            set_error("wav_path or out_voice_path is empty");
            return -1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        VoiceRecipe recipe;
        recipe.references.push_back(wav_path);
        if (normalize_lufs) {
            recipe.lufs = model_lufs(*g_state.model);
        }
        make_voice_file(*g_state.model, g_state.kernels, recipe, out_voice_path);
        g_state.voice = g_state.synth->load_voice(out_voice_path);
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[irodori-web] voice created & loaded: %s (tokens=%lld, %.2f s)\n",
                     out_voice_path, (long long) g_state.voice.tokens, took);
        return 0;
    } catch (const std::exception & e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in irodori_make_voice_from_wav");
        return -1;
    }
}

}  // extern "C"

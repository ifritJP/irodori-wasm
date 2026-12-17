// LFM3 (llama.cpp) の WASM 向け最小 C API。
// - lfm_init でモデルをファイルパスから読む（ブラウザは WORKERFS、Node は NODERAWFS）。
// - lfm_start でプロンプト全体を渡す。前回の KV と一致する先頭部分は再利用し、差分だけ処理する。
// - lfm_next を繰り返し呼ぶと 1 トークンずつ UTF-8 文字列を返す（不完全な UTF-8 はバッファして次回へ）。

#include "lfm_api.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"

namespace {

using clk = std::chrono::steady_clock;

struct State {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_sampler * smpl = nullptr;
    llama_batch_ext * batch = nullptr;

    std::vector<llama_token> cached;  // KV に入っているトークン列
    std::string pending;              // 不完全 UTF-8 の持ち越し
    std::string out;                  // lfm_next の戻り値の実体
    std::string error;
    std::string stats;

    float temp = 0.1f, top_p = 1.0f, repeat_penalty = 1.1f;
    int top_k = 50;
    uint32_t seed = 0;
    // WASM での実測 (Ryzen 9 9900X) に基づく既定値:
    //  - flash attention は WASM では prefill が遅くなるので無効
    //  - KV は F32（f16 は変換コストが大きい）。n_ctx が大きいときはメモリ節約のため F16
#ifdef GGML_USE_WEBGPU
    int flash_attn = 0;    // Adreno WebGPU で FA が不安定なため OFF
    int n_ubatch = 128;
    int kv_f32 = 0;        // WebGPU では F16 KV が高速・省メモリ
#else
    int flash_attn = 0;    // -1 auto, 0 off, 1 on
    int n_ubatch = 256;
    int kv_f32 = -1;       // -1 auto (n_ctx <= 8192 で F32), 0 F16, 1 F32
#endif

    int n_prompt = 0, n_reused = 0, n_gen = 0;
    double t_prompt = 0, t_gen = 0, t_load = 0;
    size_t prefill_pos = 0;
    clk::time_point prefill_t0{};
    bool prefilling = false;
    bool done = true;
};

State g;

void log_cb(ggml_log_level level, const char * text, void *) {
#ifdef GGML_USE_WEBGPU
    if (level >= GGML_LOG_LEVEL_WARN || (text && (std::strstr(text, "webgpu") || std::strstr(text, "WebGPU") || std::strstr(text, "offloaded")))) {
        std::fputs(text, stderr);
    }
#else
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
#endif
}

double since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

void rebuild_sampler() {
    if (g.smpl) llama_sampler_free(g.smpl);
    auto sp = llama_sampler_chain_default_params();
    g.smpl = llama_sampler_chain_init(sp);
    if (g.repeat_penalty != 1.0f) {
        llama_sampler_chain_add(g.smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(g.vocab), 64, g.repeat_penalty, 0.0f, 0.0f));
    }
    if (g.temp <= 0.0f) {
        llama_sampler_chain_add(g.smpl, llama_sampler_init_greedy());
        return;
    }
    if (g.top_k > 0) llama_sampler_chain_add(g.smpl, llama_sampler_init_top_k(g.top_k));
    if (g.top_p < 1.0f) llama_sampler_chain_add(g.smpl, llama_sampler_init_top_p(g.top_p, 1));
    llama_sampler_chain_add(g.smpl, llama_sampler_init_temp(g.temp));
    llama_sampler_chain_add(g.smpl, llama_sampler_init_dist(g.seed ? g.seed : (uint32_t) clk::now().time_since_epoch().count()));
}

// tokens[from..from+n) の 1 バッチ分だけ処理する。最後のトークンを含むときだけ logits を出す。
bool decode_one_batch(const std::vector<llama_token> & tokens, size_t from, size_t & out_n) {
    const size_t n_batch = llama_n_batch(g.ctx);
    const size_t n = std::min(n_batch, tokens.size() - from);
    llama_batch_ext_clear(g.batch);
    for (size_t j = 0; j < n; ++j) {
        const int32_t idx = llama_batch_ext_add_token(g.batch, 0, tokens[from + j]);
        const llama_pos pos = (llama_pos) (from + j);
        llama_batch_ext_set_pos(g.batch, idx, &pos);
    }
    if (from + n == tokens.size()) llama_batch_ext_set_output_logits(g.batch, (int32_t) n - 1, true);
    const int rc = llama_process(g.ctx, LLAMA_PROCESS_TYPE_DECODE, g.batch);
    if (rc != 0) {
        g.error = "llama_process failed: " + std::to_string(rc);
        return false;
    }
    out_n = n;
    return true;
}

// tokens[from..) を pos=from から順に処理する。最後のトークンだけ logits を出す。
bool decode_range(const std::vector<llama_token> & tokens, size_t from) {
    size_t i = from;
    while (i < tokens.size()) {
        size_t n = 0;
        if (!decode_one_batch(tokens, i, n)) return false;
        i += n;
    }
    return true;
}

// 末尾が UTF-8 の途中で切れている場合、その手前までの長さを返す。
size_t utf8_complete_len(const std::string & s) {
    size_t n = s.size();
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = (unsigned char) s[i - 1];
        if ((c & 0xC0) != 0x80) {  // 先頭バイト or ASCII
            int need = 1;
            if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            return (n - (i - 1) >= (size_t) need) ? n : i - 1;
        }
        --i;
        ++back;
    }
    return n;
}

}  // namespace

extern "C" {

const char * lfm_last_error() { return g.error.c_str(); }

void lfm_destroy() {
    if (g.batch) llama_batch_ext_free(g.batch);
    if (g.smpl) llama_sampler_free(g.smpl);
    if (g.ctx) llama_free(g.ctx);
    if (g.model) llama_model_free(g.model);
    g.batch = nullptr; g.smpl = nullptr; g.ctx = nullptr; g.model = nullptr; g.vocab = nullptr;
    g.cached.clear();
    g.done = true;
}

int lfm_init(const char * path, int n_threads, int n_ctx) {
    lfm_destroy();
    g.error.clear();
    static bool backend_ready = false;
    if (!backend_ready) {
        llama_log_set(log_cb, nullptr);
        llama_backend_init();
        backend_ready = true;
    }
    const auto t0 = clk::now();
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE;  // WASM では mmap は単なるコピーになるので使わない
#ifdef GGML_USE_WEBGPU
    mp.n_gpu_layers = 999;
#endif
    g.model = llama_model_load_from_file(path, mp);
    if (!g.model) {
        g.error = std::string("failed to load model: ") + path;
        return -1;
    }
    g.vocab = llama_model_get_vocab(g.model);

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx > 0 ? n_ctx : 4096;
    cp.n_batch = g.n_ubatch;
    cp.n_ubatch = g.n_ubatch;
    cp.flash_attn_type = (llama_flash_attn_type) g.flash_attn;
    if (g.kv_f32 == 1 || (g.kv_f32 < 0 && cp.n_ctx <= 8192)) {  // WASM には f16 演算命令がないため変換コストを避ける
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
    }
    cp.n_threads = n_threads > 0 ? n_threads : 4;
    cp.n_threads_batch = cp.n_threads;
    cp.no_perf = true;
    g.ctx = llama_init_from_model(g.model, cp);
    if (!g.ctx) {
        g.error = "failed to create llama_context";
        lfm_destroy();
        return -1;
    }
    g.batch = llama_batch_ext_init(g.ctx);
    rebuild_sampler();
    g.t_load = since(t0);
    return 0;
}

void lfm_set_tuning(int flash_attn, int n_ubatch, int kv_f32) {
    g.flash_attn = flash_attn;
    g.kv_f32 = kv_f32;
    if (n_ubatch > 0) g.n_ubatch = n_ubatch;
}

void lfm_set_sampling(float temp, int top_k, float top_p, float repeat_penalty, unsigned seed) {
    g.temp = temp; g.top_k = top_k; g.top_p = top_p; g.repeat_penalty = repeat_penalty; g.seed = seed;
    if (g.vocab) rebuild_sampler();
}

void lfm_set_threads(int n_threads) {
    if (g.ctx && n_threads > 0) llama_set_n_threads(g.ctx, n_threads, n_threads);
}

int lfm_prefill_begin(const char * prompt) {
    if (!g.ctx) { g.error = "model not loaded"; return -1; }
    g.error.clear();
    g.prefilling = false;
    std::string text = prompt ? prompt : "";
    int n = -llama_tokenize(g.vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, /*add_special=*/true, /*parse_special=*/true);
    std::vector<llama_token> toks(n);
    if (llama_tokenize(g.vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, true, true) < 0) {
        g.error = "tokenize failed";
        return -1;
    }
    if ((uint32_t) toks.size() >= llama_n_ctx(g.ctx)) {
        g.error = "prompt is longer than n_ctx";
        return -1;
    }

    // 前回の KV と一致する先頭を再利用（最後の 1 トークンは logits を得るため必ず再処理）。
    size_t keep = 0;
    while (keep < g.cached.size() && keep + 1 < toks.size() && g.cached[keep] == toks[keep]) ++keep;
    auto * mem = llama_get_memory(g.ctx);
    if (keep < g.cached.size() && !llama_memory_seq_rm(mem, 0, (llama_pos) keep, -1)) {
        // conv 層などの再帰状態は途中から巻き戻せないので、全消去して最初から処理する。
        llama_memory_clear(mem, true);
        keep = 0;
    }

    g.cached = std::move(toks);
    g.n_prompt = (int) g.cached.size();
    g.n_reused = (int) keep;
    g.prefill_pos = keep;
    g.prefill_t0 = clk::now();
    g.t_prompt = 0;
    g.n_gen = 0;
    g.t_gen = 0;
    g.pending.clear();
    g.done = true;
    g.prefilling = true;
    return g.n_prompt;
}

int lfm_prefill_reused() {
    return g.n_reused;
}

static void finish_prefill() {
    llama_sampler_reset(g.smpl);
    for (auto t : g.cached) llama_sampler_accept(g.smpl, t);  // repeat penalty の履歴
    g.t_prompt = since(g.prefill_t0);
    g.prefilling = false;
    g.done = false;
}

int lfm_prefill_step() {
    if (!g.ctx || !g.prefilling) { g.error = "prefill not started"; return -1; }
    if (g.prefill_pos >= g.cached.size()) {
        finish_prefill();
        return (int) g.cached.size();
    }
    size_t n = 0;
    if (!decode_one_batch(g.cached, g.prefill_pos, n)) {
        auto * mem = llama_get_memory(g.ctx);
        llama_memory_clear(mem, true);
        g.cached.clear();
        g.prefilling = false;
        return -1;
    }
    g.prefill_pos += n;
    if (g.prefill_pos >= g.cached.size()) {
        finish_prefill();
    }
    return (int) g.prefill_pos;
}

void lfm_prefill_abort() {
    if (!g.ctx) return;
    auto * mem = llama_get_memory(g.ctx);
    llama_memory_clear(mem, true);
    g.cached.clear();
    g.prefilling = false;
    g.done = true;
}

int lfm_start(const char * prompt) {
    const int total = lfm_prefill_begin(prompt);
    if (total < 0) return -1;
    while (g.prefilling) {
        if (lfm_prefill_step() < 0) return -1;
    }
    return total;
}

// 次のトークン片を返す。生成終了時は nullptr。トークンが UTF-8 途中なら "" を返すことがある。
const char * lfm_next() {
    if (g.done || !g.ctx) return nullptr;
    const auto t0 = clk::now();
    const llama_token id = llama_sampler_sample(g.smpl, g.ctx, -1);  // 内部で accept 済み
    if (llama_vocab_is_eog(g.vocab, id) || g.cached.size() + 1 >= llama_n_ctx(g.ctx)) {
        g.done = true;
        g.t_gen += since(t0);
        if (g.pending.empty()) return nullptr;
        g.out.swap(g.pending);
        g.pending.clear();
        return g.out.c_str();
    }
    char buf[256];
    const int n = llama_token_to_piece(g.vocab, id, buf, sizeof buf, 0, /*special=*/true);
    if (n > 0) g.pending.append(buf, n);

    // 選んだトークンを KV に追加して次の logits を用意する。
    g.cached.push_back(id);
    if (!decode_range(g.cached, g.cached.size() - 1)) {
        g.done = true;
        return nullptr;
    }
    ++g.n_gen;
    g.t_gen += since(t0);

    const size_t ok = utf8_complete_len(g.pending);
    g.out.assign(g.pending, 0, ok);
    g.pending.erase(0, ok);
    return g.out.c_str();
}

const char * lfm_stats_json() {
    char buf[512];
    std::snprintf(buf, sizeof buf,
        "{\"load_s\":%.3f,\"n_prompt\":%d,\"n_reused\":%d,\"prompt_s\":%.3f,\"prompt_tps\":%.2f,"
        "\"n_gen\":%d,\"gen_s\":%.3f,\"gen_tps\":%.2f,\"n_ctx\":%u}",
        g.t_load, g.n_prompt, g.n_reused, g.t_prompt,
        g.t_prompt > 0 ? (g.n_prompt - g.n_reused) / g.t_prompt : 0.0,
        g.n_gen, g.t_gen, g.t_gen > 0 ? g.n_gen / g.t_gen : 0.0,
        g.ctx ? llama_n_ctx(g.ctx) : 0u);
    g.stats = buf;
    return g.stats.c_str();
}

}  // extern "C"

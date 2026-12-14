// ブラウザ用モジュール。API は lfm_api.cpp の extern "C" 関数を ccall で呼ぶ。
#include <emscripten/emscripten.h>
#include "lfm_api.h"

extern "C" {
EMSCRIPTEN_KEEPALIVE const char * w_last_error() { return lfm_last_error(); }
EMSCRIPTEN_KEEPALIVE void w_destroy() { lfm_destroy(); }
EMSCRIPTEN_KEEPALIVE int w_init(const char * path, int n_threads, int n_ctx) { return lfm_init(path, n_threads, n_ctx); }
EMSCRIPTEN_KEEPALIVE void w_set_sampling(float t, int k, float p, float rp, unsigned seed) { lfm_set_sampling(t, k, p, rp, seed); }
EMSCRIPTEN_KEEPALIVE void w_set_threads(int n) { lfm_set_threads(n); }
EMSCRIPTEN_KEEPALIVE int w_start(const char * prompt) { return lfm_start(prompt); }
EMSCRIPTEN_KEEPALIVE int w_prefill_begin(const char * prompt) { return lfm_prefill_begin(prompt); }
EMSCRIPTEN_KEEPALIVE int w_prefill_reused() { return lfm_prefill_reused(); }
EMSCRIPTEN_KEEPALIVE int w_prefill_step() { return lfm_prefill_step(); }
EMSCRIPTEN_KEEPALIVE void w_prefill_abort() { lfm_prefill_abort(); }
EMSCRIPTEN_KEEPALIVE const char * w_next() { return lfm_next(); }
EMSCRIPTEN_KEEPALIVE const char * w_stats() { return lfm_stats_json(); }
}

int main() { return 0; }

#pragma once
#ifdef __cplusplus
extern "C" {
#endif

const char * lfm_last_error(void);
void lfm_destroy(void);
void lfm_set_tuning(int flash_attn, int n_ubatch, int kv_f32);  // lfm_init より前に呼ぶ
int lfm_init(const char * path, int n_threads, int n_ctx);
void lfm_set_sampling(float temp, int top_k, float top_p, float repeat_penalty, unsigned seed);
void lfm_set_threads(int n_threads);
int lfm_start(const char * prompt);
int lfm_prefill_begin(const char * prompt);
int lfm_prefill_reused(void);
int lfm_prefill_step(void);
void lfm_prefill_abort(void);
const char * lfm_next(void);
const char * lfm_stats_json(void);

#ifdef __cplusplus
}
#endif

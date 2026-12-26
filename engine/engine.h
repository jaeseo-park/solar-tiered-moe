// engine.h - C API of the sx engine (Solar-Open-100B, glm4moe, i1-Q4_K_M GGUF)
#pragma once
#include <cstdint>
#ifdef SX_BUILD
#define SX_API extern "C" __declspec(dllexport)
#else
#define SX_API extern "C" __declspec(dllimport)
#endif

struct sx_config {
    int ctx;                  // KV context length (default 4096)
    double ram_cache_gib;     // RAM expert cache size; <= 0: auto (available RAM - ram_reserve_gib)
    double ram_reserve_gib;   // physical memory left available in auto mode (default 5.0)
    double vram_cache_gib;    // VRAM expert cache; < 0: auto (free VRAM - vram_reserve_gib), 0: off
    double vram_reserve_gib;  // VRAM left free in auto mode (default 0.45)
    int n_threads;            // CPU expert threads incl. the caller (0 = auto)
    int io_qd;                // NVMe reads in flight (default 16)
    int io_chunk_kib;         // NVMe read size (default 1024)
    int prefetch;             // 0 none, 1 layer+1, 2 layer+1 and layer+2 (default 1)
    int half_life;            // half-life (tokens) of the CRF score that ranks RAM evictions (default 4: close to LRU)
    int promote_per_token;    // VRAM promotions per decode token (default 6)
    int prefill_chunk;        // tokens per prefill chunk (default 256)
    int verbose;
    int trace;                // record the routing of every token
    int keepalive;            // keep the GPU out of low P-states while generating (default 1)
    int vram_half_life;       // half-life (tokens) of the frequency score that ranks VRAM promotions (default 32)
};

struct sx_stats {
    int64_t tokens_decoded, tokens_prefilled;
    int64_t sel_vram, sel_ram, sel_inflight, sel_miss;     // decode expert selections by where they were found
    int64_t bytes_demand, bytes_prefetch;                   // NVMe bytes issued
    int64_t prefetch_issued, prefetch_used;                 // predicted experts loaded / later used in their layer
    int64_t promotions;
    double t_decode, t_gpu_wait, t_cpu, t_io_wait, t_prefill;
    double ram_cache_gib, vram_cache_gib;
    int ram_slots, vram_slots;
    int64_t ram_resident, vram_resident;
    double io_busy_s;
    int64_t io_bytes;
    // decode-only detail
    double t_dec_setup, t_dec_cpu, t_dec_stall, t_dec_head, t_gpu_front, t_dec_gpu_wait;
    int64_t dec_layers_stalled, dec_prefetch_issued, dec_prefetch_used, dec_bytes_demand, dec_bytes_prefetch;
    // next-layer prediction quality by rank: all predicted / those not resident when predicted
    int64_t pred_tot[8], pred_hit[8], pred_nr_tot[8], pred_nr_hit[8];
    // big prefill (layer-major, experts streamed to the GPU): attention+shared phase, routed phase, waiting for weights
    double t_pf_attn, t_pf_moe, t_pf_wait;
    int64_t pf_h2d_bytes, pf_big_calls;
    // elastic RAM cache: low-memory events, expert slots given back to Windows / taken again, slots in use now
    int64_t ram_shrinks, ram_slots_released, ram_slots_regrown, ram_slots_active;
    // big prefill GPU time (CUDA events) of the attention kernels and the routed experts; copy thread time split
    double t_pf_attn_gpu, t_pf_moe_gpu, t_pf_cp_free, t_pf_cp_io, t_pf_cp_copy;
    // elastic VRAM cache: over-budget events, expert slots freed / taken again, slots live now; last WDDM budget / usage (MiB)
    int64_t vram_shrinks, vram_slots_released, vram_slots_regrown, vram_slots_active, vram_budget_mib, vram_usage_mib;
};

SX_API void sx_default_config(sx_config *c);
SX_API void *sx_create(const char *model_path_utf8, const sx_config *cfg);
SX_API void sx_destroy(void *h);
SX_API void sx_reset(void *h);  // empty the KV cache (the expert caches stay)
SX_API int sx_pos(void *h);
SX_API int sx_set_pos(void *h, int pos);  // rewind the KV cache to pos (<= current); returns the new pos
// process n tokens; returns the greedy next token; logits_out (optional) gets the logits of the last token [196608]
SX_API int sx_prefill(void *h, const int *tokens, int n, float *logits_out);
SX_API int sx_decode(void *h, int token, float *logits_out);
SX_API void sx_get_stats(void *h, sx_stats *s);
SX_API void sx_reset_stats(void *h);
// routing trace: int16 [n_tokens][48][8]; returns the number of tokens (copies min(n, cap) of them)
SX_API int sx_get_trace(void *h, int16_t *out, int cap_tokens);

// gpu_ops.h - CUDA kernels of the sx engine (host-callable launchers)
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// One quantized-matrix x q8_1-activation job. The rows of all jobs of a list are flattened (row0 = prefix sum).
struct MatJob {
    const uint8_t *W;     // device pointer to row 0 (nullptr = skip)
    int64_t row_bytes;    // stride between rows
    const void *x;        // q8_1 activations: token t starts at block t*x_stride
    float *y;             // token t, row r -> y[t*y_stride + r]
    int nrows;            // output rows
    int nblk;             // 256-blocks per row (= ncols/256)
    int type;             // 12 = Q4_K, 14 = Q6_K
    int row0;             // first flattened row of this job
    int x_stride;         // q8_1 blocks between tokens
    int y_stride;
    int ntok;             // tokens of this job (<= NT of the launch)
    int pad;
};
static_assert(sizeof(MatJob) == 64, "MatJob layout");

#define SX_MAXJ 48
struct JobList {
    int n;        // jobs
    int total;    // flattened rows
    int pad[14];
    MatJob jobs[SX_MAXJ];
};

// routing of one layer for one decode token; written by the GPU into device memory and mapped host memory
struct RouteOut {
    int ids[8];        // selected experts, descending selection score
    float w[8];        // normalized gate weights
    int pred[16];      // predicted experts of layer+1 [0..7] and layer+2 [8..15] (-1 = none)
    int gpu_mask;      // bit k: expert ids[k] is computed on the GPU this step
    int seq;           // written last
    int pad[6];
};
static_assert(sizeof(RouteOut) == 160, "RouteOut layout");

// pointers of one VRAM expert slot
struct VSlot {
    const uint8_t *gate, *up, *down;
    const uint8_t *pad;
};

struct RouteArgs {
    const float *logits;      // [128] router logits of this layer
    const float *bias;        // [128] exp_probs_b of this layer
    const float *pl1, *pb1;   // predictor logits/bias for layer+1 (nullptr = none)
    const float *pl2, *pb2;   // layer+2
    const int *vram_tab;      // [128] VRAM slot of each expert of this layer (-1 = not resident)
    const VSlot *slots;       // VRAM slot table
    int down_type;            // 12 / 14
    int64_t down_row_bytes;
    const void *sh_gate, *sh_up, *sh_down;  // shared expert weights (device)
    const void *xq;           // q8_1 input of the FFN (128 blocks)
    float *gu;                // [9][2560] gate|up outputs (slot 0 = shared)
    void *hq;                 // [9][40] q8_1 swiglu outputs
    float *ys;                // [9][4096] down outputs
    JobList *jl_gu, *jl_dn;
    RouteOut *dev_out, *host_out;
    int seq;
    int allow_gpu;            // 0 = never compute routed experts on the GPU
    const int *dseq;          // if set: packet seq = *dseq + seq (lets a CUDA graph replay the same launch every token)
};

namespace gpu {
void set_num_sms(int n);
// x: [nrows][n] f32 -> y: [nrows][n/32] q8_1; y_host (optional) receives a copy of row 0 (mapped host memory)
void quantize_q8_1(const float *x, void *y, int n, int nrows, void *y_host, cudaStream_t s);
void mmvq(const JobList *jl_dev, int max_rows, int nt, cudaStream_t s);
// y[t][r] = dot(W[r], x[t]) for f32 W [nrows][ncols]
void gemv_f32(const float *W, const float *x, float *y, int nrows, int ncols, int ntok, int y_stride, cudaStream_t s);
// h += a (if a); r = rsqrt(mean(h^2) + eps); y0 = (h*r)*w0; y1 = (h*r)*w1 (if w1); y2 = (h*r)*w2 (if w2)
void residual_norm(float *h, const float *a, int n, int nrows, float eps, const float *w0, float *y0, const float *w1, float *y1,
                   const float *w2, float *y2, cudaStream_t s);
// qkv rows [ntok][qkv_stride] = [Q (n_head*hd) | K (n_kv*hd) | V (n_kv*hd)]: rope Q and K (NEOX), store K, V (f16) at pos0+t
// fused decode ops (one token): norm (+residual) + q8_1 of y0; rope + KV store + attention + q8_1; two router GEMVs
void norm_q8(float *h, const float *a, float eps, const float *w0, float *y0, void *q0, const float *w1, float *y1, const float *w2,
             float *y2, cudaStream_t s);
void attn_fused(float *qkv, uint16_t *kc, uint16_t *vc, void *outq, int n_head, int n_head_kv, int pos, const int *dpos,
                float theta_scale, float scale, cudaStream_t s, float *outf = nullptr);
// the same, positions split over nsplit blocks per KV head (flash-decoding) + a merge kernel; part: n_head*nsplit*132 floats
void attn_split(float *qkv, uint16_t *kc, uint16_t *vc, void *outq, int n_head, int n_head_kv, int pos, const int *dpos,
                float theta_scale, float scale, float *part, int nsplit, cudaStream_t s, float *outf = nullptr);
// decode MMVQ, one warp per row (no block barriers); same per-block dot products as mmvq()
void mmvq_w(const JobList *jl, int max_rows, cudaStream_t s);
// f32-activation matmul: up to 3 Q4_K/Q6_K matrices sharing one f32 input; weights dequantized exactly in registers and
// multiplied in f32 (no activation quantization). Used for the attention projections, whose q8_1 input quantization is
// the largest error term against the exact model (scripts/ref_exact.py --emulate). Rows of each matrix: multiple of 4.
struct FxArgs {
    const uint8_t *W[3];
    int64_t rb[3];
    int type[3];
    int rows[3];
    float *y[3];
    int nm, nblk;     // matrices, 256-column blocks per row
    const float *x;   // token t at x + t * x_stride
    int x_stride, y_stride, ntok;
};
void gemv_fx(const FxArgs &a, cudaStream_t s);
void gemv_fx_set_rows(int r);  // rows per warp of the 1-token variant (1, 2, 4)
void gemv_fx_set_mm(int mode);  // batches of >= 16 tokens: 0 8-token passes, 1 tiled k_fxmm, 2 tiled k_fxmm2 (default)
// same with the row length known at compile time (nblk = 16: 4096 columns, 32: 8192, 5: 1280; other: generic)
void mmvq_wn(const JobList *jl, int max_rows, int nblk, cudaStream_t s);
// per-token device state for graph replays: st[0] = pos, st[1] = packet seq base
void set_state(int *st, int pos, int seqbase, cudaStream_t s);
// pull a weight range into the L2 cache (prefetch.global.L2), so a later kernel reads it at L2 instead of DRAM speed
void l2_prefetch(const void *p, size_t bytes, cudaStream_t s);
void gemv_f32_2(const float *W0, const float *x0, float *y0, const float *W1, const float *x1, float *y1, int nrows, int ncols,
                cudaStream_t s);
void rope_store(float *qkv, uint16_t *kc, uint16_t *vc, int n_head, int n_head_kv, int head_dim, int pos0, int ntok, int qkv_stride,
                float theta_scale, cudaStream_t s);
void attention(const float *qkv, const uint16_t *kc, const uint16_t *vc, float *out, int n_head, int n_head_kv, int head_dim, int pos0,
               int ntok, int qkv_stride, float scale, cudaStream_t s);
// batched routing (prefill): ids/w [ntok][k]
void router_topk(const float *logits, const float *bias, int *ids, float *w, int n_expert, int k, int ntok, cudaStream_t s);
// host_xq: mapped host buffer receiving the 128 q8_1 blocks of the FFN input (for the CPU experts)
void route_decode(const RouteArgs &a, void *host_xq, cudaStream_t s);
// h = silu(gu[:n_ff]) * gu[n_ff:] -> q8_1; rows with mask (route != nullptr): row 0 always, row 1+k iff gpu_mask bit k
void swiglu_q8(const float *gu, void *hq, int n_ff, int nrows, const RouteOut *route, cudaStream_t s);
// decode combine: h = ((sum_k y_k * w_k) + ys[0]) + h, y_k = ys[1+k] (GPU) or yh[k] (mapped host)
void moe_combine(float *h, const float *ys, const float *yh, const RouteOut *route, int n, cudaStream_t s);
// prefill combine: h[t] = ((sum_k y[map[t*k+j]] * w[t][j]) + sh[t]) + h[t]
void moe_combine_batch(float *h, const float *y, const int *map, const float *w, const float *sh, int n, int k, int ntok, cudaStream_t s);
void set_int(int *p, int v, cudaStream_t s);
void spin(long long cycles, cudaStream_t s);
void argmax(const float *x, int n, int *out_mapped, cudaStream_t s);
// gather q8_1 rows: dst[i] = src[rows[i]] (row = nb blocks)
void gather_q8(const void *src, void *dst, const int *rows, int nrows, int nb, cudaStream_t s);
// prefill attention, tiled (head_dim 128, 8 q heads per kv head): same arguments and result as attention()
// the same on tensor cores (f16 P in the products, f32 scores / softmax / accumulation); Q in f16, or with qsplit as
// two f16 parts (high + low) whose two products give f32-accurate scores
void attention_mma(const float *qkv, const uint16_t *kc, const uint16_t *vc, float *out, int n_head, int n_head_kv, int pos0, int ntok,
                   int qkv_stride, float scale, bool qsplit, cudaStream_t s);
void attention_tile(const float *qkv, const uint16_t *kc, const uint16_t *vc, float *out, int n_head, int n_head_kv, int pos0, int ntok,
                    int qkv_stride, float scale, cudaStream_t s);
// tiled q8_1 x Q4_K/Q6_K matmul for big token batches: one job = one matrix x up to any number of tokens; jobs[].row0 =
// first tile of the job (tiles of 64 rows x 64 tokens, mmq_tiles), jl->total = all tiles
void mmq(const JobList *jl, int ntiles, cudaStream_t s);
int mmq_tiles(int nrows, int ntok);
// big prefill: h[rows[r]][:n] += w[r] * y[r][:n]; h[:n] += x[:n]
void scatter_add(float *h, const float *y, const int *rows, const float *w, int nrows, int n, cudaStream_t s);
void add_inplace(float *h, const float *x, size_t n, cudaStream_t s);
}  // namespace gpu

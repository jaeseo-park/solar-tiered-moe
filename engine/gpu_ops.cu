// gpu_ops.cu - CUDA kernels of the sx engine.
// The quantized dot products reproduce ggml-cuda's vec_dot_q4_K_q8_1 / vec_dot_q6_K_q8_1 (MMVQ, VDR 2, 4 warps per row)
// and its q8_1 activation quantization, so the GPU part computes what llama.cpp's CUDA backend computes.
#include <cuda_fp16.h>
#include <cstdint>
#include <cfloat>
#include "gpu_ops.h"

struct __align__(4) dq4K { half2 dm; uint8_t scales[12]; uint8_t qs[128]; };
struct __align__(2) dq6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };
struct __align__(4) dq81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(dq4K) == 144, "dq4K");
static_assert(sizeof(dq6K) == 210, "dq6K");
static_assert(sizeof(dq81) == 36, "dq81");

static int g_nsm = 34;

static __device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 32);
    return x;
}
static __device__ __forceinline__ int warp_sum_i(int x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 32);
    return x;
}
static __device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, 32));
    return x;
}
static __device__ __forceinline__ int get_int_b2(const void *x, const int i32) {
    const uint16_t *x16 = (const uint16_t *)x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
static __device__ __forceinline__ int get_int_b4(const void *x, const int i32) { return ((const int *)x)[i32]; }

// ---- ggml vec_dot_q4_K_q8_1 (iqs in 0,2..30) --------------------------------------------------
static __device__ __forceinline__ float vd_q4K(const dq4K *__restrict__ bq4, const dq81 *__restrict__ bq8_1, const int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int *q4 = (const int *)(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    const uint16_t *scales = (const uint16_t *)bq4->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) - (int32_t)(j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t *sc = (const uint8_t *)aux;
    const uint8_t *m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const dq81 *bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int *q8 = (const int *)bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = __dp4a(v1i, u[2 * i + 1], __dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i + 1], __dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(bq4->dm);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// ---- ggml vec_dot_q6_K_q8_1 ---------------------------------------------------------------------
static __device__ __forceinline__ float vd_q6K(const dq6K *__restrict__ bq6, const dq81 *__restrict__ bq8_1, const int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    int vl[2], vh[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        vl[j] = get_int_b2(bq6->ql, iqs + j);
        vh[j] = get_int_b2(bq6->qh, 8 * (iqs / 16) + iqs % 8 + j) >> vh_shift;
    }
    const int8_t *scales = bq6->scales + scale_offset;
    int u[4];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) u[2 * i + j] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % 8 + j);
        d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
    }
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
            sumi = __dp4a(vil | vih, u[2 * i + j], sumi);
            sumi = __dp4a((int)0xE0E0E0E0, u[2 * i + j], sumi);
        }
        sumf += d8[i] * (sumi * sc);
    }
    return __half2float(bq6->d) * sumf;
}

// ---- q8_1 quantization (ggml quantize_q8_1) --------------------------------------------------------
static __device__ __forceinline__ void quant_block(const float xi, dq81 *y, dq81 *yh) {
    const int lane = threadIdx.x & 31;
    float amax = warp_max(fabsf(xi));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t)roundf(xi / d);
    const int sum = warp_sum_i((int)q);
    y->qs[lane] = q;
    if (yh) yh->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(d, d * sum);
        if (yh) yh->ds = make_half2(d, d * sum);
    }
}

__global__ void k_quantize_q8_1(const float *__restrict__ x, dq81 *__restrict__ y, int n, dq81 *yh) {
    const int nb = n / 32;
    const int ib = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int row = blockIdx.y;
    if (ib >= nb) return;
    const float xi = x[(int64_t)row * n + ib * 32 + (threadIdx.x & 31)];
    quant_block(xi, y + (int64_t)row * nb + ib, (yh && row == 0) ? yh + ib : nullptr);
    if (yh) __threadfence_system();
}

// ---- MMVQ over a job list (grid-stride over flattened rows, 4 warps per row) -----------------------
template <int NT>
__global__ void __launch_bounds__(128) k_mmvq(const JobList *__restrict__ jl) {
    __shared__ float red[3][NT][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nj = jl->n, total = jl->total;
    const MatJob *jobs = jl->jobs;  // lists may hold more than SX_MAXJ jobs (larger allocation)
    for (int r = blockIdx.x; r < total; r += gridDim.x) {
        int lo = 0, hi = nj - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (jobs[mid].row0 <= r) lo = mid;
            else hi = mid - 1;
        }
        const MatJob *J = &jobs[lo];
        const uint8_t *W = J->W;
        if (W == nullptr) continue;
        const int row = r - J->row0;
        const int nblk = J->nblk, ntok = J->ntok, xs = J->x_stride;
        const dq81 *x = (const dq81 *)J->x;
        float tmp[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) tmp[t] = 0.0f;
        const int kqs = 2 * (tid & 15);
        if (J->type == 12) {
            const dq4K *b = (const dq4K *)(W + (int64_t)row * J->row_bytes);
            for (int kbx = tid >> 4; kbx < nblk; kbx += 8) {
#pragma unroll
                for (int t = 0; t < NT; t++)
                    if (t < ntok) tmp[t] += vd_q4K(b + kbx, x + t * xs + kbx * 8, kqs);
            }
        } else {
            const dq6K *b = (const dq6K *)(W + (int64_t)row * J->row_bytes);
            for (int kbx = tid >> 4; kbx < nblk; kbx += 8) {
#pragma unroll
                for (int t = 0; t < NT; t++)
                    if (t < ntok) tmp[t] += vd_q6K(b + kbx, x + t * xs + kbx * 8, kqs);
            }
        }
        if (warp > 0) {
#pragma unroll
            for (int t = 0; t < NT; t++) red[warp - 1][t][lane] = tmp[t];
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int t = 0; t < NT; t++) {
                float v = tmp[t];
#pragma unroll
                for (int l = 0; l < 3; l++) v += red[l][t][lane];
                v = warp_sum(v);
                if (lane == 0 && t < ntok) J->y[(int64_t)t * J->y_stride + row] = v;
            }
        }
        __syncthreads();
    }
}

// ---- f32 GEMV (router): 8 warps per row ------------------------------------------------------------
__global__ void __launch_bounds__(256) k_gemv_f32(const float *__restrict__ W, const float *__restrict__ x, float *__restrict__ y, int ncols,
                                                  int y_stride) {
    const int row = blockIdx.x, t = blockIdx.y;
    const float4 *w4 = (const float4 *)(W + (int64_t)row * ncols);
    const float4 *x4 = (const float4 *)(x + (int64_t)t * ncols);
    float s = 0.0f;
    for (int i = threadIdx.x; i < ncols / 4; i += 256) {
        const float4 a = w4[i], b = x4[i];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    __shared__ float sh[8];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? sh[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) y[(int64_t)t * y_stride + row] = v;
    }
}

// ---- residual add + RMS norm with up to 3 weight vectors ---------------------------------------------
__global__ void __launch_bounds__(1024) k_residual_norm(float *__restrict__ h, const float *__restrict__ a, int n, float eps,
                                                        const float *__restrict__ w0, float *__restrict__ y0, const float *__restrict__ w1,
                                                        float *__restrict__ y1, const float *__restrict__ w2, float *__restrict__ y2) {
    const int row = blockIdx.x;
    float *hr = h + (int64_t)row * n;
    const float *ar = a ? a + (int64_t)row * n : nullptr;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = hr[i];
        if (ar) {
            v = ar[i] + v;
            hr[i] = v;
        }
        ss += v * v;
    }
    __shared__ float sh[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    ss = (threadIdx.x & 31) < (blockDim.x >> 5) ? sh[threadIdx.x & 31] : 0.0f;
    ss = warp_sum(ss);
    const float mean = ss / n;
    const float r = rsqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r * hr[i];
        if (w0) y0[(int64_t)row * n + i] = v * w0[i];
        if (w1) y1[(int64_t)row * n + i] = v * w1[i];
        if (w2) y2[(int64_t)row * n + i] = v * w2[i];
    }
}

// ---- fused: residual add + RMS norm (n = 4096, one row) + q8_1 quantization of the first output ---------
// Same arithmetic, in the same order, as k_residual_norm followed by k_quantize_q8_1 (bit-identical results).
__global__ void __launch_bounds__(1024) k_norm_q8(float *__restrict__ h, const float *__restrict__ a, float eps, const float *__restrict__ w0,
                                                  float *__restrict__ y0, dq81 *__restrict__ q0, const float *__restrict__ w1,
                                                  float *__restrict__ y1, const float *__restrict__ w2, float *__restrict__ y2) {
    const int tid = threadIdx.x, warp = tid >> 5;
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = tid + 1024 * j;
        v[j] = h[i];
        if (a) {
            v[j] = a[i] + v[j];
            h[i] = v[j];
        }
        ss += v[j] * v[j];
    }
    __shared__ float sh[32];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) sh[warp] = ss;
    __syncthreads();
    ss = sh[tid & 31];
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / 4096 + eps);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = tid + 1024 * j;
        const float nv = r * v[j];
        const float y = nv * w0[i];
        if (y0) y0[i] = y;
        quant_block(y, q0 + 32 * j + warp, nullptr);
        if (w1) y1[i] = nv * w1[i];
        if (w2) y2[i] = nv * w2[i];
    }
}

// ---- fused decode attention for one token: rope(Q,K) + K/V store + attention + q8_1 of the output ------
// one block per kv head, one warp per q head of its group (G = 8), head_dim 128
__global__ void __launch_bounds__(256) k_attn_fused(float *__restrict__ qkv, half *__restrict__ kc, half *__restrict__ vc,
                                                    dq81 *__restrict__ outq, int n_head, int n_head_kv, int pos, const int *dpos,
                                                    float theta_scale, float scale, float *__restrict__ outf) {
    if (dpos) pos = *dpos;
    const int kvh = blockIdx.x;
    const int G = n_head / n_head_kv;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvd = n_head_kv * 128;
    __shared__ float qs[8][128];
    // rope + store K/V of the current position (64 pairs, threads 0..63), as k_rope_store does
    if (threadIdx.x < 64) {
        const int i = threadIdx.x;
        float *x = qkv + n_head * 128 + kvh * 128;
        const float theta = pos * powf(theta_scale, (float)i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[i], x1 = x[i + 64];
        half *kp = kc + (int64_t)pos * kvd + kvh * 128;
        kp[i] = __float2half(x0 * c - x1 * s);
        kp[i + 64] = __float2half(x0 * s + x1 * c);
        const float *v = qkv + n_head * 128 + kvd + kvh * 128;
        half *vp = vc + (int64_t)pos * kvd + kvh * 128;
        vp[i] = __float2half(v[i]);
        vp[i + 64] = __float2half(v[i + 64]);
    }
    const int h = kvh * G + w;
    if (w < G) {
        const float *x = qkv + h * 128;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int i = lane + 32 * r;
            const float theta = pos * powf(theta_scale, (float)i);
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = x[i], x1 = x[i + 64];
            qs[w][i] = x0 * c - x1 * s;
            qs[w][i + 64] = x0 * s + x1 * c;
        }
    }
    __syncthreads();
    if (w >= G) return;
    const int npos = pos + 1;
    const float q0 = qs[w][4 * lane] * scale, q1 = qs[w][4 * lane + 1] * scale, q2 = qs[w][4 * lane + 2] * scale,
                q3 = qs[w][4 * lane + 3] * scale;
    float m = -FLT_MAX, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const half *kb = kc + kvh * 128 + 4 * lane;
    const half *vb = vc + kvh * 128 + 4 * lane;
    int p = 0;
    for (; p + 1 < npos; p += 2) {
        const half2 *k0 = (const half2 *)(kb + (int64_t)p * kvd);
        const half2 *k1 = (const half2 *)(kb + (int64_t)(p + 1) * kvd);
        const float2 ka = __half22float2(k0[0]), kb2 = __half22float2(k0[1]);
        const float2 kc0 = __half22float2(k1[0]), kd = __half22float2(k1[1]);
        float s0 = q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y;
        float s1 = q0 * kc0.x + q1 * kc0.y + q2 * kd.x + q3 * kd.y;
        s0 = warp_sum(s0);
        s1 = warp_sum(s1);
        const float mn = fmaxf(m, fmaxf(s0, s1));
        const float c = expf(m - mn), e0 = expf(s0 - mn), e1 = expf(s1 - mn);
        const half2 *v0 = (const half2 *)(vb + (int64_t)p * kvd);
        const half2 *v1 = (const half2 *)(vb + (int64_t)(p + 1) * kvd);
        const float2 va = __half22float2(v0[0]), vb2 = __half22float2(v0[1]);
        const float2 vc0 = __half22float2(v1[0]), vd = __half22float2(v1[1]);
        l = l * c + e0 + e1;
        a0 = a0 * c + e0 * va.x + e1 * vc0.x;
        a1 = a1 * c + e0 * va.y + e1 * vc0.y;
        a2 = a2 * c + e0 * vb2.x + e1 * vd.x;
        a3 = a3 * c + e0 * vb2.y + e1 * vd.y;
        m = mn;
    }
    if (p < npos) {
        const half2 *k0 = (const half2 *)(kb + (int64_t)p * kvd);
        const float2 ka = __half22float2(k0[0]), kb2 = __half22float2(k0[1]);
        float s0 = q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y;
        s0 = warp_sum(s0);
        const float mn = fmaxf(m, s0);
        const float c = expf(m - mn), e0 = expf(s0 - mn);
        const half2 *v0 = (const half2 *)(vb + (int64_t)p * kvd);
        const float2 va = __half22float2(v0[0]), vb2 = __half22float2(v0[1]);
        l = l * c + e0;
        a0 = a0 * c + e0 * va.x;
        a1 = a1 * c + e0 * va.y;
        a2 = a2 * c + e0 * vb2.x;
        a3 = a3 * c + e0 * vb2.y;
        m = mn;
    }
    const float il = 1.0f / l;
    const float o[4] = {a0 * il, a1 * il, a2 * il, a3 * il};
    if (outf) {  // f32 output for the f32-activation O projection
        *(float4 *)(outf + h * 128 + 4 * lane) = make_float4(o[0], o[1], o[2], o[3]);
        return;
    }
    // q8_1 of the head output: 4 blocks of 32 dims = 8 lanes x 4 values each (same d/q/sum as quant_block)
    float amax = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off, 32));
    const float d = amax / 127.0f;
    int8_t q[4];
    int sum = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        q[c] = amax == 0.0f ? 0 : (int8_t)roundf(o[c] / d);
        sum += q[c];
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off, 32);
    dq81 *blk = outq + h * 4 + (lane >> 3);
    char4 qv;
    qv.x = q[0];
    qv.y = q[1];
    qv.z = q[2];
    qv.w = q[3];
    *(char4 *)(blk->qs + 4 * (lane & 7)) = qv;
    if ((lane & 7) == 0) blk->ds = make_half2(d, d * sum);
}

// ---- two f32 GEMVs (router of this layer + predicted router of the next) in one launch ----------------
__global__ void __launch_bounds__(256) k_gemv_f32_2(const float *__restrict__ W0, const float *__restrict__ x0, float *__restrict__ y0,
                                                    const float *__restrict__ W1, const float *__restrict__ x1, float *__restrict__ y1, int ncols) {
    const int row = blockIdx.x, z = blockIdx.y;
    const float *W = z ? W1 : W0;
    const float *x = z ? x1 : x0;
    float *y = z ? y1 : y0;
    const float4 *w4 = (const float4 *)(W + (int64_t)row * ncols);
    const float4 *x4 = (const float4 *)x;
    float s = 0.0f;
    for (int i = threadIdx.x; i < ncols / 4; i += 256) {
        const float4 a = w4[i], b = x4[i];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    __shared__ float sh[8];
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < 8 ? sh[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) y[row] = v;
    }
}

// ---- NEOX rope on Q and K, store K and V (f16) into the cache ------------------------------------------
__global__ void k_rope_store(float *__restrict__ qkv, half *__restrict__ kc, half *__restrict__ vc, int n_head, int n_head_kv, int hd,
                             int pos0, int qkv_stride, float theta_scale) {
    const int t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;  // pair (i, i + hd/2)
    const int pos = pos0 + t;
    float *row = qkv + (int64_t)t * qkv_stride;
    float *x = hh < n_head ? row + hh * hd : row + n_head * hd + (hh - n_head) * hd;
    const float theta = pos * powf(theta_scale, (float)i);
    const float c = cosf(theta), s = sinf(theta);
    const float x0 = x[i], x1 = x[i + hd / 2];
    const float o0 = x0 * c - x1 * s;
    const float o1 = x0 * s + x1 * c;
    x[i] = o0;
    x[i + hd / 2] = o1;
    if (hh >= n_head) {
        const int kvh = hh - n_head;
        const int kvd = n_head_kv * hd;
        half *kp = kc + (int64_t)pos * kvd + kvh * hd;
        kp[i] = __float2half(o0);
        kp[i + hd / 2] = __float2half(o1);
        const float *v = row + n_head * hd + kvd + kvh * hd;
        half *vp = vc + (int64_t)pos * kvd + kvh * hd;
        vp[i] = __float2half(v[i]);
        vp[i + hd / 2] = __float2half(v[i + hd / 2]);
    }
}

// ---- attention (online softmax), one block per (kv head, token), one warp per q head of the group ----
// head_dim 128: lane holds 4 dims
__global__ void __launch_bounds__(256) k_attention(const float *__restrict__ qkv, const half *__restrict__ kc, const half *__restrict__ vc,
                                                   float *__restrict__ out, int n_head, int n_head_kv, int pos0, int qkv_stride, float scale) {
    const int kvh = blockIdx.x, t = blockIdx.y;
    const int G = n_head / n_head_kv;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w >= G) return;
    const int h = kvh * G + w;
    const int npos = pos0 + t + 1;
    const int kvd = n_head_kv * 128;
    const float4 qv = *(const float4 *)(qkv + (int64_t)t * qkv_stride + h * 128 + 4 * lane);
    const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;
    float m = -FLT_MAX, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const half *kb = kc + kvh * 128 + 4 * lane;
    const half *vb = vc + kvh * 128 + 4 * lane;
    int p = 0;
    for (; p + 1 < npos; p += 2) {
        const half2 *k0 = (const half2 *)(kb + (int64_t)p * kvd);
        const half2 *k1 = (const half2 *)(kb + (int64_t)(p + 1) * kvd);
        const float2 ka = __half22float2(k0[0]), kb2 = __half22float2(k0[1]);
        const float2 kc0 = __half22float2(k1[0]), kd = __half22float2(k1[1]);
        float s0 = q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y;
        float s1 = q0 * kc0.x + q1 * kc0.y + q2 * kd.x + q3 * kd.y;
        s0 = warp_sum(s0);
        s1 = warp_sum(s1);
        const float mn = fmaxf(m, fmaxf(s0, s1));
        const float c = expf(m - mn), e0 = expf(s0 - mn), e1 = expf(s1 - mn);
        const half2 *v0 = (const half2 *)(vb + (int64_t)p * kvd);
        const half2 *v1 = (const half2 *)(vb + (int64_t)(p + 1) * kvd);
        const float2 va = __half22float2(v0[0]), vb2 = __half22float2(v0[1]);
        const float2 vc0 = __half22float2(v1[0]), vd = __half22float2(v1[1]);
        l = l * c + e0 + e1;
        a0 = a0 * c + e0 * va.x + e1 * vc0.x;
        a1 = a1 * c + e0 * va.y + e1 * vc0.y;
        a2 = a2 * c + e0 * vb2.x + e1 * vd.x;
        a3 = a3 * c + e0 * vb2.y + e1 * vd.y;
        m = mn;
    }
    if (p < npos) {
        const half2 *k0 = (const half2 *)(kb + (int64_t)p * kvd);
        const float2 ka = __half22float2(k0[0]), kb2 = __half22float2(k0[1]);
        float s0 = q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y;
        s0 = warp_sum(s0);
        const float mn = fmaxf(m, s0);
        const float c = expf(m - mn), e0 = expf(s0 - mn);
        const half2 *v0 = (const half2 *)(vb + (int64_t)p * kvd);
        const float2 va = __half22float2(v0[0]), vb2 = __half22float2(v0[1]);
        l = l * c + e0;
        a0 = a0 * c + e0 * va.x;
        a1 = a1 * c + e0 * va.y;
        a2 = a2 * c + e0 * vb2.x;
        a3 = a3 * c + e0 * vb2.y;
        m = mn;
    }
    const float il = 1.0f / l;
    float4 o;
    o.x = a0 * il;
    o.y = a1 * il;
    o.z = a2 * il;
    o.w = a3 * il;
    *(float4 *)(out + (int64_t)t * n_head * 128 + h * 128 + 4 * lane) = o;
}

// ---- prefill attention, tiled (FP32 SIMT, online softmax): one block = one kv head x 8 tokens x its 8 q heads (64 rows);
// K/V tiles of 32 positions are staged as f32 in shared memory and reused by all 64 rows. Scores and the weighted sum are
// f32 as in k_attention (only the summation order differs). Thread (ty, tx) = (tid / 8, tid % 8): rows 2ty, 2ty+1 (same
// token), score columns tx + 8c, output dims 4tx + 32c (c = 0..3). Requires head_dim 128 and 8 q heads per kv head.
#define AT_TT 8
#define AT_TK 32
#define AT_LD 132
#define AT_SMEM ((64 * AT_LD + 2 * AT_TK * AT_LD + 64 * (AT_TK + 1)) * 4)
__global__ void __launch_bounds__(256) k_attn_tile(const float *__restrict__ qkv, const half *__restrict__ kc, const half *__restrict__ vc,
                                                   float *__restrict__ out, int n_head, int n_head_kv, int pos0, int ntok, int qkv_stride,
                                                   float scale) {
    extern __shared__ float sm_at[];
    float *sQ = sm_at;
    float *sK = sQ + 64 * AT_LD;
    float *sV = sK + AT_TK * AT_LD;
    float *sP = sV + AT_TK * AT_LD;
    const int kvh = blockIdx.x, t0 = blockIdx.y * AT_TT;
    const int kvd = n_head_kv * 128;
    const int tid = threadIdx.x, ty = tid >> 3, tx = tid & 7;
    for (int i = tid; i < 64 * 32; i += 256) {
        const int r = i >> 5, d4 = i & 31, tt = r >> 3, g = r & 7;
        float4 q = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t0 + tt < ntok) q = *(const float4 *)(qkv + (int64_t)(t0 + tt) * qkv_stride + (kvh * 8 + g) * 128 + 4 * d4);
        q.x *= scale;
        q.y *= scale;
        q.z *= scale;
        q.w *= scale;
        *(float4 *)(sQ + r * AT_LD + 4 * d4) = q;
    }
    const int r0 = 2 * ty, r1 = r0 + 1, tt = r0 >> 3;
    const int lim = pos0 + t0 + tt;                                  // last position this row pair attends to
    const int lastpos = pos0 + min(t0 + AT_TT, ntok) - 1;            // last position of the block
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    float4 o0[4], o1[4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
        o0[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o1[c] = o0[c];
    }
    for (int p0 = 0; p0 <= lastpos; p0 += AT_TK) {
        __syncthreads();
        for (int i = tid; i < AT_TK * 16; i += 256) {
            const int j = i >> 4, c8 = i & 15, p = p0 + j;
            float4 ka = make_float4(0.0f, 0.0f, 0.0f, 0.0f), kb = ka, va = ka, vb = ka;
            if (p <= lastpos) {
                const uint4 kq = *(const uint4 *)(kc + (int64_t)p * kvd + kvh * 128 + 8 * c8);
                const uint4 vq = *(const uint4 *)(vc + (int64_t)p * kvd + kvh * 128 + 8 * c8);
                const half2 *kh = (const half2 *)&kq, *vh = (const half2 *)&vq;
                float2 a = __half22float2(kh[0]), b = __half22float2(kh[1]), c2 = __half22float2(kh[2]), d2 = __half22float2(kh[3]);
                ka = make_float4(a.x, a.y, b.x, b.y);
                kb = make_float4(c2.x, c2.y, d2.x, d2.y);
                a = __half22float2(vh[0]);
                b = __half22float2(vh[1]);
                c2 = __half22float2(vh[2]);
                d2 = __half22float2(vh[3]);
                va = make_float4(a.x, a.y, b.x, b.y);
                vb = make_float4(c2.x, c2.y, d2.x, d2.y);
            }
            *(float4 *)(sK + j * AT_LD + 8 * c8) = ka;
            *(float4 *)(sK + j * AT_LD + 8 * c8 + 4) = kb;
            *(float4 *)(sV + j * AT_LD + 8 * c8) = va;
            *(float4 *)(sV + j * AT_LD + 8 * c8 + 4) = vb;
        }
        __syncthreads();
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int d = 0; d < 128; d += 4) {
            const float4 qa = *(const float4 *)(sQ + r0 * AT_LD + d), qb = *(const float4 *)(sQ + r1 * AT_LD + d);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const float4 k = *(const float4 *)(sK + (tx + 8 * c) * AT_LD + d);
                s0[c] += qa.x * k.x + qa.y * k.y + qa.z * k.z + qa.w * k.w;
                s1[c] += qb.x * k.x + qb.y * k.y + qb.z * k.z + qb.w * k.w;
            }
        }
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (p0 + tx + 8 * c > lim) {
                s0[c] = -FLT_MAX;
                s1[c] = -FLT_MAX;
            }
            mx0 = fmaxf(mx0, s0[c]);
            mx1 = fmaxf(mx1, s1[c]);
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float c0 = expf(m0 - mn0), c1 = expf(m1 - mn1);
        float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float e0 = expf(s0[c] - mn0), e1 = expf(s1[c] - mn1);
            sP[r0 * (AT_TK + 1) + tx + 8 * c] = e0;
            sP[r1 * (AT_TK + 1) + tx + 8 * c] = e1;
            ps0 += e0;
            ps1 += e1;
        }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            ps0 += __shfl_xor_sync(0xffffffff, ps0, o);
            ps1 += __shfl_xor_sync(0xffffffff, ps1, o);
        }
        l0 = l0 * c0 + ps0;
        l1 = l1 * c1 + ps1;
        m0 = mn0;
        m1 = mn1;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            o0[c].x *= c0, o0[c].y *= c0, o0[c].z *= c0, o0[c].w *= c0;
            o1[c].x *= c1, o1[c].y *= c1, o1[c].z *= c1, o1[c].w *= c1;
        }
        __syncwarp();  // the P rows of this row pair are written and read by the same 8 lanes
#pragma unroll 4
        for (int j = 0; j < AT_TK; j++) {
            const float pa = sP[r0 * (AT_TK + 1) + j], pb = sP[r1 * (AT_TK + 1) + j];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const float4 v = *(const float4 *)(sV + j * AT_LD + 4 * tx + 32 * c);
                o0[c].x += pa * v.x, o0[c].y += pa * v.y, o0[c].z += pa * v.z, o0[c].w += pa * v.w;
                o1[c].x += pb * v.x, o1[c].y += pb * v.y, o1[c].z += pb * v.z, o1[c].w += pb * v.w;
            }
        }
    }
    if (t0 + tt < ntok) {
        const float i0 = 1.0f / l0, i1 = 1.0f / l1;
        float *ob = out + (int64_t)(t0 + tt) * n_head * 128 + kvh * 8 * 128;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const int d = 4 * tx + 32 * c;
            *(float4 *)(ob + (r0 & 7) * 128 + d) = make_float4(o0[c].x * i0, o0[c].y * i0, o0[c].z * i0, o0[c].w * i0);
            *(float4 *)(ob + (r1 & 7) * 128 + d) = make_float4(o1[c].x * i1, o1[c].y * i1, o1[c].z * i1, o1[c].w * i1);
        }
    }
}

// ---- prefill attention on tensor cores (mma.sync m16n8k16, f16 x f16 -> f32), FlashAttention-2 style: one block = one kv
// head x 8 tokens x its 8 q heads = 64 rows, 4 warps x 16 rows (warp w: tokens 2w, 2w+1); K/V tiles of 64 positions staged
// in shared memory as cached (f16). Q (scaled) and the probabilities P are rounded to f16 for the two products; scores,
// softmax statistics and the output accumulate in f32. Fragment layouts as in the PTX ISA (groupID g = lane/4, t = lane%4).
#define AM_TK 64
#define AM_LD 136
static __device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const half2 h = __floats2half2_rn(lo, hi);
    return *(const uint32_t *)&h;
}
// QSPLIT: Q = Qhi + Qlo (two f16 parts, two products per K fragment): the scores are then as accurate as with f32 Q
template <bool QSPLIT>
__global__ void __launch_bounds__(128) k_attn_mma(const float *__restrict__ qkv, const half *__restrict__ kc, const half *__restrict__ vc,
                                                  float *__restrict__ out, int n_head, int n_head_kv, int pos0, int ntok, int qkv_stride,
                                                  float scale) {
    __shared__ __align__(16) half sK[AM_TK * AM_LD];
    __shared__ __align__(16) half sV[AM_TK * AM_LD];
    const int kvh = blockIdx.x, t0 = blockIdx.y * 8;
    const int kvd = n_head_kv * 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const float qs = scale * 1.4426950408889634f;  // scores in log2 units: softmax with exp2
    const int rw = warp * 16;
    uint32_t qa[8][4], ql[QSPLIT ? 8 : 1][4];
#pragma unroll
    for (int pass = 0; pass < (QSPLIT ? 2 : 1); pass++) {
        if (pass) __syncthreads();
        for (int i = tid; i < 64 * 32; i += 128) {  // Q of the 64 rows (row = token * 8 + head), scaled, f16, staged in sK
            const int r = i >> 5, d4 = i & 31, tt = r >> 3, h = r & 7;
            float4 q = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t0 + tt < ntok) q = *(const float4 *)(qkv + (int64_t)(t0 + tt) * qkv_stride + (kvh * 8 + h) * 128 + 4 * d4);
            q.x *= qs, q.y *= qs, q.z *= qs, q.w *= qs;
            half2 a = __floats2half2_rn(q.x, q.y), b = __floats2half2_rn(q.z, q.w);
            if (pass) {  // the low part: what f16 rounding of the high part dropped
                const float2 af = __half22float2(a), bf = __half22float2(b);
                a = __floats2half2_rn(q.x - af.x, q.y - af.y);
                b = __floats2half2_rn(q.z - bf.x, q.w - bf.y);
            }
            half2 *dst = (half2 *)(sK + r * AM_LD + 4 * d4);
            dst[0] = a;
            dst[1] = b;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            const half *q0 = sK + (rw + g) * AM_LD + 16 * kk + 2 * t, *q1 = q0 + 8 * AM_LD;
            uint32_t *dq = pass ? ql[QSPLIT ? kk : 0] : qa[kk];
            dq[0] = *(const uint32_t *)q0;
            dq[1] = *(const uint32_t *)q1;
            dq[2] = *(const uint32_t *)(q0 + 8);
            dq[3] = *(const uint32_t *)(q1 + 8);
        }
    }
    const int tta = (rw + g) >> 3, ttb = (rw + g + 8) >> 3;  // tokens of this thread's two rows
    const int lima = pos0 + t0 + tta, limb = pos0 + t0 + ttb;
    const int lastpos = pos0 + min(t0 + 8, ntok) - 1;
    float ma = -FLT_MAX, mb = -FLT_MAX, la = 0.0f, lb = 0.0f;
    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    for (int p0 = 0; p0 <= lastpos; p0 += AM_TK) {
        __syncthreads();
        for (int i = tid; i < AM_TK * 16; i += 128) {
            const int j = i >> 4, c8 = i & 15, p = p0 + j;
            uint4 kq = make_uint4(0u, 0u, 0u, 0u), vq = kq;
            if (p <= lastpos) {
                kq = *(const uint4 *)(kc + (int64_t)p * kvd + kvh * 128 + 8 * c8);
                vq = *(const uint4 *)(vc + (int64_t)p * kvd + kvh * 128 + 8 * c8);
            }
            *(uint4 *)(sK + j * AM_LD + 8 * c8) = kq;
            *(uint4 *)(sV + j * AM_LD + 8 * c8) = vq;
        }
        __syncthreads();
        float sc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; kk++) {
                const half *kp = sK + (8 * nt + g) * AM_LD + 16 * kk + 2 * t;
                const uint32_t b0 = *(const uint32_t *)kp, b1 = *(const uint32_t *)(kp + 8);
                mma16816(sc[nt], qa[kk], b0, b1);
                if (QSPLIT) mma16816(sc[nt], ql[QSPLIT ? kk : 0], b0, b1);
            }
        }
        float mxa = -FLT_MAX, mxb = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int p = p0 + 8 * nt + 2 * t + e;
                if (p > lima) sc[nt][e] = -FLT_MAX;
                if (p > limb) sc[nt][2 + e] = -FLT_MAX;
                mxa = fmaxf(mxa, sc[nt][e]);
                mxb = fmaxf(mxb, sc[nt][2 + e]);
            }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffff, mxa, off));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffff, mxb, off));
        }
        const float mna = fmaxf(ma, mxa), mnb = fmaxf(mb, mxb);
        const float ca = exp2f(ma - mna), cb = exp2f(mb - mnb);
        float suma = 0.0f, sumb = 0.0f;
        uint32_t pa[4][4];
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const float e0 = exp2f(sc[nt][0] - mna), e1 = exp2f(sc[nt][1] - mna);
            const float e2 = exp2f(sc[nt][2] - mnb), e3 = exp2f(sc[nt][3] - mnb);
            suma += e0 + e1;
            sumb += e2 + e3;
            pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(e0, e1);
            pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(e2, e3);
        }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            suma += __shfl_xor_sync(0xffffffff, suma, off);
            sumb += __shfl_xor_sync(0xffffffff, sumb, off);
        }
        la = la * ca + suma;
        lb = lb * cb + sumb;
        ma = mna;
        mb = mnb;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            o[j][0] *= ca, o[j][1] *= ca;
            o[j][2] *= cb, o[j][3] *= cb;
        }
#pragma unroll
        for (int kk = 0; kk < 4; kk++)
#pragma unroll
            for (int j = 0; j < 16; j++) {
                uint32_t b0, b1;
                const unsigned addr = (unsigned)__cvta_generic_to_shared(sV + (16 * kk + (lane & 15)) * AM_LD + 8 * j);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[j], pa[kk], b0, b1);
            }
    }
    const float ia = 1.0f / la, ib = 1.0f / lb;
    if (t0 + tta < ntok) {
        float *ob = out + (int64_t)(t0 + tta) * n_head * 128 + (kvh * 8 + ((rw + g) & 7)) * 128 + 2 * t;
#pragma unroll
        for (int j = 0; j < 16; j++) *(float2 *)(ob + 8 * j) = make_float2(o[j][0] * ia, o[j][1] * ia);
    }
    if (t0 + ttb < ntok) {
        float *ob = out + (int64_t)(t0 + ttb) * n_head * 128 + (kvh * 8 + ((rw + g + 8) & 7)) * 128 + 2 * t;
#pragma unroll
        for (int j = 0; j < 16; j++) *(float2 *)(ob + 8 * j) = make_float2(o[j][2] * ib, o[j][3] * ib);
    }
}

// ---- top-k of 128 scores in one block of 128 threads (descending, ties -> lower index) ----------------
static __device__ __forceinline__ void block_topk128(float s, int k, int *sel, float *sv, int *si) {
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    for (int j = 0; j < k; j++) {
        float v = s;
        int idx = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffff, v, o, 32);
            const int i2 = __shfl_xor_sync(0xffffffff, idx, o, 32);
            if (v2 > v || (v2 == v && i2 < idx)) {
                v = v2;
                idx = i2;
            }
        }
        if (lane == 0) {
            sv[warp] = v;
            si[warp] = idx;
        }
        __syncthreads();
        if (e == 0) {
            float bv = sv[0];
            int bi = si[0];
            for (int q = 1; q < 4; q++)
                if (sv[q] > bv || (sv[q] == bv && si[q] < bi)) {
                    bv = sv[q];
                    bi = si[q];
                }
            sel[j] = bi;
        }
        __syncthreads();
        if (e == sel[j]) s = -FLT_MAX;
    }
}

static __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void __launch_bounds__(128) k_router_topk(const float *__restrict__ logits, const float *__restrict__ bias, int *ids, float *w, int k) {
    __shared__ float sv[4];
    __shared__ int si[4];
    __shared__ int sel[8];
    const int t = blockIdx.x, e = threadIdx.x;
    const float s = sigm(logits[t * 128 + e]) + bias[e];
    block_topk128(s, k, sel, sv, si);
    if (e == 0) {
        float pw[8], sum = 0.0f;
        for (int j = 0; j < k; j++) {
            pw[j] = sigm(logits[t * 128 + sel[j]]);
            sum += pw[j];
        }
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int j = 0; j < k; j++) {
            ids[t * k + j] = sel[j];
            w[t * k + j] = pw[j] / sum;
        }
    }
}

static __device__ __forceinline__ void add_job(JobList &L, const void *W, int64_t rb, int type, int nrows, int nblk, const void *x, float *y) {
    MatJob &J = L.jobs[L.n];
    J.W = (const uint8_t *)W;
    J.row_bytes = rb;
    J.x = x;
    J.y = y;
    J.nrows = nrows;
    J.nblk = nblk;
    J.type = type;
    J.row0 = L.total;
    J.x_stride = 0;
    J.y_stride = 0;
    J.ntok = 1;
    J.pad = 0;
    L.n++;
    L.total += nrows;
}

__global__ void __launch_bounds__(128) k_route_decode(RouteArgs a, dq81 *host_xq) {
    __shared__ float sv[4];
    __shared__ int si[4];
    __shared__ int sel[3][8];
    const int e = threadIdx.x;
    // mirror the FFN input activations to the host packet
    if (host_xq) {
        const dq81 *xq = (const dq81 *)a.xq;
        host_xq[e] = xq[e];
        __threadfence_system();
    }
    for (int z = 0; z < 3; z++) {
        const float *Lg = z == 0 ? a.logits : (z == 1 ? a.pl1 : a.pl2);
        const float *B = z == 0 ? a.bias : (z == 1 ? a.pb1 : a.pb2);
        if (Lg == nullptr) {
            if (e < 8) sel[z][e] = -1;
            continue;
        }
        const float s = sigm(Lg[e]) + B[e];
        block_topk128(s, 8, sel[z], sv, si);
    }
    __syncthreads();
    if (e == 0) {
        RouteOut &o = *a.dev_out;
        float pw[8], sum = 0.0f;
        for (int j = 0; j < 8; j++) {
            pw[j] = sigm(a.logits[sel[0][j]]);
            sum += pw[j];
        }
        sum = fmaxf(sum, 6.103515625e-5f);
        JobList &gu = *a.jl_gu;
        JobList &dn = *a.jl_dn;
        gu.n = 0;
        gu.total = 0;
        dn.n = 0;
        dn.total = 0;
        const dq81 *hq = (const dq81 *)a.hq;
        add_job(gu, a.sh_gate, 2304, 12, 1280, 16, a.xq, a.gu);
        add_job(gu, a.sh_up, 2304, 12, 1280, 16, a.xq, a.gu + 1280);
        add_job(dn, a.sh_down, a.down_row_bytes, a.down_type, 4096, 5, hq, a.ys);
        int mask = 0;
        for (int j = 0; j < 8; j++) {
            o.ids[j] = sel[0][j];
            o.w[j] = pw[j] / sum;
            o.pred[j] = sel[1][j];
            o.pred[8 + j] = sel[2][j];
            const int slot = a.allow_gpu ? a.vram_tab[sel[0][j]] : -1;
            if (slot >= 0) {
                mask |= 1 << j;
                const VSlot &S = a.slots[slot];
                add_job(gu, S.gate, 2304, 12, 1280, 16, a.xq, a.gu + (1 + j) * 2560);
                add_job(gu, S.up, 2304, 12, 1280, 16, a.xq, a.gu + (1 + j) * 2560 + 1280);
                add_job(dn, S.down, a.down_row_bytes, a.down_type, 4096, 5, hq + (1 + j) * 40, a.ys + (1 + j) * 4096);
            }
        }
        o.gpu_mask = mask;
        const int seq = a.dseq ? *a.dseq + a.seq : a.seq;
        o.seq = seq;
        if (a.host_out) {
            RouteOut &h = *a.host_out;
            for (int j = 0; j < 8; j++) {
                h.ids[j] = o.ids[j];
                h.w[j] = o.w[j];
            }
            for (int j = 0; j < 16; j++) h.pred[j] = o.pred[j];
            h.gpu_mask = mask;
            __threadfence_system();
            *(volatile int *)&h.seq = seq;
            __threadfence_system();
        }
    }
}

// ---- swiglu + q8_1 -----------------------------------------------------------------------------------
__global__ void k_swiglu_q8(const float *__restrict__ gu, dq81 *__restrict__ hq, int n_ff, const RouteOut *route) {
    const int row = blockIdx.y;
    if (route && row > 0 && !((route->gpu_mask >> (row - 1)) & 1)) return;
    const int nb = n_ff / 32;
    const int ib = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (ib >= nb) return;
    const int lane = threadIdx.x & 31;
    const float *g = gu + (int64_t)row * 2 * n_ff;
    const float gv = g[ib * 32 + lane], uv = g[n_ff + ib * 32 + lane];
    const float hv = (gv / (1.0f + expf(-gv))) * uv;
    quant_block(hv, hq + (int64_t)row * nb + ib, nullptr);
}

// ---- MoE combine ----------------------------------------------------------------------------------------
__global__ void k_moe_combine(float *__restrict__ h, const float *__restrict__ ys, const float *__restrict__ yh, const RouteOut *__restrict__ r,
                              int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int mask = r->gpu_mask;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const float y = ((mask >> k) & 1) ? ys[(1 + k) * n + i] : yh[k * n + i];
        const float v = y * r->w[k];
        acc = k == 0 ? v : acc + v;
    }
    acc = acc + ys[i];
    h[i] = acc + h[i];
}

__global__ void k_moe_combine_batch(float *__restrict__ h, const float *__restrict__ y, const int *__restrict__ map, const float *__restrict__ w,
                                    const float *__restrict__ sh, int n, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float acc = 0.0f;
    for (int j = 0; j < k; j++) {
        const float v = y[(int64_t)map[t * k + j] * n + i] * w[t * k + j];
        acc = j == 0 ? v : acc + v;
    }
    acc = acc + sh[(int64_t)t * n + i];
    h[(int64_t)t * n + i] = acc + h[(int64_t)t * n + i];
}

// ---- argmax ----------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(1024) k_argmax(const float *__restrict__ x, int n, int *out) {
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffff, bv, o, 32);
        const int i2 = __shfl_xor_sync(0xffffffff, bi, o, 32);
        if (v2 > bv || (v2 == bv && i2 < bi)) {
            bv = v2;
            bi = i2;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < 32; q++)
            if (sv[q] > bv || (sv[q] == bv && si[q] < bi)) {
                bv = sv[q];
                bi = si[q];
            }
        out[0] = bi;
        __threadfence_system();
    }
}

__global__ void k_gather_q8(const dq81 *__restrict__ src, dq81 *__restrict__ dst, const int *__restrict__ rows, int nb) {
    const int i = blockIdx.y;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    dst[(int64_t)i * nb + b] = src[(int64_t)rows[i] * nb + b];
}

// ================================ launchers ===================================================================
namespace gpu {

void quantize_q8_1(const float *x, void *y, int n, int nrows, void *y_host, cudaStream_t s) {
    const int nb = n / 32;
    dim3 grid((nb + 7) / 8, nrows);
    k_quantize_q8_1<<<grid, 256, 0, s>>>(x, (dq81 *)y, n, (dq81 *)y_host);
}

void mmvq(const JobList *jl, int max_rows, int nt, cudaStream_t s) {
    int g = g_nsm * 12;
    if (max_rows < g) g = max_rows;
    if (g < 1) g = 1;
    switch (nt) {
        case 1: k_mmvq<1><<<g, 128, 0, s>>>(jl); break;
        case 2: k_mmvq<2><<<g, 128, 0, s>>>(jl); break;
        case 4: k_mmvq<4><<<g, 128, 0, s>>>(jl); break;
        default: k_mmvq<8><<<g, 128, 0, s>>>(jl); break;
    }
}

void gemv_f32(const float *W, const float *x, float *y, int nrows, int ncols, int ntok, int y_stride, cudaStream_t s) {
    dim3 grid(nrows, ntok);
    k_gemv_f32<<<grid, 256, 0, s>>>(W, x, y, ncols, y_stride);
}

void residual_norm(float *h, const float *a, int n, int nrows, float eps, const float *w0, float *y0, const float *w1, float *y1,
                   const float *w2, float *y2, cudaStream_t s) {
    k_residual_norm<<<nrows, 1024, 0, s>>>(h, a, n, eps, w0, y0, w1, y1, w2, y2);
}

void norm_q8(float *h, const float *a, float eps, const float *w0, float *y0, void *q0, const float *w1, float *y1, const float *w2,
             float *y2, cudaStream_t s) {
    k_norm_q8<<<1, 1024, 0, s>>>(h, a, eps, w0, y0, (dq81 *)q0, w1, y1, w2, y2);
}
void attn_fused(float *qkv, uint16_t *kc, uint16_t *vc, void *outq, int n_head, int n_head_kv, int pos, const int *dpos,
                float theta_scale, float scale, cudaStream_t s, float *outf) {
    k_attn_fused<<<n_head_kv, 32 * (n_head / n_head_kv), 0, s>>>(qkv, (half *)kc, (half *)vc, (dq81 *)outq, n_head, n_head_kv, pos, dpos,
                                                                 theta_scale, scale, outf);
}

// ---- split-K decode attention (flash-decoding): positions split over gridDim.y blocks per KV head --------------------
// Same per-position math as k_attn_fused (rope, f16 KV, online softmax with a warp per Q head), but each block covers one
// range of positions and writes its partial (max, sum, unnormalized output) to part[h][split][132]; k_attn_combine merges.
// The block whose range holds the current position ropes K and stores K/V there before it reads it (one block per range).
#define ASPLIT_MIN 64
__global__ void __launch_bounds__(256) k_attn_split(float *__restrict__ qkv, half *__restrict__ kc, half *__restrict__ vc, int n_head,
                                                    int n_head_kv, int pos, const int *dpos, float theta_scale, float scale,
                                                    float *__restrict__ part) {
    if (dpos) pos = *dpos;
    const int kvh = blockIdx.x, sp = blockIdx.y, NS = gridDim.y;
    const int G = n_head / n_head_kv;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvd = n_head_kv * 128;
    const int npos = pos + 1;
    const int chunk = max(ASPLIT_MIN, (npos + NS - 1) / NS);
    const int p0 = sp * chunk, p1 = min(npos, p0 + chunk);
    if (p0 >= npos) return;  // the combine reads only the ranges that exist
    __shared__ float qs[8][128];
    if (p1 == npos && threadIdx.x < 64) {  // this block holds the current position: rope + store its K/V
        const int i = threadIdx.x;
        float *x = qkv + n_head * 128 + kvh * 128;
        const float theta = pos * powf(theta_scale, (float)i);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = x[i], x1 = x[i + 64];
        half *kp = kc + (int64_t)pos * kvd + kvh * 128;
        kp[i] = __float2half(x0 * c - x1 * s);
        kp[i + 64] = __float2half(x0 * s + x1 * c);
        const float *v = qkv + n_head * 128 + kvd + kvh * 128;
        half *vp = vc + (int64_t)pos * kvd + kvh * 128;
        vp[i] = __float2half(v[i]);
        vp[i + 64] = __float2half(v[i + 64]);
    }
    const int h = kvh * G + w;
    if (w < G) {
        const float *x = qkv + h * 128;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int i = lane + 32 * r;
            const float theta = pos * powf(theta_scale, (float)i);
            const float c = cosf(theta), s = sinf(theta);
            const float x0 = x[i], x1 = x[i + 64];
            qs[w][i] = x0 * c - x1 * s;
            qs[w][i + 64] = x0 * s + x1 * c;
        }
    }
    __syncthreads();
    if (w >= G) return;
    const float q0 = qs[w][4 * lane] * scale, q1 = qs[w][4 * lane + 1] * scale, q2 = qs[w][4 * lane + 2] * scale,
                q3 = qs[w][4 * lane + 3] * scale;
    float m = -FLT_MAX, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const half *kb = kc + kvh * 128 + 4 * lane;
    const half *vb = vc + kvh * 128 + 4 * lane;
    int p = p0;
    for (; p + 1 < p1; p += 2) {
        const half2 *k0 = (const half2 *)(kb + (int64_t)p * kvd);
        const half2 *k1 = (const half2 *)(kb + (int64_t)(p + 1) * kvd);
        const float2 ka = __half22float2(k0[0]), kb2 = __half22float2(k0[1]);
        const float2 kc0 = __half22float2(k1[0]), kd = __half22float2(k1[1]);
        float s0 = q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y;
        float s1 = q0 * kc0.x + q1 * kc0.y + q2 * kd.x + q3 * kd.y;
        s0 = warp_sum(s0);
        s1 = warp_sum(s1);
        const float mn = fmaxf(m, fmaxf(s0, s1));
        const float c = expf(m - mn), e0 = expf(s0 - mn), e1 = expf(s1 - mn);
        const half2 *v0 = (const half2 *)(vb + (int64_t)p * kvd);
        const half2 *v1 = (const half2 *)(vb + (int64_t)(p + 1) * kvd);
        const float2 va = __half22float2(v0[0]), vb2 = __half22float2(v0[1]);
        const float2 vc0 = __half22float2(v1[0]), vd = __half22float2(v1[1]);
        l = l * c + e0 + e1;
        a0 = a0 * c + e0 * va.x + e1 * vc0.x;
        a1 = a1 * c + e0 * va.y + e1 * vc0.y;
        a2 = a2 * c + e0 * vb2.x + e1 * vd.x;
        a3 = a3 * c + e0 * vb2.y + e1 * vd.y;
        m = mn;
    }
    if (p < p1) {
        const half2 *k0 = (const half2 *)(kb + (int64_t)p * kvd);
        const float2 ka = __half22float2(k0[0]), kb2 = __half22float2(k0[1]);
        float s0 = q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y;
        s0 = warp_sum(s0);
        const float mn = fmaxf(m, s0);
        const float c = expf(m - mn), e0 = expf(s0 - mn);
        const half2 *v0 = (const half2 *)(vb + (int64_t)p * kvd);
        const float2 va = __half22float2(v0[0]), vb2 = __half22float2(v0[1]);
        l = l * c + e0;
        a0 = a0 * c + e0 * va.x;
        a1 = a1 * c + e0 * va.y;
        a2 = a2 * c + e0 * vb2.x;
        a3 = a3 * c + e0 * vb2.y;
        m = mn;
    }
    float *pp = part + ((int64_t)h * NS + sp) * 132;
    *(float4 *)(pp + 4 + 4 * lane) = make_float4(a0, a1, a2, a3);
    if (lane == 0) {
        pp[0] = m;
        pp[1] = l;
    }
}

// merge of the partials of k_attn_split: one warp per Q head, 4 dims per lane; output f32 (outf) or q8_1 (outq) as k_attn_fused
__global__ void __launch_bounds__(32) k_attn_combine(const float *__restrict__ part, int NS, int pos, const int *dpos,
                                                     dq81 *__restrict__ outq, float *__restrict__ outf) {
    if (dpos) pos = *dpos;
    const int h = blockIdx.x, lane = threadIdx.x;
    const int npos = pos + 1;
    const int chunk = max(ASPLIT_MIN, (npos + NS - 1) / NS);
    const int ns = (npos + chunk - 1) / chunk;
    const float *pp = part + (int64_t)h * NS * 132;
    float M = -FLT_MAX;
    for (int s = 0; s < ns; s++) M = fmaxf(M, pp[s * 132]);
    float L = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < ns; s++) {
        const float f = expf(pp[s * 132] - M);
        L += f * pp[s * 132 + 1];
        const float4 a = *(const float4 *)(pp + s * 132 + 4 + 4 * lane);
        o0 += f * a.x;
        o1 += f * a.y;
        o2 += f * a.z;
        o3 += f * a.w;
    }
    const float il = 1.0f / L;
    const float o[4] = {o0 * il, o1 * il, o2 * il, o3 * il};
    if (outf) {
        *(float4 *)(outf + h * 128 + 4 * lane) = make_float4(o[0], o[1], o[2], o[3]);
        return;
    }
    float amax = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off, 32));
    const float d = amax / 127.0f;
    int8_t q[4];
    int sum = 0;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        q[c] = amax == 0.0f ? 0 : (int8_t)roundf(o[c] / d);
        sum += q[c];
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off, 32);
    dq81 *blk = outq + h * 4 + (lane >> 3);
    char4 qv;
    qv.x = q[0];
    qv.y = q[1];
    qv.z = q[2];
    qv.w = q[3];
    *(char4 *)(blk->qs + 4 * (lane & 7)) = qv;
    if ((lane & 7) == 0) blk->ds = make_half2(d, d * sum);
}

// ---- MMQ: tiled q8_1 x Q4_K / Q6_K matmul for large token batches (prefill) ---------------------------------------
// One block = 64 rows x 64 tokens of one job; per 256-column super-block the weights of the 64 rows are unpacked to int8
// (+ scales) and the q8_1 activations of the 64 tokens are staged in shared memory, then each thread accumulates 4 rows x 4
// tokens with dp4a (8 per 32-column block). The integer dot products are the exact ones of vd_q4K / vd_q6K (same weights,
// same q8_1 activations); only the order of the f32 scale accumulation differs. jobs[].row0 = first tile of the job,
// jl->total = number of tiles; a tile = (row tile, token tile), row tiles first.
#define MQ_R 64
#define MQ_T 64
#define MQ_LD 65  // padded int stride of a staged row / token (conflict-free column reads)
__global__ void __launch_bounds__(256) k_mmq(const JobList *__restrict__ jl) {
    __shared__ int sW[MQ_R * MQ_LD];
    __shared__ int sX[MQ_T * MQ_LD];
    __shared__ float sWs[MQ_R][17];  // Q4_K: d*sc per 32-block (8); Q6_K: d*sc per 16-group (16); padded
    __shared__ float sWm[MQ_R][9];   // Q4_K: dmin*m per 32-block; padded
    __shared__ float sXd[MQ_T][8];   // q8_1 d per 32-block
    __shared__ int sXs[MQ_T][8];     // q8_1 sum of the 32 quants
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    const int nj = jl->n;
    int lo = 0, hi = nj - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (jl->jobs[mid].row0 <= b) lo = mid;
        else hi = mid - 1;
    }
    const MatJob *J = &jl->jobs[lo];
    if (J->W == nullptr) return;
    const int nrt = (J->nrows + MQ_R - 1) / MQ_R;
    const int local = b - J->row0;
    const int r0 = (local % nrt) * MQ_R, t0 = (local / nrt) * MQ_T;
    const int nr = min(MQ_R, J->nrows - r0), ntk = min(MQ_T, J->ntok - t0);
    const bool q4 = J->type == 12;
    const int64_t rb = J->row_bytes;
    const int xs = J->x_stride;
    const dq81 *X = (const dq81 *)J->x + (int64_t)t0 * xs;
    const uint8_t *W = J->W + (int64_t)r0 * rb;
    const int tr = tid & 15, tc = tid >> 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int kb = 0; kb < J->nblk; kb++) {
        __syncthreads();
        // stage weights: 64 rows x 64 ints of int8 values
        for (int idx = tid; idx < MQ_R * 64; idx += 256) {
            const int r = idx >> 6, k = idx & 63, sb = k >> 3, w = k & 7;
            int v = 0;
            if (r < nr) {
                if (q4) {
                    const dq4K *B = (const dq4K *)(W + (int64_t)r * rb) + kb;
                    const int q = ((const int *)(B->qs + 32 * (sb >> 1)))[w];
                    v = (q >> (4 * (sb & 1))) & 0x0F0F0F0F;
                } else {
                    const dq6K *B = (const dq6K *)(W + (int64_t)r * rb + (int64_t)kb * 210);
                    const int h = sb >> 2, j = sb & 3;
                    const int ql = get_int_b2(B->ql, (h * 64 + (j & 1) * 32 + 4 * w) / 4);
                    const int qh = get_int_b2(B->qh, (h * 32 + 4 * w) / 4);
                    const int u = ((ql >> (4 * (j >> 1))) & 0x0F0F0F0F) | (((qh >> (2 * j)) & 0x03030303) << 4);
                    v = (int)__vsub4((unsigned)u, 0x20202020u);
                }
            }
            sW[r * MQ_LD + k] = v;
        }
        if (tid < MQ_R) {
            const int r = tid;
            if (r < nr) {
                if (q4) {
                    const dq4K *B = (const dq4K *)(W + (int64_t)r * rb) + kb;
                    const float2 dm = __half22float2(B->dm);
                    const uint32_t *sc = (const uint32_t *)B->scales;
                    const uint32_t s0 = sc[0], s1 = sc[1], s2 = sc[2];
                    const uint32_t S0 = s0 & 0x3F3F3F3Fu, M0 = s1 & 0x3F3F3F3Fu;
                    const uint32_t S1 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
                    const uint32_t M1 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        sWs[r][q] = dm.x * (float)((S0 >> (8 * q)) & 0xFF);
                        sWs[r][4 + q] = dm.x * (float)((S1 >> (8 * q)) & 0xFF);
                        sWm[r][q] = dm.y * (float)((M0 >> (8 * q)) & 0xFF);
                        sWm[r][4 + q] = dm.y * (float)((M1 >> (8 * q)) & 0xFF);
                    }
                } else {
                    const dq6K *B = (const dq6K *)(W + (int64_t)r * rb + (int64_t)kb * 210);
                    const float d = __half2float(B->d);
#pragma unroll
                    for (int g = 0; g < 16; g++) sWs[r][g] = d * (float)B->scales[g];
                }
            } else {
#pragma unroll
                for (int g = 0; g < 16; g++) sWs[r][g] = 0.0f;
#pragma unroll
                for (int g = 0; g < 8; g++) sWm[r][g] = 0.0f;
            }
        }
        // stage activations: 64 tokens x 8 q8_1 blocks
        for (int idx = tid; idx < MQ_T * 64; idx += 256) {
            const int t = idx >> 6, k = idx & 63;
            sX[t * MQ_LD + k] = t < ntk ? ((const int *)X[(int64_t)t * xs + kb * 8 + (k >> 3)].qs)[k & 7] : 0;
        }
        for (int idx = tid; idx < MQ_T * 8; idx += 256) {
            const int t = idx >> 3, sb = idx & 7;
            sXd[t][sb] = t < ntk ? __low2float(X[(int64_t)t * xs + kb * 8 + sb].ds) : 0.0f;
        }
        __syncthreads();
        for (int idx = tid; idx < MQ_T * 8; idx += 256) {  // exact sums of the quants (as vd_q4K's dot2)
            const int t = idx >> 3, sb = idx & 7;
            int sm = 0;
#pragma unroll
            for (int w = 0; w < 8; w++) sm = __dp4a(0x01010101, sX[t * MQ_LD + sb * 8 + w], sm);
            sXs[t][sb] = sm;
        }
        __syncthreads();
        // compute: rows tr + 16i, tokens tc + 16j
#pragma unroll 1
        for (int sb = 0; sb < 8; sb++) {
            int wv[4][8], xv[4][8];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int w = 0; w < 8; w++) wv[i][w] = sW[(tr + 16 * i) * MQ_LD + sb * 8 + w];
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int w = 0; w < 8; w++) xv[j][w] = sX[(tc + 16 * j) * MQ_LD + sb * 8 + w];
            if (q4) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float ws = sWs[tr + 16 * i][sb], wm = sWm[tr + 16 * i][sb];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int dot = 0;
#pragma unroll
                        for (int w = 0; w < 8; w++) dot = __dp4a(wv[i][w], xv[j][w], dot);
                        const float d8 = sXd[tc + 16 * j][sb];
                        acc[i][j] += d8 * (ws * (float)dot) - d8 * (wm * (float)sXs[tc + 16 * j][sb]);
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float s0 = sWs[tr + 16 * i][2 * sb], s1 = sWs[tr + 16 * i][2 * sb + 1];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int d0 = 0, d1 = 0;
#pragma unroll
                        for (int w = 0; w < 4; w++) d0 = __dp4a(wv[i][w], xv[j][w], d0);
#pragma unroll
                        for (int w = 4; w < 8; w++) d1 = __dp4a(wv[i][w], xv[j][w], d1);
                        acc[i][j] += sXd[tc + 16 * j][sb] * (s0 * (float)d0 + s1 * (float)d1);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int r = tr + 16 * i, t = tc + 16 * j;
            if (r < nr && t < ntk) J->y[(int64_t)(t0 + t) * J->y_stride + r0 + r] = acc[i][j];
        }
}
void mmq(const JobList *jl, int ntiles, cudaStream_t s) {
    if (ntiles > 0) k_mmq<<<ntiles, 256, 0, s>>>(jl);
}
int mmq_tiles(int nrows, int ntok) { return ((nrows + MQ_R - 1) / MQ_R) * ((ntok + MQ_T - 1) / MQ_T); }

// ---- big prefill: h[rows[r]] += w[r] * y[r] (one launch per expert sub-batch: a token occurs at most once, no conflicts) ----
__global__ void __launch_bounds__(256) k_scatter_add(float *__restrict__ h, const float *__restrict__ y, const int *__restrict__ rows,
                                                     const float *__restrict__ w, int n) {
    const int r = blockIdx.x;
    const float wr = w[r];
    float4 *hp = (float4 *)(h + (int64_t)rows[r] * n);
    const float4 *yp = (const float4 *)(y + (int64_t)r * n);
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
        float4 a = hp[i];
        const float4 b = yp[i];
        a.x += wr * b.x;
        a.y += wr * b.y;
        a.z += wr * b.z;
        a.w += wr * b.w;
        hp[i] = a;
    }
}
void scatter_add(float *h, const float *y, const int *rows, const float *w, int nrows, int n, cudaStream_t s) {
    if (nrows > 0) k_scatter_add<<<nrows, 256, 0, s>>>(h, y, rows, w, n);
}
__global__ void k_add_inplace(float *__restrict__ h, const float *__restrict__ x, int64_t n4) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 a = ((float4 *)h)[i];
    const float4 b = ((const float4 *)x)[i];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    ((float4 *)h)[i] = a;
}
void add_inplace(float *h, const float *x, size_t n, cudaStream_t s) {
    const int64_t n4 = (int64_t)(n / 4);
    if (n4 > 0) k_add_inplace<<<(unsigned)((n4 + 255) / 256), 256, 0, s>>>(h, x, n4);
}

void attn_split(float *qkv, uint16_t *kc, uint16_t *vc, void *outq, int n_head, int n_head_kv, int pos, const int *dpos,
                float theta_scale, float scale, float *part, int nsplit, cudaStream_t s, float *outf) {
    dim3 grid(n_head_kv, nsplit);
    k_attn_split<<<grid, 32 * (n_head / n_head_kv), 0, s>>>(qkv, (half *)kc, (half *)vc, n_head, n_head_kv, pos, dpos, theta_scale,
                                                           scale, part);
    k_attn_combine<<<n_head, 32, 0, s>>>(part, nsplit, pos, dpos, (dq81 *)outq, outf);
}

// ---- f32-activation matmul with exactly dequantized Q4_K / Q6_K weights ----------------------------------------------
// 8 lanes per 256-column super-block (lane j: 4 consecutive columns of each 32-column group), 4 super-blocks per warp step;
// a warp computes R rows x NT tokens, so each activation load is shared by R rows and each weight by NT tokens.
static __device__ __forceinline__ float byte_f(uint32_t q, int k) {  // exact float of byte k of q
    return __int_as_float(__byte_perm(q, 0x4B000000u, 0x7440u | k)) - 8388608.0f;
}

template <int NT, int R>
__global__ void __launch_bounds__(128) k_gemv_fx(const FxArgs a) {
    const int lane = threadIdx.x & 31, sb = lane >> 3, j = lane & 7;
    const int g0 = a.rows[0] / R, g1 = a.nm > 1 ? a.rows[1] / R : 0, g2 = a.nm > 2 ? a.rows[2] / R : 0;
    const int total = g0 + g1 + g2;
    for (int gi = blockIdx.x * 4 + (threadIdx.x >> 5); gi < total; gi += gridDim.x * 4) {
        int m = 0, gr = gi;
        if (gr >= g0) {
            gr -= g0;
            m = 1;
            if (gr >= g1) {
                gr -= g1;
                m = 2;
            }
        }
        const int row0 = gr * R;
        const int64_t rb = a.rb[m];
        const uint8_t *Wm = a.W[m] + (int64_t)row0 * rb;
        const bool q4 = a.type[m] == 12;
        for (int t0 = 0; t0 < a.ntok; t0 += NT) {
            const int ntv = min(NT, a.ntok - t0);
            float acc[R][NT];
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int t = 0; t < NT; t++) acc[r][t] = 0.0f;
            for (int kbx = sb; kbx < a.nblk; kbx += 4) {
                const float *xb = a.x + (int64_t)t0 * a.x_stride + kbx * 256 + 4 * j;
                if (q4) {
                    float dmx[R], dmy[R];
                    uint32_t S[R][2], M[R][2];
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        const dq4K *B = (const dq4K *)(Wm + r * rb) + kbx;
                        const float2 dm = __half22float2(B->dm);
                        dmx[r] = dm.x;
                        dmy[r] = dm.y;
                        const uint32_t *sc = (const uint32_t *)B->scales;
                        const uint32_t s0 = sc[0], s1 = sc[1], s2 = sc[2];
                        S[r][0] = s0 & 0x3F3F3F3Fu;
                        M[r][0] = s1 & 0x3F3F3F3Fu;
                        S[r][1] = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
                        M[r][1] = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
                    }
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        float w0[R][4], w1[R][4];
#pragma unroll
                        for (int r = 0; r < R; r++) {
                            const dq4K *B = (const dq4K *)(Wm + r * rb) + kbx;
                            const int kb = (g & 1) * 2;
                            const float d0 = dmx[r] * byte_f(S[r][g >> 1], kb), m0 = dmy[r] * byte_f(M[r][g >> 1], kb);
                            const float d1 = dmx[r] * byte_f(S[r][g >> 1], kb + 1), m1 = dmy[r] * byte_f(M[r][g >> 1], kb + 1);
                            const uint32_t q = ((const uint32_t *)(B->qs + 32 * g))[j];
                            const uint32_t lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                            for (int i = 0; i < 4; i++) {
                                w0[r][i] = fmaf(d0, byte_f(lo, i), -m0);
                                w1[r][i] = fmaf(d1, byte_f(hi, i), -m1);
                            }
                        }
#pragma unroll
                        for (int t = 0; t < NT; t++) {
                            const float *xp = xb + (int64_t)(t < ntv ? t : 0) * a.x_stride + 64 * g;
                            const float4 xa = *(const float4 *)xp, xc = *(const float4 *)(xp + 32);
#pragma unroll
                            for (int r = 0; r < R; r++)
                                acc[r][t] += w0[r][0] * xa.x + w0[r][1] * xa.y + w0[r][2] * xa.z + w0[r][3] * xa.w + w1[r][0] * xc.x +
                                             w1[r][1] * xc.y + w1[r][2] * xc.z + w1[r][3] * xc.w;
                        }
                    }
                } else {
                    const int is = j >> 2;
#pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        uint32_t qa[R], qb[R], qc[R];
                        float dd[R];
#pragma unroll
                        for (int r = 0; r < R; r++) {
                            const dq6K *B = (const dq6K *)(Wm + r * rb + kbx * 210);
                            qa[r] = get_int_b2(B->ql, 16 * hh + j);
                            qb[r] = get_int_b2(B->ql, 16 * hh + 8 + j);
                            qc[r] = get_int_b2(B->qh, 8 * hh + j);
                            dd[r] = __half2float(B->d);
                        }
#pragma unroll
                        for (int cq = 0; cq < 4; cq++) {
                            float w[R][4];
#pragma unroll
                            for (int r = 0; r < R; r++) {
                                const dq6K *B = (const dq6K *)(Wm + r * rb + kbx * 210);
                                uint32_t q;
                                if (cq == 0) q = (qa[r] & 0x0F0F0F0Fu) | ((qc[r] << 4) & 0x30303030u);
                                else if (cq == 1) q = (qb[r] & 0x0F0F0F0Fu) | ((qc[r] << 2) & 0x30303030u);
                                else if (cq == 2) q = ((qa[r] >> 4) & 0x0F0F0F0Fu) | (qc[r] & 0x30303030u);
                                else q = ((qb[r] >> 4) & 0x0F0F0F0Fu) | ((qc[r] >> 2) & 0x30303030u);
                                const float ds = dd[r] * (float)B->scales[8 * hh + is + 2 * cq];
#pragma unroll
                                for (int i = 0; i < 4; i++) w[r][i] = ds * (byte_f(q, i) - 32.0f);
                            }
#pragma unroll
                            for (int t = 0; t < NT; t++) {
                                const float4 xa = *(const float4 *)(xb + (int64_t)(t < ntv ? t : 0) * a.x_stride + 128 * hh + 32 * cq);
#pragma unroll
                                for (int r = 0; r < R; r++) acc[r][t] += w[r][0] * xa.x + w[r][1] * xa.y + w[r][2] * xa.z + w[r][3] * xa.w;
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    const float v = warp_sum(acc[r][t]);
                    if (lane == 0 && t < ntv) a.y[m][(int64_t)(t0 + t) * a.y_stride + row0 + r] = v;
                }
        }
    }
}

// ---- FXMM: tiled f32 matmul with exactly dequantized Q4_K / Q6_K weights, for prefill batches (same dequantized weights and
// f32 activations as k_gemv_fx, f32 accumulation in a different order). Block = 64 rows x 64 tokens of one matrix; per
// 64-column chunk the weights are dequantized into shared memory (k-major) beside the transposed activations; each thread
// accumulates 4 rows x 4 tokens. Rows of each matrix: multiple of 64.
#define FX_LD 68
__global__ void __launch_bounds__(256) k_fxmm(const FxArgs a) {
    __shared__ __align__(16) float sW[64 * FX_LD];  // [col][row]
    __shared__ __align__(16) float sX[64 * FX_LD];  // [col][token]
    const int tid = threadIdx.x;
    const int ntt = (a.ntok + 63) / 64;
    int rt = blockIdx.x / ntt;
    const int t0 = (blockIdx.x % ntt) * 64;
    int m = 0;
    const int g0 = a.rows[0] / 64, g1 = a.nm > 1 ? a.rows[1] / 64 : 0;
    if (rt >= g0) {
        rt -= g0;
        m = 1;
        if (rt >= g1) {
            rt -= g1;
            m = 2;
        }
    }
    const int r0 = rt * 64;
    const int64_t rb = a.rb[m];
    const bool q4 = a.type[m] == 12;
    const int ntk = min(64, a.ntok - t0);
    const int ty = tid >> 4, tx = tid & 15;  // compute: rows 4ty.., tokens 4tx..
    const int dr = tid >> 2, dp = tid & 3;   // dequantization: row dr, quarter dp of the chunk
    const uint8_t *Wr = a.W[m] + (int64_t)(r0 + dr) * rb;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int kb = 0; kb < a.nblk; kb++) {
#pragma unroll 1
        for (int g = 0; g < 4; g++) {
            __syncthreads();
            if (q4) {
                const dq4K *B = (const dq4K *)Wr + kb;
                const float2 dm = __half22float2(B->dm);
                const uint32_t *sc = (const uint32_t *)B->scales;
                const uint32_t s0 = sc[0], s1 = sc[1], s2 = sc[2];
                const uint32_t S = (g < 2) ? (s0 & 0x3F3F3F3Fu) : ((s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u));
                const uint32_t M = (g < 2) ? (s1 & 0x3F3F3F3Fu) : (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u));
                const int kq = (g & 1) * 2;
                const float d0 = dm.x * byte_f(S, kq), m0 = dm.y * byte_f(M, kq);
                const float d1 = dm.x * byte_f(S, kq + 1), m1 = dm.y * byte_f(M, kq + 1);
                const uint2 q = *(const uint2 *)(B->qs + 32 * g + 8 * dp);
                const uint32_t lo0 = q.x & 0x0F0F0F0Fu, hi0 = (q.x >> 4) & 0x0F0F0F0Fu;
                const uint32_t lo1 = q.y & 0x0F0F0F0Fu, hi1 = (q.y >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    sW[(8 * dp + i) * FX_LD + dr] = fmaf(d0, byte_f(lo0, i), -m0);
                    sW[(8 * dp + 4 + i) * FX_LD + dr] = fmaf(d0, byte_f(lo1, i), -m0);
                    sW[(32 + 8 * dp + i) * FX_LD + dr] = fmaf(d1, byte_f(hi0, i), -m1);
                    sW[(32 + 8 * dp + 4 + i) * FX_LD + dr] = fmaf(d1, byte_f(hi1, i), -m1);
                }
            } else {
                const dq6K *B = (const dq6K *)(Wr + (int64_t)kb * 210);
                const int hh = g >> 1, cq = 2 * (g & 1) + (dp >> 1), l0 = 16 * (dp & 1);
                const float ds = __half2float(B->d) * (float)B->scales[8 * hh + (dp & 1) + 2 * cq];
#pragma unroll
                for (int w4 = 0; w4 < 4; w4++) {
                    const uint32_t ql = (uint32_t)get_int_b2(B->ql, (64 * hh + 32 * (cq & 1) + l0 + 4 * w4) / 4);
                    const uint32_t qh = (uint32_t)get_int_b2(B->qh, (32 * hh + l0 + 4 * w4) / 4);
                    const uint32_t q = ((ql >> (4 * (cq >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * cq)) & 0x03030303u) << 4);
#pragma unroll
                    for (int i = 0; i < 4; i++) sW[(32 * (dp >> 1) + l0 + 4 * w4 + i) * FX_LD + dr] = ds * (byte_f(q, i) - 32.0f);
                }
            }
            for (int idx = tid; idx < 64 * 16; idx += 256) {
                const int t = idx & 63, c4 = idx >> 6;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (t < ntk) v = *(const float4 *)(a.x + (int64_t)(t0 + t) * a.x_stride + kb * 256 + 64 * g + 4 * c4);
                sX[(4 * c4 + 0) * FX_LD + t] = v.x;
                sX[(4 * c4 + 1) * FX_LD + t] = v.y;
                sX[(4 * c4 + 2) * FX_LD + t] = v.z;
                sX[(4 * c4 + 3) * FX_LD + t] = v.w;
            }
            __syncthreads();
#pragma unroll 8
            for (int k = 0; k < 64; k++) {
                const float4 w = *(const float4 *)(sW + k * FX_LD + 4 * ty);
                const float4 x = *(const float4 *)(sX + k * FX_LD + 4 * tx);
                acc[0][0] += w.x * x.x, acc[0][1] += w.x * x.y, acc[0][2] += w.x * x.z, acc[0][3] += w.x * x.w;
                acc[1][0] += w.y * x.x, acc[1][1] += w.y * x.y, acc[1][2] += w.y * x.z, acc[1][3] += w.y * x.w;
                acc[2][0] += w.z * x.x, acc[2][1] += w.z * x.y, acc[2][2] += w.z * x.z, acc[2][3] += w.z * x.w;
                acc[3][0] += w.w * x.x, acc[3][1] += w.w * x.y, acc[3][2] += w.w * x.z, acc[3][3] += w.w * x.w;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int t = 4 * tx + j;
            if (t < ntk) a.y[m][(int64_t)(t0 + t) * a.y_stride + r0 + 4 * ty + i] = acc[i][j];
        }
}
// FXMM2: 128 rows x 64 tokens per block, 32-column chunks (one Q4_K / Q6_K sub-block), 8 rows x 4 tokens per thread.
// Same dequantized weights as k_gemv_fx / k_fxmm. Rows of each matrix: multiple of 128. Blocks are ordered token tile
// major (row tile fastest), so the 64 tokens' activations of one token tile are reused from L2 by all row tiles and the
// matrix (24 MB for QKV) stays in L2 across token tiles; the row-tile-major order re-reads all activations (132 MB at
// 8K tokens) once per row tile.
#define FX2_LW 132
#define FX2_LX 68
__global__ void __launch_bounds__(256) k_fxmm2(const FxArgs a) {
    __shared__ __align__(16) float sW[32 * FX2_LW];  // [col][row]
    __shared__ __align__(16) float sX[32 * FX2_LX];  // [col][token]
    const int tid = threadIdx.x;
    const int g0 = a.rows[0] / 128, g1 = a.nm > 1 ? a.rows[1] / 128 : 0, g2 = a.nm > 2 ? a.rows[2] / 128 : 0;
    const int nrt = g0 + g1 + g2;
    int rt = blockIdx.x % nrt;
    const int t0 = (blockIdx.x / nrt) * 64;
    int m = 0;
    if (rt >= g0) {
        rt -= g0;
        m = 1;
        if (rt >= g1) {
            rt -= g1;
            m = 2;
        }
    }
    const int r0 = rt * 128;
    const int64_t rb = a.rb[m];
    const bool q4 = a.type[m] == 12;
    const int ntk = min(64, a.ntok - t0);
    const int ty = tid >> 4, tx = tid & 15;    // compute: rows 8ty.., tokens 4tx..
    const int dr = tid & 127, dh = tid >> 7;  // dequantization: row dr, columns 16dh..16dh+15 of the sub-block
    const uint8_t *Wr = a.W[m] + (int64_t)(r0 + dr) * rb;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int kb = 0; kb < a.nblk; kb++) {
        float dq = 0.0f, dmn = 0.0f;
        uint32_t sc0 = 0, sc1 = 0, sc2 = 0;
        if (q4) {
            const dq4K *B = (const dq4K *)Wr + kb;
            const float2 dm = __half22float2(B->dm);
            dq = dm.x;
            dmn = dm.y;
            const uint32_t *scp = (const uint32_t *)B->scales;
            sc0 = scp[0], sc1 = scp[1], sc2 = scp[2];
        }
#pragma unroll 1
        for (int sb = 0; sb < 8; sb++) {
            __syncthreads();
            if (q4) {
                const dq4K *B = (const dq4K *)Wr + kb;
                const uint32_t S = sb < 4 ? (sc0 & 0x3F3F3F3Fu) : ((sc2 & 0x0F0F0F0Fu) | ((sc0 >> 2) & 0x30303030u));
                const uint32_t M = sb < 4 ? (sc1 & 0x3F3F3F3Fu) : (((sc2 >> 4) & 0x0F0F0F0Fu) | ((sc1 >> 2) & 0x30303030u));
                const float d0 = dq * byte_f(S, sb & 3), m0 = dmn * byte_f(M, sb & 3);
                const uint4 q = *(const uint4 *)(B->qs + 32 * (sb >> 1) + 16 * dh);
                const int sh = 4 * (sb & 1);
                const uint32_t w[4] = {(q.x >> sh) & 0x0F0F0F0Fu, (q.y >> sh) & 0x0F0F0F0Fu, (q.z >> sh) & 0x0F0F0F0Fu, (q.w >> sh) & 0x0F0F0F0Fu};
#pragma unroll
                for (int u = 0; u < 4; u++)
#pragma unroll
                    for (int i = 0; i < 4; i++) sW[(16 * dh + 4 * u + i) * FX2_LW + dr] = fmaf(d0, byte_f(w[u], i), -m0);
            } else {
                const dq6K *B = (const dq6K *)(Wr + (int64_t)kb * 210);
                const int hh = sb >> 2, j = sb & 3, l0 = 16 * dh;
                const float ds = __half2float(B->d) * (float)B->scales[8 * hh + dh + 2 * j];
#pragma unroll
                for (int w4 = 0; w4 < 4; w4++) {
                    const uint32_t ql = (uint32_t)get_int_b2(B->ql, (64 * hh + 32 * (j & 1) + l0 + 4 * w4) / 4);
                    const uint32_t qh = (uint32_t)get_int_b2(B->qh, (32 * hh + l0 + 4 * w4) / 4);
                    const uint32_t q = ((ql >> (4 * (j >> 1))) & 0x0F0F0F0Fu) | (((qh >> (2 * j)) & 0x03030303u) << 4);
#pragma unroll
                    for (int i = 0; i < 4; i++) sW[(l0 + 4 * w4 + i) * FX2_LW + dr] = ds * (byte_f(q, i) - 32.0f);
                }
            }
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                const int t = idx & 63, c4 = idx >> 6;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (t < ntk) v = *(const float4 *)(a.x + (int64_t)(t0 + t) * a.x_stride + kb * 256 + 32 * sb + 4 * c4);
                sX[(4 * c4 + 0) * FX2_LX + t] = v.x;
                sX[(4 * c4 + 1) * FX2_LX + t] = v.y;
                sX[(4 * c4 + 2) * FX2_LX + t] = v.z;
                sX[(4 * c4 + 3) * FX2_LX + t] = v.w;
            }
            __syncthreads();
#pragma unroll 8
            for (int k = 0; k < 32; k++) {
                const float4 wa = *(const float4 *)(sW + k * FX2_LW + 8 * ty), wb = *(const float4 *)(sW + k * FX2_LW + 8 * ty + 4);
                const float4 x = *(const float4 *)(sX + k * FX2_LX + 4 * tx);
                const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    acc[i][0] += wv[i] * x.x;
                    acc[i][1] += wv[i] * x.y;
                    acc[i][2] += wv[i] * x.z;
                    acc[i][3] += wv[i] * x.w;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int t = 4 * tx + j;
            if (t < ntk) a.y[m][(int64_t)(t0 + t) * a.y_stride + r0 + 8 * ty + i] = acc[i][j];
        }
}
static int g_fx_mm = 2;  // batches of >= 16 tokens: 0 8-token k_gemv_fx passes, 1 k_fxmm (64 x 64), 2 k_fxmm2 (128 x 64)
void gemv_fx_set_mm(int mode) { g_fx_mm = mode; }

static int g_fx_r = 1;
void gemv_fx_set_rows(int r) { g_fx_r = r; }
void gemv_fx(const FxArgs &a, cudaStream_t s) {
    int rows = 0;
    for (int m = 0; m < a.nm; m++) rows += a.rows[m];
    if (a.ntok <= 1) {
        int g = g_nsm * 24;
        const int need = (rows / g_fx_r + 3) / 4;
        if (need < g) g = need;
        if (g_fx_r == 4) k_gemv_fx<1, 4><<<g, 128, 0, s>>>(a);
        else if (g_fx_r == 2) k_gemv_fx<1, 2><<<g, 128, 0, s>>>(a);
        else k_gemv_fx<1, 1><<<g, 128, 0, s>>>(a);
    } else if (g_fx_mm == 2 && a.ntok >= 16) {
        k_fxmm2<<<(rows / 128) * ((a.ntok + 63) / 64), 256, 0, s>>>(a);
    } else if (g_fx_mm == 1 && a.ntok >= 16) {
        k_fxmm<<<(rows / 64) * ((a.ntok + 63) / 64), 256, 0, s>>>(a);
    } else {
        int g = g_nsm * 8;
        const int need = (rows / 4 + 3) / 4;
        if (need < g) g = need;
        k_gemv_fx<8, 4><<<g, 128, 0, s>>>(a);
    }
}

__global__ void k_l2_prefetch(const char *p, size_t nlines) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nlines; i += (size_t)gridDim.x * blockDim.x)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + i * 128));
}
void l2_prefetch(const void *p, size_t bytes, cudaStream_t s) {
    const size_t nl = (bytes + 127) / 128;
    k_l2_prefetch<<<g_nsm * 4, 256, 0, s>>>((const char *)p, nl);
}

__global__ void k_set_state(int *st, int pos, int seqbase) {
    st[0] = pos;
    st[1] = seqbase;
}
void set_state(int *st, int pos, int seqbase, cudaStream_t s) { k_set_state<<<1, 1, 0, s>>>(st, pos, seqbase); }

// one warp per row: lanes 0-15 take super-block kbx, lanes 16-31 kbx+1 (ggml's 16 slices per super-block each)
__global__ void __launch_bounds__(128) k_mmvq_w(const JobList *__restrict__ jl) {
    const int lane = threadIdx.x & 31;
    const int nj = jl->n, total = jl->total;
    const MatJob *jobs = jl->jobs;
    const int nw = gridDim.x * 4;
    const int kqs = 2 * (lane & 15), kb0 = lane >> 4;
    for (int r = blockIdx.x * 4 + (threadIdx.x >> 5); r < total; r += nw) {
        int lo = 0, hi = nj - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (jobs[mid].row0 <= r) lo = mid;
            else hi = mid - 1;
        }
        const MatJob *J = &jobs[lo];
        const uint8_t *W = J->W;
        if (W == nullptr) continue;
        const int row = r - J->row0;
        const int nblk = J->nblk;
        const dq81 *x = (const dq81 *)J->x;
        float tmp = 0.0f;
        if (J->type == 12) {
            const dq4K *b = (const dq4K *)(W + (int64_t)row * J->row_bytes);
            for (int kbx = kb0; kbx < nblk; kbx += 2) tmp += vd_q4K(b + kbx, x + kbx * 8, kqs);
        } else {
            const dq6K *b = (const dq6K *)(W + (int64_t)row * J->row_bytes);
            for (int kbx = kb0; kbx < nblk; kbx += 2) tmp += vd_q6K(b + kbx, x + kbx * 8, kqs);
        }
        tmp = warp_sum(tmp);
        if (lane == 0) J->y[row] = tmp;
    }
}
// compile-time row length (NB super-blocks): the whole row's loads are issued at once (latency-bound otherwise)
template <int NB>
__global__ void __launch_bounds__(128) k_mmvq_wn(const JobList *__restrict__ jl) {
    const int lane = threadIdx.x & 31;
    const int nj = jl->n, total = jl->total;
    const MatJob *jobs = jl->jobs;
    const int nw = gridDim.x * 4;
    const int kqs = 2 * (lane & 15), kb0 = lane >> 4;
    for (int r = blockIdx.x * 4 + (threadIdx.x >> 5); r < total; r += nw) {
        int lo = 0, hi = nj - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (jobs[mid].row0 <= r) lo = mid;
            else hi = mid - 1;
        }
        const MatJob *J = &jobs[lo];
        const uint8_t *W = J->W;
        if (W == nullptr) continue;
        const int row = r - J->row0;
        const dq81 *x = (const dq81 *)J->x;
        float tmp = 0.0f;
        if (J->type == 12) {
            const dq4K *b = (const dq4K *)(W + (int64_t)row * J->row_bytes);
#pragma unroll
            for (int i = 0; i < (NB + 1) / 2; i++) {
                const int kbx = kb0 + 2 * i;
                if (kbx < NB) tmp += vd_q4K(b + kbx, x + kbx * 8, kqs);
            }
        } else {
            const dq6K *b = (const dq6K *)(W + (int64_t)row * J->row_bytes);
#pragma unroll
            for (int i = 0; i < (NB + 1) / 2; i++) {
                const int kbx = kb0 + 2 * i;
                if (kbx < NB) tmp += vd_q6K(b + kbx, x + kbx * 8, kqs);
            }
        }
        tmp = warp_sum(tmp);
        if (lane == 0) J->y[row] = tmp;
    }
}

void mmvq_w(const JobList *jl, int max_rows, cudaStream_t s) { mmvq_wn(jl, max_rows, 0, s); }

void mmvq_wn(const JobList *jl, int max_rows, int nblk, cudaStream_t s) {
    int g = g_nsm * 24;
    const int need = (max_rows + 3) / 4;
    if (need < g) g = need;
    if (g < 1) g = 1;
    switch (nblk) {
        case 16: k_mmvq_wn<16><<<g, 128, 0, s>>>(jl); break;
        case 32: k_mmvq_wn<32><<<g, 128, 0, s>>>(jl); break;
        case 5: k_mmvq_wn<5><<<g, 128, 0, s>>>(jl); break;
        default: k_mmvq_w<<<g, 128, 0, s>>>(jl); break;
    }
}
void gemv_f32_2(const float *W0, const float *x0, float *y0, const float *W1, const float *x1, float *y1, int nrows, int ncols,
                cudaStream_t s) {
    k_gemv_f32_2<<<dim3(nrows, W1 ? 2 : 1), 256, 0, s>>>(W0, x0, y0, W1, x1, y1, ncols);
}
void rope_store(float *qkv, uint16_t *kc, uint16_t *vc, int n_head, int n_head_kv, int head_dim, int pos0, int ntok, int qkv_stride,
                float theta_scale, cudaStream_t s) {
    dim3 grid(ntok, n_head + n_head_kv);
    k_rope_store<<<grid, head_dim / 2, 0, s>>>(qkv, (half *)kc, (half *)vc, n_head, n_head_kv, head_dim, pos0, qkv_stride, theta_scale);
}

void attention(const float *qkv, const uint16_t *kc, const uint16_t *vc, float *out, int n_head, int n_head_kv, int head_dim, int pos0,
               int ntok, int qkv_stride, float scale, cudaStream_t s) {
    dim3 grid(n_head_kv, ntok);
    const int G = n_head / n_head_kv;
    k_attention<<<grid, 32 * G, 0, s>>>(qkv, (const half *)kc, (const half *)vc, out, n_head, n_head_kv, pos0, qkv_stride, scale);
}

void attention_mma(const float *qkv, const uint16_t *kc, const uint16_t *vc, float *out, int n_head, int n_head_kv, int pos0, int ntok,
                   int qkv_stride, float scale, bool qsplit, cudaStream_t s) {
    dim3 grid(n_head_kv, (ntok + 7) / 8);
    if (qsplit) k_attn_mma<true><<<grid, 128, 0, s>>>(qkv, (const half *)kc, (const half *)vc, out, n_head, n_head_kv, pos0, ntok, qkv_stride, scale);
    else k_attn_mma<false><<<grid, 128, 0, s>>>(qkv, (const half *)kc, (const half *)vc, out, n_head, n_head_kv, pos0, ntok, qkv_stride, scale);
}

void attention_tile(const float *qkv, const uint16_t *kc, const uint16_t *vc, float *out, int n_head, int n_head_kv, int pos0, int ntok,
                    int qkv_stride, float scale, cudaStream_t s) {
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(k_attn_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, AT_SMEM);
        init = true;
    }
    dim3 grid(n_head_kv, (ntok + AT_TT - 1) / AT_TT);
    k_attn_tile<<<grid, 256, AT_SMEM, s>>>(qkv, (const half *)kc, (const half *)vc, out, n_head, n_head_kv, pos0, ntok, qkv_stride, scale);
}

void router_topk(const float *logits, const float *bias, int *ids, float *w, int n_expert, int k, int ntok, cudaStream_t s) {
    k_router_topk<<<ntok, 128, 0, s>>>(logits, bias, ids, w, k);
}

void route_decode(const RouteArgs &a, void *host_xq, cudaStream_t s) {
    k_route_decode<<<1, 128, 0, s>>>(a, (dq81 *)host_xq);
}

void swiglu_q8(const float *gu, void *hq, int n_ff, int nrows, const RouteOut *route, cudaStream_t s) {
    const int nb = n_ff / 32;
    dim3 grid((nb + 7) / 8, nrows);
    k_swiglu_q8<<<grid, 256, 0, s>>>(gu, (dq81 *)hq, n_ff, route);
}

void moe_combine(float *h, const float *ys, const float *yh, const RouteOut *route, int n, cudaStream_t s) {
    k_moe_combine<<<(n + 255) / 256, 256, 0, s>>>(h, ys, yh, route, n);
}

void moe_combine_batch(float *h, const float *y, const int *map, const float *w, const float *sh, int n, int k, int ntok, cudaStream_t s) {
    dim3 grid((n + 255) / 256, ntok);
    k_moe_combine_batch<<<grid, 256, 0, s>>>(h, y, map, w, sh, n, k);
}

// keeps one warp busy for `cycles` SM clocks (DVFS keep-alive on a low-priority stream)
__global__ void k_spin(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}
void spin(long long cycles, cudaStream_t s) { k_spin<<<1, 32, 0, s>>>(cycles); }

__global__ void k_set_int(int *p, int v) { *p = v; }
void set_int(int *p, int v, cudaStream_t s) { k_set_int<<<1, 1, 0, s>>>(p, v); }

void argmax(const float *x, int n, int *out_mapped, cudaStream_t s) { k_argmax<<<1, 1024, 0, s>>>(x, n, out_mapped); }

void gather_q8(const void *src, void *dst, const int *rows, int nrows, int nb, cudaStream_t s) {
    dim3 grid((nb + 127) / 128, nrows);
    k_gather_q8<<<grid, 128, 0, s>>>((const dq81 *)src, (dq81 *)dst, rows, nb);
}

void set_num_sms(int n) { g_nsm = n; }

}  // namespace gpu

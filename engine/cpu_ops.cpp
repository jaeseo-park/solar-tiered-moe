// cpu_ops.cpp - AVX2 / AVX-VNNI Q4_K, Q6_K x Q8_1 GEMV + spin thread pool
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#include <immintrin.h>
#include <malloc.h>
#include <algorithm>
#include "cpu_ops.h"

#pragma comment(lib, "Synchronization.lib")

static bool detect_vnni() {
    int r[4];
    __cpuidex(r, 7, 1);
    return (r[0] >> 4) & 1;
}
static const bool g_vnni = detect_vnni();
bool cpu_has_vnni() { return g_vnni; }

void Q8Act::alloc(int n_) {
    n = n_;
    qs = (int8_t *)_aligned_malloc(n + 64, 64);
    d = (float *)_aligned_malloc((n / 32) * 4 + 64, 64);
    dsum = (float *)_aligned_malloc((n / 32) * 4 + 64, 64);
    lsum = (int32_t *)_aligned_malloc((n / 4) * 4 + 64, 64);
}
void Q8Act::release() {
    _aligned_free(qs);
    _aligned_free(d);
    _aligned_free(dsum);
    _aligned_free(lsum);
    qs = nullptr;
    d = dsum = nullptr;
    lsum = nullptr;
    n = 0;
}

static inline void finish_block(Q8Act &a, int b, const int8_t *q, float dh) {
    int sum = 0;
    for (int k = 0; k < 8; k++) {
        const int s4 = q[4 * k] + q[4 * k + 1] + q[4 * k + 2] + q[4 * k + 3];
        a.lsum[b * 8 + k] = 32 * s4;
        sum += s4;
    }
    a.d[b] = dh;
    a.dsum[b] = dh * (float)sum;
}

static inline void quant32(const float *xb, Q8Act &a, int b) {
    float amax = 0.f;
    for (int i = 0; i < 32; i++) amax = std::max(amax, fabsf(xb[i]));
    const float d = amax / 127.0f;
    int8_t *q = a.qs + 32 * b;
    for (int i = 0; i < 32; i++) q[i] = amax == 0.0f ? 0 : (int8_t)roundf(xb[i] / d);
    finish_block(a, b, q, sx_h2f(sx_f2h(d)));
}

void cpu_quantize_q8_1(const float *x, Q8Act &a) {
    for (int b = 0; b < a.n / 32; b++) quant32(x + 32 * b, a, b);
}

void cpu_load_q8_1(const block_q8_1 *blocks, int n, Q8Act &a) {
    for (int b = 0; b < n / 32; b++) {
        memcpy(a.qs + 32 * b, blocks[b].qs, 32);
        finish_block(a, b, a.qs + 32 * b, sx_h2f(blocks[b].d));
    }
}

void cpu_swiglu_q8(const float *gu, int n, Q8Act &a) {
    alignas(32) float h[32];
    for (int b = 0; b < n / 32; b++) {
        for (int i = 0; i < 32; i++) {
            const float g = gu[32 * b + i], u = gu[n + 32 * b + i];
            h[i] = (g / (1.0f + expf(-g))) * u;
        }
        quant32(h, a, b);
    }
}

static inline float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

template <bool VNNI>
static inline __m256i dot_u8s8(__m256i u, __m256i s) {
    if constexpr (VNNI) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
    } else {
        return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
    }
}

static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;

template <bool VNNI>
static void gemv_q4k_impl(const uint8_t *W, size_t row_bytes, int r0, int r1, const Q8Act *const *acts, int nact, float *y, int y_stride) {
    const int nb = acts[0]->n / 256;  // <= 16
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    alignas(32) float scf[16 * 8], mnf[16 * 8];
    for (int r = r0; r < r1; r++) {
        const block_q4_K *x = (const block_q4_K *)(W + (size_t)r * row_bytes);
        for (int i = 0; i < nb; i++) {
            uint32_t utmp[4];
            memcpy(utmp, x[i].scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;
            const __m256 sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, (int)utmp[1], (int)utmp[0])));
            const __m256 mn = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi32(0, 0, (int)utmp[3], (int)utmp[2])));
            _mm256_store_ps(scf + 8 * i, _mm256_mul_ps(_mm256_set1_ps(sx_h2f(x[i].d)), sc));
            _mm256_store_ps(mnf + 8 * i, _mm256_mul_ps(_mm256_set1_ps(sx_h2f(x[i].dmin)), mn));
        }
        for (int t = 0; t < nact; t++) {
            const Q8Act &a = *acts[t];
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), accm = _mm256_setzero_ps();
            for (int i = 0; i < nb; i++) {
                const __m256 S = _mm256_mul_ps(_mm256_load_ps(scf + 8 * i), _mm256_loadu_ps(a.d + i * 8));
                accm = _mm256_fmadd_ps(_mm256_load_ps(mnf + 8 * i), _mm256_loadu_ps(a.dsum + i * 8), accm);
                const uint8_t *qs = x[i].qs;
                const int8_t *q8 = a.qs + i * 256;
                for (int j = 0; j < 4; j++) {
                    const __m256i q4 = _mm256_loadu_si256((const __m256i *)(qs + 32 * j));
                    const __m256i lo = _mm256_and_si256(q4, m4);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q4, 4), m4);
                    const __m256i p0 = dot_u8s8<VNNI>(lo, _mm256_loadu_si256((const __m256i *)(q8 + 64 * j)));
                    const __m256i p1 = dot_u8s8<VNNI>(hi, _mm256_loadu_si256((const __m256i *)(q8 + 64 * j + 32)));
                    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_permutevar8x32_ps(S, _mm256_set1_epi32(2 * j)), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_permutevar8x32_ps(S, _mm256_set1_epi32(2 * j + 1)), acc1);
                }
            }
            y[(size_t)t * y_stride + r] = hsum8(_mm256_add_ps(acc0, acc1)) - hsum8(accm);
        }
    }
}

template <bool VNNI>
static void gemv_q6k_impl(const uint8_t *W, size_t row_bytes, int r0, int r1, const Q8Act *const *acts, int nact, float *y, int y_stride) {
    const int nb = acts[0]->n / 256;  // <= 16
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2a = _mm256_set1_epi8(0x03), m2b = _mm256_set1_epi8(0x0C), m2c = _mm256_set1_epi8(0x30), m2d = _mm256_set1_epi8((char)0xC0);
    const __m256i pidx[4] = {_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1), _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3),
                             _mm256_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5), _mm256_setr_epi32(6, 6, 6, 6, 7, 7, 7, 7)};
    alignas(32) float scf[16 * 16];
    for (int r = r0; r < r1; r++) {
        const block_q6_K *x = (const block_q6_K *)(W + (size_t)r * row_bytes);
        for (int i = 0; i < nb; i++) {
            const __m128i sc16 = _mm_loadu_si128((const __m128i *)x[i].scales);
            const __m256 dv = _mm256_set1_ps(sx_h2f(x[i].d));
            _mm256_store_ps(scf + 16 * i, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc16))));
            _mm256_store_ps(scf + 16 * i + 8, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc16, 8)))));
        }
        for (int t = 0; t < nact; t++) {
            const Q8Act &a = *acts[t];
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            for (int i = 0; i < nb; i++) {
                const uint8_t *ql = x[i].ql, *qh = x[i].qh;
                for (int h = 0; h < 2; h++) {
                    const __m256i b1 = _mm256_loadu_si256((const __m256i *)(ql + 64 * h));
                    const __m256i b2 = _mm256_loadu_si256((const __m256i *)(ql + 64 * h + 32));
                    const __m256i bh = _mm256_loadu_si256((const __m256i *)(qh + 32 * h));
                    __m256i v[4];
                    v[0] = _mm256_or_si256(_mm256_and_si256(b1, m4), _mm256_slli_epi16(_mm256_and_si256(bh, m2a), 4));
                    v[1] = _mm256_or_si256(_mm256_and_si256(b2, m4), _mm256_slli_epi16(_mm256_and_si256(bh, m2b), 2));
                    v[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b1, 4), m4), _mm256_and_si256(bh, m2c));
                    v[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), _mm256_srli_epi16(_mm256_and_si256(bh, m2d), 2));
                    const __m256 scv = _mm256_load_ps(scf + 16 * i + 8 * h);
                    for (int k = 0; k < 4; k++) {
                        const int ib = i * 8 + 4 * h + k;
                        __m256i p = dot_u8s8<VNNI>(v[k], _mm256_loadu_si256((const __m256i *)(a.qs + 32 * ib)));
                        p = _mm256_sub_epi32(p, _mm256_loadu_si256((const __m256i *)(a.lsum + 8 * ib)));
                        const __m256 s = _mm256_mul_ps(_mm256_permutevar8x32_ps(scv, pidx[k]), _mm256_set1_ps(a.d[ib]));
                        if (k & 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc1);
                        else acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, acc0);
                    }
                }
            }
            y[(size_t)t * y_stride + r] = hsum8(_mm256_add_ps(acc0, acc1));
        }
    }
}

void cpu_gemv_q4k(const uint8_t *W, size_t row_bytes, int r0, int r1, const Q8Act *const *acts, int nact, float *y, int y_stride) {
    if (g_vnni) gemv_q4k_impl<true>(W, row_bytes, r0, r1, acts, nact, y, y_stride);
    else gemv_q4k_impl<false>(W, row_bytes, r0, r1, acts, nact, y, y_stride);
}
void cpu_gemv_q6k(const uint8_t *W, size_t row_bytes, int r0, int r1, const Q8Act *const *acts, int nact, float *y, int y_stride) {
    if (g_vnni) gemv_q6k_impl<true>(W, row_bytes, r0, r1, acts, nact, y, y_stride);
    else gemv_q6k_impl<false>(W, row_bytes, r0, r1, acts, nact, y, y_stride);
}

void cpu_dequant_q4k_row(const uint8_t *row, int n, float *out) {
    const block_q4_K *x = (const block_q4_K *)row;
    for (int i = 0; i < n / 256; i++) {
        const float d = sx_h2f(x[i].d), dmin = sx_h2f(x[i].dmin);
        uint32_t utmp[4];
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const uint8_t *sc = (const uint8_t *)&utmp[0], *mn = (const uint8_t *)&utmp[2];
        const uint8_t *q = x[i].qs;
        float *o = out + 256 * i;
        for (int j = 0; j < 4; j++) {
            const float d1 = d * sc[2 * j], m1 = dmin * mn[2 * j];
            const float d2 = d * sc[2 * j + 1], m2 = dmin * mn[2 * j + 1];
            for (int l = 0; l < 32; l++) o[64 * j + l] = d1 * (q[32 * j + l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) o[64 * j + 32 + l] = d2 * (q[32 * j + l] >> 4) - m2;
        }
    }
}

// ------------------------------------------------------------------------------------------------
SpinPool::SpinPool(int n_threads, const std::vector<int> &lps, double spin_us) : n_(n_threads), spin_s_(spin_us * 1e-6) {
    for (int t = 1; t < n_; t++) {
        int lp = t < (int)lps.size() ? lps[t] : -1;
        th_.emplace_back([this, t, lp] { worker(t, lp); });
    }
}
SpinPool::~SpinPool() {
    stop_ = true;
    gen_.fetch_add(1);
    WakeByAddressAll(&gen_);
    for (auto &t : th_) t.join();
}
void SpinPool::worker(int tid, int lp) {
    if (lp >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << lp);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    uint64_t seen = 0;
    for (;;) {
        uint64_t g = gen_.load(std::memory_order_acquire);
        if (g == seen) {
            double t0 = sx_now();
            while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                _mm_pause();
                if (sx_now() - t0 > spin_s_) {
                    uint64_t cmp = seen;
                    WaitOnAddress(&gen_, &cmp, sizeof(cmp), 5);
                    t0 = sx_now();
                }
            }
        }
        seen = g;
        if (stop_) return;
        (*fn_)(tid, n_);
        done_.fetch_add(1, std::memory_order_acq_rel);
    }
}
void SpinPool::run(const std::function<void(int, int)> &fn) {
    fn_ = &fn;
    done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_acq_rel);
    WakeByAddressAll(&gen_);
    fn(0, n_);
    while (done_.load(std::memory_order_acquire) < n_ - 1) _mm_pause();
}

void cpu_topology(std::vector<int> &p_lps, std::vector<int> &p_ht_lps, std::vector<int> &e_lps) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    GetLogicalProcessorInformationEx(RelationProcessorCore, (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)buf.data(), &len);
    int maxEff = 0;
    for (DWORD off = 0; off < len;) {
        auto *e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf.data() + off);
        maxEff = std::max<int>(maxEff, e->Processor.EfficiencyClass);
        off += e->Size;
    }
    for (DWORD off = 0; off < len;) {
        auto *e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf.data() + off);
        std::vector<int> l;
        KAFFINITY m = e->Processor.GroupMask[0].Mask;
        for (int b = 0; b < 64; b++)
            if (m & (1ull << b)) l.push_back(b);
        bool isP = maxEff == 0 || e->Processor.EfficiencyClass == maxEff;
        if (isP) {
            p_lps.push_back(l[0]);
            for (size_t k = 1; k < l.size(); k++) p_ht_lps.push_back(l[k]);
        } else
            for (int x : l) e_lps.push_back(x);
        off += e->Size;
    }
}

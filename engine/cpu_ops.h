// cpu_ops.h - AVX2 / AVX-VNNI kernels for RAM-resident experts + a low-latency spin thread pool
#pragma once
#include "common.h"
#include <atomic>
#include <thread>
#include <functional>

// Activations prepared once and shared by every row that reads them.
// Q8_1 semantics identical to llama.cpp's CUDA quantize_q8_1 (amax/127, roundf(x/d), fp16 d).
struct Q8Act {
    int n = 0;                 // activations (multiple of 256)
    int8_t *qs = nullptr;      // [n]
    float *d = nullptr;        // [n/32]  fp16-rounded scale as float
    float *dsum = nullptr;     // [n/32]  d * sum(qs of the 32-block)
    int32_t *lsum = nullptr;   // [n/4]   32 * sum of each 4 consecutive qs (Q6_K -32 offset)
    void alloc(int n_);
    void release();
};

void cpu_quantize_q8_1(const float *x, Q8Act &a);               // from floats (GPU rounding)
void cpu_load_q8_1(const block_q8_1 *blocks, int n, Q8Act &a);   // from GPU-made q8_1 blocks (bit-identical activations)
// h = silu(g) * u, g = gu[0..n), u = gu[n..2n), then q8_1
void cpu_swiglu_q8(const float *gu, int n, Q8Act &a);

// y[t*y_stride + r] = dot(row r of W, acts[t]) for r in [r0, r1), t in [0, nact)
void cpu_gemv_q4k(const uint8_t *W, size_t row_bytes, int r0, int r1, const Q8Act *const *acts, int nact, float *y, int y_stride);
void cpu_gemv_q6k(const uint8_t *W, size_t row_bytes, int r0, int r1, const Q8Act *const *acts, int nact, float *y, int y_stride);
void cpu_dequant_q4k_row(const uint8_t *row, int n, float *out);
bool cpu_has_vnni();

// --- spin thread pool --------------------------------------------------------------------------
// run(fn): fn(tid, nth) on all threads; the caller is tid 0. Workers spin for spin_us after a job, then sleep.
class SpinPool {
public:
    SpinPool(int n_threads, const std::vector<int> &affinity_lps, double spin_us);
    ~SpinPool();
    int size() const { return n_; }
    void run(const std::function<void(int, int)> &fn);
private:
    int n_;
    double spin_s_;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    const std::function<void(int, int)> *fn_ = nullptr;
    void worker(int tid, int lp);
};

// logical processors: first HT sibling of each P-core, other siblings of P-cores, E-cores
void cpu_topology(std::vector<int> &p_lps, std::vector<int> &p_ht_lps, std::vector<int> &e_lps);

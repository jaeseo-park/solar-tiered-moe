// cpu_bench.cpp - throughput of the CPU expert kernels on RAM-resident (not cache-resident) weights
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <vector>
#include <atomic>
#include <random>
#include "cpu_ops.h"

static double now_s() {
    static LARGE_INTEGER f;
    static bool init = false;
    if (!init) { QueryPerformanceFrequency(&f); init = true; }
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / f.QuadPart;
}
double sx_now() { return now_s(); }
void sx_log(const char *fmt, ...) {}

int main(int argc, char **argv) {
    const int nexp = 64;  // experts per pass (~600 MB of weights: far larger than the caches)
    const size_t gu_bytes = 1280 * 2304, dn6 = 4096 * 1050;
    const size_t exp_bytes = 2 * gu_bytes + dn6;
    std::vector<uint8_t *> ex(nexp);
    std::mt19937 rng(1);
    for (int e = 0; e < nexp; e++) {
        ex[e] = (uint8_t *)VirtualAlloc(nullptr, exp_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        uint32_t *p = (uint32_t *)ex[e];
        for (size_t i = 0; i < exp_bytes / 4; i++) p[i] = rng();
        // sane fp16 scales: overwrite d/dmin of every Q4_K block (gate/up) and d of every Q6_K block
        for (size_t r = 0; r < 2 * 1280; r++)
            for (int b = 0; b < 16; b++) {
                block_q4_K *q = (block_q4_K *)(ex[e] + r * 2304) + b;
                q->d = 0x2000; q->dmin = 0x1800;
            }
        for (size_t r = 0; r < 4096; r++)
            for (int b = 0; b < 5; b++) {
                block_q6_K *q = (block_q6_K *)(ex[e] + 2 * gu_bytes + r * 1050) + b;
                q->d = 0x2000;
            }
    }
    Q8Act x; x.alloc(4096);
    std::vector<float> xf(4096);
    for (auto &v : xf) v = (float)((int)(rng() % 2001) - 1000) / 500.0f;
    cpu_quantize_q8_1(xf.data(), x);
    const Q8Act *xp[1] = {&x};
    std::vector<Q8Act> h(nexp);
    for (auto &a : h) { a.alloc(1280); cpu_quantize_q8_1(xf.data(), a); }
    std::vector<float> gu((size_t)nexp * 2560), y((size_t)nexp * 4096);

    std::vector<int> P, PH, EC;
    cpu_topology(P, PH, EC);
    struct Cfg { const char *name; std::vector<int> lps; };
    std::vector<Cfg> cfgs;
    auto mk = [&](const char *n, std::vector<int> a, std::vector<int> b = {}, std::vector<int> c = {}) {
        std::vector<int> v = a; v.insert(v.end(), b.begin(), b.end()); v.insert(v.end(), c.begin(), c.end());
        cfgs.push_back({n, v});
    };
    mk("1P", {P[0]});
    mk("6P", P);
    mk("6P+4E", P, EC);
    mk("6P+4E+5HT", P, EC, std::vector<int>(PH.begin() + 1, PH.end()));
    printf("VNNI %d\n", (int)cpu_has_vnni());
    for (auto &c : cfgs) {
        SpinPool pool((int)c.lps.size(), c.lps, 400.0);
        for (int phase = 0; phase < 2; phase++) {
            std::atomic<int> next{0};
            const int GU_CH = 64, DN_CH = 128;
            const int ngu = 2560 / GU_CH, ndn = 4096 / DN_CH;
            const int total = phase == 0 ? nexp * ngu : nexp * ndn;
            double best = 1e9;
            for (int rep = 0; rep < 4; rep++) {
                next = 0;
                double t0 = now_s();
                pool.run([&](int tid, int nth) {
                    for (;;) {
                        int i = next.fetch_add(1);
                        if (i >= total) break;
                        if (phase == 0) {
                            int e = i / ngu, c2 = i % ngu, r0 = c2 * GU_CH;
                            const uint8_t *W = ex[e] + (r0 >= 1280 ? gu_bytes : 0);
                            int rr = r0 % 1280;
                            cpu_gemv_q4k(W, 2304, rr, rr + GU_CH, xp, 1, gu.data() + (size_t)e * 2560 + (r0 >= 1280 ? 1280 : 0), 0);
                        } else {
                            int e = i / ndn, r0 = (i % ndn) * DN_CH;
                            const Q8Act *hp[1] = {&h[e]};
                            cpu_gemv_q6k(ex[e] + 2 * gu_bytes, 1050, r0, r0 + DN_CH, hp, 1, y.data() + (size_t)e * 4096, 0);
                        }
                    }
                });
                double dt = now_s() - t0;
                if (dt < best) best = dt;
            }
            const double bytes = (double)nexp * (phase == 0 ? 2 * gu_bytes : dn6);
            printf("%-12s %-8s %7.2f GB/s  (%.3f ms per expert part)\n", c.name, phase == 0 ? "gate+up" : "down q6", bytes / best / 1e9,
                   best * 1e3 / nexp);
        }
    }
    return 0;
}

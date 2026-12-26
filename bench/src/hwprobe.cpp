// hwprobe: CPU features / topology + RAM bandwidth (read, write, copy) by thread count.
// build: cl /O2 /arch:AVX2 /EHsc /std:c++17 hwprobe.cpp
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <string>

static double now_s() {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static void cpu_features() {
    int r[4];
    char brand[64] = {0};
    __cpuid(r, 0x80000000);
    if ((unsigned)r[0] >= 0x80000004) {
        __cpuid((int*)brand, 0x80000002); __cpuid((int*)(brand + 16), 0x80000003); __cpuid((int*)(brand + 32), 0x80000004);
    }
    printf("CPU: %s\n", brand);
    __cpuid(r, 1);
    bool sse42 = r[2] & (1 << 20), avx = r[2] & (1 << 28), fma = r[2] & (1 << 12), f16c = r[2] & (1 << 29);
    __cpuidex(r, 7, 0);
    bool avx2 = r[1] & (1 << 5), avx512f = r[1] & (1 << 16), bmi2 = r[1] & (1 << 8), sha = r[1] & (1 << 29);
    bool hybrid = r[3] & (1 << 15);
    __cpuidex(r, 7, 1);
    bool avxvnni = r[0] & (1 << 4);
    printf("SIMD: SSE4.2=%d AVX=%d AVX2=%d FMA=%d F16C=%d BMI2=%d AVX-VNNI=%d AVX512F=%d SHA=%d hybrid=%d\n",
           sse42, avx, avx2, fma, f16c, bmi2, avxvnni, avx512f, sha, hybrid);
}

struct CoreInfo { int efficiency; std::vector<int> lps; };

static std::vector<CoreInfo> topology() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    auto *p = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)buf.data();
    GetLogicalProcessorInformationEx(RelationProcessorCore, p, &len);
    std::vector<CoreInfo> cores;
    for (DWORD off = 0; off < len;) {
        auto *e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf.data() + off);
        CoreInfo ci; ci.efficiency = e->Processor.EfficiencyClass;
        for (int g = 0; g < e->Processor.GroupCount; g++) {
            KAFFINITY m = e->Processor.GroupMask[g].Mask;
            for (int b = 0; b < 64; b++) if (m & (1ull << b)) ci.lps.push_back(b);
        }
        cores.push_back(ci);
        off += e->Size;
    }
    return cores;
}

// --- bandwidth kernels (AVX2, non-temporal stores for write) ---
static void k_read(const uint8_t *p, size_t n, double *sink) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i < n; i += 128) {
        a0 = _mm256_xor_si256(a0, _mm256_load_si256((const __m256i *)(p + i)));
        a1 = _mm256_xor_si256(a1, _mm256_load_si256((const __m256i *)(p + i + 32)));
        a2 = _mm256_xor_si256(a2, _mm256_load_si256((const __m256i *)(p + i + 64)));
        a3 = _mm256_xor_si256(a3, _mm256_load_si256((const __m256i *)(p + i + 96)));
    }
    a0 = _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3));
    *sink += (double)_mm256_extract_epi64(a0, 0);
}
static void k_write(uint8_t *p, size_t n) {
    __m256i v = _mm256_set1_epi8(1);
    for (size_t i = 0; i < n; i += 128) {
        _mm256_stream_si256((__m256i *)(p + i), v); _mm256_stream_si256((__m256i *)(p + i + 32), v);
        _mm256_stream_si256((__m256i *)(p + i + 64), v); _mm256_stream_si256((__m256i *)(p + i + 96), v);
    }
    _mm_sfence();
}
static void k_copy(uint8_t *d, const uint8_t *s, size_t n) {
    for (size_t i = 0; i < n; i += 128) {
        __m256i x0 = _mm256_load_si256((const __m256i *)(s + i)), x1 = _mm256_load_si256((const __m256i *)(s + i + 32));
        __m256i x2 = _mm256_load_si256((const __m256i *)(s + i + 64)), x3 = _mm256_load_si256((const __m256i *)(s + i + 96));
        _mm256_stream_si256((__m256i *)(d + i), x0); _mm256_stream_si256((__m256i *)(d + i + 32), x1);
        _mm256_stream_si256((__m256i *)(d + i + 64), x2); _mm256_stream_si256((__m256i *)(d + i + 96), x3);
    }
    _mm_sfence();
}

// run `mode` with the given logical processors; returns GB/s (bytes touched by the CPU: read + written)
static double bw_test(int mode, const std::vector<int> &lps, uint8_t *A, uint8_t *B, size_t bytes, int reps) {
    int nt = (int)lps.size();
    size_t chunk = (bytes / nt) & ~(size_t)4095;
    std::atomic<int> ready{0}; std::atomic<bool> go{false};
    std::vector<double> sinks(nt * 8, 0.0);
    std::vector<std::thread> th;
    double t0 = 0, t1 = 0;
    std::atomic<int> done{0};
    for (int t = 0; t < nt; t++) {
        th.emplace_back([&, t]() {
            SetThreadAffinityMask(GetCurrentThread(), 1ull << lps[t]);
            uint8_t *a = A + chunk * t, *b = B + chunk * t;
            ready++;
            while (!go.load()) _mm_pause();
            for (int r = 0; r < reps; r++) {
                if (mode == 0) k_read(a, chunk, &sinks[t * 8]);
                else if (mode == 1) k_write(a, chunk);
                else k_copy(b, a, chunk);
            }
            done++;
        });
    }
    while (ready.load() < nt) _mm_pause();
    t0 = now_s(); go = true;
    for (auto &x : th) x.join();
    t1 = now_s();
    double moved = (double)chunk * nt * reps * (mode == 2 ? 2.0 : 1.0);
    return moved / (t1 - t0) / 1e9;
}

int main() {
    cpu_features();
    auto cores = topology();
    std::vector<int> pcore_first, pcore_all, ecore_all, all_lps;
    int nP = 0, nE = 0;
    int maxEff = 0; for (auto &c : cores) maxEff = std::max(maxEff, c.efficiency);
    for (auto &c : cores) {
        bool isP = (c.efficiency == maxEff) && maxEff > 0;
        if (isP) { nP++; pcore_first.push_back(c.lps[0]); for (int l : c.lps) pcore_all.push_back(l); }
        else { nE++; for (int l : c.lps) ecore_all.push_back(l); }
        for (int l : c.lps) all_lps.push_back(l);
    }
    printf("Topology: %zu cores (%d P-cores, %d E-cores), %zu logical processors\n", cores.size(), nP, nE, all_lps.size());
    printf("  P-core first LPs:"); for (int l : pcore_first) printf(" %d", l); printf("\n");
    printf("  E-core LPs:"); for (int l : ecore_all) printf(" %d", l); printf("\n");

    MEMORYSTATUSEX ms; ms.dwLength = sizeof(ms); GlobalMemoryStatusEx(&ms);
    printf("RAM: total %.2f GiB, available %.2f GiB\n", ms.ullTotalPhys / 1073741824.0, ms.ullAvailPhys / 1073741824.0);

    const size_t bytes = 2ull << 30; // 2 GiB per buffer
    uint8_t *A = (uint8_t *)VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    uint8_t *B = (uint8_t *)VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!A || !B) { printf("alloc failed\n"); return 1; }
    memset(A, 3, bytes); memset(B, 5, bytes);

    struct Cfg { std::string name; std::vector<int> lps; };
    std::vector<Cfg> cfgs;
    for (int n : {1, 2, 4, 6})
        if (n <= (int)pcore_first.size()) cfgs.push_back({"P x" + std::to_string(n), std::vector<int>(pcore_first.begin(), pcore_first.begin() + n)});
    std::vector<int> pe = pcore_first; pe.insert(pe.end(), ecore_all.begin(), ecore_all.end());
    cfgs.push_back({"6P+4E (10 thr)", pe});
    cfgs.push_back({"P all HT (12 thr)", pcore_all});
    cfgs.push_back({"all LPs (16 thr)", all_lps});

    printf("\n%-20s %10s %10s %10s   (GB/s, 2 GiB buffers, best of 3)\n", "threads", "read", "write(NT)", "copy(r+w)");
    for (size_t i = 0; i < cfgs.size(); i++) {
        double best[3] = {0, 0, 0};
        for (int it = 0; it < 3; it++)
            for (int m = 0; m < 3; m++) best[m] = std::max(best[m], bw_test(m, cfgs[i].lps, A, B, bytes, m == 0 ? 3 : 2));
        printf("%-20s %10.2f %10.2f %10.2f\n", cfgs[i].name.c_str(), best[0], best[1], best[2]);
    }
    printf("theoretical DDR4-3200 dual channel: 51.20 GB/s\n");
    return 0;
}

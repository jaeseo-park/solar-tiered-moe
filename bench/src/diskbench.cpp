// diskbench: NVMe read throughput on a big existing file.
//   unbuffered overlapped reads (FILE_FLAG_NO_BUFFERING) via IOCP: seq / random x block size x queue depth
//   + mmap page-fault reads (what llama.cpp's default mmap path does when the model is larger than RAM)
// usage: diskbench <file> [seconds_per_test]
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include <thread>
#include <atomic>
#include <algorithm>

static double now_s() { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }

struct Req { OVERLAPPED ov; uint8_t *buf; };

// returns {MB/s, IOPS, avg latency us}
static HANDLE g_iocp = nullptr;
static void run(HANDLE h, uint64_t fsize, size_t bs, int qd, bool random, double secs, double out[3]) {
    if (!g_iocp) g_iocp = CreateIoCompletionPort(h, nullptr, 0, 1);
    HANDLE iocp = g_iocp;
    std::vector<Req> reqs(qd);
    for (auto &r : reqs) r.buf = (uint8_t *)VirtualAlloc(nullptr, bs, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    std::mt19937_64 rng(12345 + bs + qd);
    uint64_t nblocks = fsize / bs;
    uint64_t seq_next = (rng() % (nblocks / 2)) * bs; // start somewhere in the first half
    auto next_off = [&]() -> uint64_t {
        if (random) return (rng() % nblocks) * bs;
        uint64_t o = seq_next; seq_next += bs; if (seq_next + bs > fsize) seq_next = 0; return o;
    };
    std::vector<double> issued(qd);
    auto issue = [&](int i) {
        uint64_t o = next_off();
        memset(&reqs[i].ov, 0, sizeof(OVERLAPPED));
        reqs[i].ov.Offset = (DWORD)o; reqs[i].ov.OffsetHigh = (DWORD)(o >> 32);
        issued[i] = now_s();
        if (!ReadFile(h, reqs[i].buf, (DWORD)bs, nullptr, &reqs[i].ov) && GetLastError() != ERROR_IO_PENDING) {
            printf("ReadFile failed %lu\n", GetLastError()); exit(1);
        }
    };
    double t0 = now_s();
    for (int i = 0; i < qd; i++) issue(i);
    uint64_t nio = 0, bytes = 0; double lat_sum = 0;
    for (;;) {
        DWORD n; ULONG_PTR key; OVERLAPPED *ov;
        if (!GetQueuedCompletionStatus(iocp, &n, &key, &ov, INFINITE)) { printf("GQCS failed %lu\n", GetLastError()); exit(1); }
        int i = (int)(((Req *)ov) - reqs.data());
        double t = now_s();
        lat_sum += t - issued[i]; nio++; bytes += n;
        if (t - t0 >= secs) {
            // drain
            int outstanding = qd - 1;
            while (outstanding-- > 0) GetQueuedCompletionStatus(iocp, &n, &key, &ov, INFINITE);
            double dt = now_s() - t0;
            out[0] = bytes / dt / 1e6; out[1] = nio / dt; out[2] = lat_sum / nio * 1e6;
            break;
        }
        issue(i);
    }
    for (auto &r : reqs) VirtualFree(r.buf, 0, MEM_RELEASE);
}

// mmap page-fault test: T threads, each touches one byte per 4 KB page of a random region of `region` bytes
static double mmap_test(const wchar_t *path, uint64_t fsize, size_t region, int nthreads, double secs, uint64_t seed) {
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const uint8_t *base = (const uint8_t *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    std::atomic<uint64_t> bytes{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> th;
    double t0 = now_s();
    for (int t = 0; t < nthreads; t++) th.emplace_back([&, t]() {
        std::mt19937_64 rng(seed * 100 + t);
        volatile uint8_t sink = 0;
        while (!stop.load()) {
            uint64_t o = (rng() % ((fsize - region) / 4096)) * 4096;
            for (size_t k = 0; k < region; k += 4096) sink += base[o + k];
            bytes += region;
        }
    });
    while (now_s() - t0 < secs) Sleep(10);
    stop = true;
    for (auto &x : th) x.join();
    double dt = now_s() - t0;
    UnmapViewOfFile(base); CloseHandle(m); CloseHandle(f);
    return bytes.load() / dt / 1e6;
}

int wmain(int argc, wchar_t **argv) {
    if (argc < 2) { printf("usage: diskbench <file> [secs]\n"); return 1; }
    double secs = argc > 2 ? _wtof(argv[2]) : 3.0;
    HANDLE h = CreateFileW(argv[1], GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) { printf("open failed %lu\n", GetLastError()); return 1; }
    LARGE_INTEGER sz; GetFileSizeEx(h, &sz);
    uint64_t fsize = (uint64_t)sz.QuadPart & ~4095ull;
    printf("file %.2f GB, %.1f s per test, unbuffered overlapped I/O (IOCP)\n", fsize / 1e9, secs);
    printf("%-6s %8s %4s %10s %10s %10s\n", "mode", "block", "QD", "MB/s", "IOPS", "lat(us)");
    struct T { size_t bs; std::vector<int> qds; };
    std::vector<T> tests = {
        {4096, {1, 4, 32, 128}}, {65536, {1, 8, 32}}, {1u << 20, {1, 4, 8, 16}}, {2u << 20, {1, 4, 8, 16}},
        {4u << 20, {1, 2, 4, 8, 16}}, {16u << 20, {1, 2, 4, 8}},
    };
    for (int rnd = 0; rnd < 2; rnd++)
        for (auto &t : tests)
            for (int qd : t.qds) {
                double o[3]; run(h, fsize, t.bs, qd, rnd == 1, secs, o);
                char b[32]; if (t.bs >= (1u << 20)) sprintf(b, "%zuMB", t.bs >> 20); else sprintf(b, "%zuKB", t.bs >> 10);
                printf("%-6s %8s %4d %10.1f %10.0f %10.1f\n", rnd ? "rand" : "seq", b, qd, o[0], o[1], o[2]);
                fflush(stdout);
            }
    CloseHandle(h);
    printf("\nmmap page-fault reads (random 2.8 MiB regions = one expert matrix, 1 byte per 4 KB page touched):\n");
    for (int nt : {1, 4, 8, 16}) {
        double mb = mmap_test(argv[1], fsize, 2949120, nt, secs, nt);
        printf("  threads %2d: %8.1f MB/s\n", nt, mb);
        fflush(stdout);
    }
    return 0;
}


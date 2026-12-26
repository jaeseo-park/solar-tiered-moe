// pciebench: H2D/D2H bandwidth (pinned / pageable / registered), VRAM bandwidth, launch & sync latency.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void k_empty() {}
__global__ void k_read(const uint4 *__restrict__ p, size_t n, unsigned *out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) out[0] = acc;
}

static double xfer(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s, int reps) {
    CK(cudaMemcpyAsync(dst, src, bytes, kind, s)); CK(cudaStreamSynchronize(s));
    double t0 = now();
    for (int r = 0; r < reps; r++) CK(cudaMemcpyAsync(dst, src, bytes, kind, s));
    CK(cudaStreamSynchronize(s));
    return (double)bytes * reps / (now() - t0) / 1e9;
}

int main() {
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
    int memclk = 0, busw = 0; cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0); cudaDeviceGetAttribute(&busw, cudaDevAttrGlobalMemoryBusWidth, 0);
    printf("GPU: %s sm_%d%d, %d SMs, L2 %d MB, VRAM free %.2f / %.2f GiB, mem clock %d MHz, bus %d bit -> peak %.0f GB/s\n",
           pr.name, pr.major, pr.minor, pr.multiProcessorCount, pr.l2CacheSize >> 20, fr / 1073741824.0, tot / 1073741824.0,
           memclk / 1000, busw, 2.0 * memclk * 1e3 * busw / 8 / 1e9);
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    const size_t maxb = 256ull << 20;
    void *d; CK(cudaMalloc(&d, maxb));
    void *hp; CK(cudaHostAlloc(&hp, maxb, cudaHostAllocDefault));
    void *hu = malloc(maxb); memset(hu, 1, maxb); memset(hp, 1, maxb);
    void *hr = nullptr;
    // registered (cudaHostRegister on a plain allocation, as llama.cpp does with mmap'd weights)
    hr = malloc(maxb); memset(hr, 1, maxb);
    cudaError_t reg = cudaHostRegister(hr, maxb, cudaHostRegisterDefault);

    printf("\n%-10s %12s %12s %12s %12s %12s\n", "size", "H2D pinned", "D2H pinned", "H2D pageable", "D2H pageable", "H2D register");
    for (size_t b : {64ull << 10, 256ull << 10, 1ull << 20, 4ull << 20, 16ull << 20, 64ull << 20, 256ull << 20}) {
        int reps = (int)std::max<size_t>(4, (1ull << 30) / b);
        if (reps > 2000) reps = 2000;
        double a = xfer(d, hp, b, cudaMemcpyHostToDevice, s, reps);
        double c = xfer(hp, d, b, cudaMemcpyDeviceToHost, s, reps);
        double e = xfer(d, hu, b, cudaMemcpyHostToDevice, s, std::max(4, reps / 4));
        double f = xfer(hu, d, b, cudaMemcpyDeviceToHost, s, std::max(4, reps / 4));
        double g = reg == cudaSuccess ? xfer(d, hr, b, cudaMemcpyHostToDevice, s, reps) : 0.0;
        printf("%7zu KB %12.2f %12.2f %12.2f %12.2f %12.2f\n", b >> 10, a, c, e, f, g);
    }
    if (reg != cudaSuccess) printf("cudaHostRegister failed: %s\n", cudaGetErrorString(reg));

    // VRAM bandwidth
    const size_t vb = 1ull << 30;
    void *v1, *v2; CK(cudaMalloc(&v1, vb)); CK(cudaMalloc(&v2, vb)); CK(cudaMemset(v1, 1, vb));
    unsigned *out; CK(cudaMalloc(&out, 4));
    double dd = xfer(v2, v1, vb, cudaMemcpyDeviceToDevice, s, 10) * 2;  // read + write
    k_read<<<pr.multiProcessorCount * 16, 256, 0, s>>>((const uint4 *)v1, vb / 16, out); CK(cudaStreamSynchronize(s));
    double t0 = now();
    for (int r = 0; r < 20; r++) k_read<<<pr.multiProcessorCount * 16, 256, 0, s>>>((const uint4 *)v1, vb / 16, out);
    CK(cudaStreamSynchronize(s));
    double rd = (double)vb * 20 / (now() - t0) / 1e9;
    printf("\nVRAM: D2D copy %.1f GB/s (r+w), read kernel %.1f GB/s\n", dd, rd);

    // latencies
    for (int i = 0; i < 100; i++) k_empty<<<1, 32, 0, s>>>();
    CK(cudaStreamSynchronize(s));
    t0 = now();
    const int NL = 20000;
    for (int i = 0; i < NL; i++) k_empty<<<1, 32, 0, s>>>();
    CK(cudaStreamSynchronize(s));
    double tl = (now() - t0) / NL * 1e6;
    t0 = now();
    for (int i = 0; i < 2000; i++) { k_empty<<<1, 32, 0, s>>>(); CK(cudaStreamSynchronize(s)); }
    double tsync = (now() - t0) / 2000 * 1e6;
    // small D2H round trip (router ids readback)
    t0 = now();
    for (int i = 0; i < 2000; i++) { CK(cudaMemcpyAsync(hp, d, 64, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); }
    double trt = (now() - t0) / 2000 * 1e6;
    printf("latency: launch (queued) %.2f us, launch+sync %.2f us, 64B D2H+sync %.2f us\n", tl, tsync, trt);

    // CUDA graph launch latency for a 500-kernel graph
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 500; i++) k_empty<<<1, 32, 0, s>>>();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s));
    t0 = now();
    for (int i = 0; i < 50; i++) CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    printf("cuda graph of 500 empty kernels: %.1f us per graph (%.2f us/kernel)\n", (now() - t0) / 50 * 1e6, (now() - t0) / 50 / 500 * 1e6);
    return 0;
}

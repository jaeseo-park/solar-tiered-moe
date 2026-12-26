// engine.cpp - "sx": streaming-MoE inference engine for Solar-Open-100B (glm4moe) on 8 GB VRAM + 32 GB RAM + NVMe.
//
// Memory hierarchy per routed expert (6144 experts = 48 layers x 128, 8.8-10.2 MB each, 54.5 GiB in all):
//   VRAM expert cache (hottest, computed by the GPU inside the layer, no host round trip)
//   RAM expert cache  (CRF-ranked, computed by the CPU with AVX2/VNNI while the GPU computes the rest)
//   NVMe              (unbuffered overlapped reads, demand first, prefetch of the predicted experts of layer+1/+2)
// Dense weights (attention, shared expert, router, output head) stay in VRAM.
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#include <cuda_runtime.h>
#include <atomic>
#include <mutex>
#include <algorithm>
#include <memory>
#include <cstdarg>
#include <cmath>
#define SX_BUILD
#include "engine.h"
#include "common.h"
#include "gguf.h"
#include "dio.h"
#include "cpu_ops.h"
#include "gpu_ops.h"

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                     \
            sx_log("CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            fflush(stderr);                                                                          \
            abort();                                                                                 \
        }                                                                                            \
    } while (0)

namespace {
constexpr int NL = 48, NE = 128, NK = 8, D = 4096, NFF = 1280, NH = 64, NKV = 8, HD = 128, NV = 196608;
constexpr int QDIM = NH * HD, KVD = NKV * HD, QKVD = QDIM + 2 * KVD;
constexpr size_t GU_BYTES = 2949120;  // one expert's gate (or up): 1280 rows x 2304 B (Q4_K, 4096 cols)
constexpr size_t GUR = GU_BYTES + 4096;
constexpr int GU_CH = 64, DN_CH = 128;
constexpr int NGU = 2 * NFF / GU_CH, NDN = D / DN_CH;
constexpr float EPS = 1e-5f;
constexpr size_t XQ_BYTES = (D / 32) * 36;  // q8_1 of one 4096 vector

struct LayerW {
    float *attn_norm = nullptr, *post_norm = nullptr, *router = nullptr, *bias = nullptr;
    const uint8_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr;
    int wv_type = 12, down_type = 12, cls = 0;
    size_t wv_rb = 0, down_rb = 0, sz_down = 0;
    uint64_t off_gate = 0, off_up = 0, off_down = 0;
    int skew_gate = 0, skew_up = 0, skew_down = 0;
    JobList *jl_qkv = nullptr, *jl_o = nullptr;
    gpu::FxArgs fx_qkv{}, fx_o{};  // f32-activation attention projections (decode: 1 token)
};

struct RSlot {
    uint8_t *base = nullptr;
    int owner = -1;
    int state = 0;  // 0 free, 1 loading, 2 ready
    int pin = 0;
    int64_t protect = -1;  // not evictable while gstep <= protect
    bool prefetched = false;
    bool reg = false;  // cudaHostRegister'ed: an H2D copy from it is a DMA that may still run after the call returns
    IoTicket tk;
};

struct VSlotH {
    uint8_t *base = nullptr;
    int owner = -1;
    int cls = 0;
    int busy = 0;       // upload in flight
    bool dead = false;  // its memory was given back (elastic VRAM cache)
};

struct Expert {
    int ram = -1, vram = -1;
    double key = -1e300;   // short half-life score: RAM eviction (close to LRU)
    double vkey = -1e300;  // long half-life score: VRAM promotion / demotion
};

struct CJob {
    int id = 0, k = 0, slot = -1, cls = 0;
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    int down_type = 14;
    size_t down_rb = 0;
    IoTicket *tk = nullptr;
    std::atomic<int> ready{0}, gu_next{0}, gu_done{0}, dn_next{0}, dn_done{0}, act_ready{0};
    int r0 = 0, ntok = 1;            // rows [r0, r0+ntok) of the assignment order
    const Q8Act *const *xin = nullptr;  // [ntok] FFN inputs
    const Q8Act *const *hin = nullptr;  // [ntok] swiglu outputs
    double t_ready = 0;
};

static double now() { return sx_now(); }

struct Promo {
    int id = -1, vslot = -1, rslot = -1, staging = -1;
    cudaEvent_t ev_free = nullptr, ev_done = nullptr;
    const uint8_t *src[3] = {nullptr, nullptr, nullptr};
    size_t len[3] = {0, 0, 0};
    uint8_t *dst = nullptr;
    std::atomic<int> stage{0};  // 0 idle, 1 queued for the copy thread, 2 DMA enqueued (poll ev_done)
};

// one routed expert streamed RAM -> VRAM staging slot during a big prefill
struct BItem {
    int id = -1, rslot = -1, stg = -1;
    std::atomic<int> enq{0};  // 1: H2D enqueued on stb (source consumed), -1: NVMe read failed
};

struct Engine {
    sx_config cfg{};
    GGUFFile gg;
    std::unique_ptr<DirectReader> io;
    cudaStream_t st = nullptr, stc = nullptr;
    int nsm = 34;
    LayerW L[NL];
    float *out_norm = nullptr;
    const uint8_t *w_output = nullptr;
    uint8_t *tok_embd = nullptr;
    size_t tok_rb = 0;
    uint8_t *dense = nullptr;
    size_t dense_used = 0, dense_cap = 0;
    uint16_t *kc = nullptr, *vc = nullptr;
    int ctx = 0, pos = 0;
    float theta_scale = 0, attn_scale = 0;
    // decode device buffers
    float *d_h, *d_xn, *d_qkv, *d_att, *d_o, *d_xn2, *d_xp1, *d_xp2, *d_rl, *d_gu, *d_ys, *d_logits;
    void *d_xq, *d_xq2, *d_hq;
    JobList *d_jl_gu, *d_jl_dn, *d_jl_out;
    RouteOut *d_route;
    int *d_vtab;
    VSlot *d_vslots;
    // mapped host (decode)
    RouteOut *h_route, *h_route_d;
    uint8_t *h_xq, *h_xq_d;
    float *h_y, *h_y_d;
    int *h_tok, *h_tok_d;
    float *h_emb;
    float *h_logits;
    // prefill
    int T = 256;
    float *p_h, *p_xn, *p_qkv, *p_att, *p_o, *p_xn2, *p_xp1, *p_rl, *p_rlp, *p_w, *p_gu, *p_sh, *p_y, *p_pw;
    void *p_xq, *p_xq2, *p_hq, *p_gx;
    int *p_ids, *p_pids, *p_map, *p_grows;
    JobList *p_jl[4];
    uint8_t *hp_jl[4];
    size_t jl_cap_bytes = 0;
    int *hp_ids, *hp_pids, *hp_map, *hp_grows;
    uint8_t *hp_xq2;
    float *hp_y, *hp_emb;
    cudaEvent_t ev_pf = nullptr;
    // caches
    uint8_t *ram_mem = nullptr;
    size_t ram_bytes = 0;
    std::vector<RSlot> rs[2];
    size_t rslot_bytes[2] = {0, 0};
    // elastic RAM cache: when another program needs memory, give expert slots back to Windows (decommit, state 3) instead
    // of letting the OS page other processes out; take them again once memory is free (10 s without pressure)
    int64_t ram_low = 1536ll << 20;     // give back below this much available physical memory (env SX_RAMLOW_MB, 0 = off)
    int64_t ram_target = 3072ll << 20;  // ... until this much is available again
    int64_t ram_regrow = 0;             // take slots again while more than this stays available (reserve + 0.5 GiB)
    int ram_floor = 3 * NE + 16;        // slots kept per class (prefill needs 2 layers of 128 + margin)
    int ram_given[2] = {0, 0};
    // prefill scan: layers below scan_layer are done for this pass (their experts are not needed again in it), so they are
    // evicted first; without this, CRF keeps the just-used layers and evicts the layers the scan still has to read (-1: off)
    int scan_layer = -1;
    bool scan_aware = true;  // env SX_SCAN=0 turns it off
    double ram_check_t = 0, ram_shrink_t = -1e9;
    uint8_t *vram_mem = nullptr;  // the core: class-0 slots [0, vcore), contiguous (lent to the big prefill), never released
    size_t vram_bytes = 0;        // VRAM expert cache bytes allocated now
    // elastic VRAM cache: the slots outside the core are allocated in chunks of 8 that are freed when this process goes over
    // its video memory budget (WDDM: another program wants VRAM; past the budget Windows pages our memory over PCIe) and
    // taken again when the budget allows (DXGI QueryVideoMemoryInfo on the CUDA adapter)
    struct VChunk {
        uint8_t *mem = nullptr;
        size_t bytes = 0;
        int cls = 0, first = 0, n = 0;
        bool live = false;
    };
    std::vector<VChunk> vchunks;
    int vcore = 0;
    std::vector<VSlot> hv_slots;  // host copy of d_vslots
    size_t vslot_b[2] = {0, 0};
    bool velastic = true;  // env SX_VELASTIC=0: fixed VRAM cache
    void *dxgi = nullptr;  // IDXGIAdapter3
    double vram_check_t = 0, vram_shrink_t = -1e9;
    int64_t vram_lo = 64ll << 20, vram_hi = 320ll << 20, vram_regrow = 320ll << 20;  // shrink above budget - lo, to budget - hi;
    // take a chunk back while budget - usage >= chunk + regrow (> hi: no shrink right after)
    std::vector<VSlotH> vs;
    std::vector<int> vtab_h;  // mirror of d_vtab (committed entries)
    Expert ex[NL * NE];
    // promotions
    std::vector<Promo> promo;
    uint8_t *staging[4] = {nullptr, nullptr, nullptr, nullptr};
    // CPU work
    std::unique_ptr<SpinPool> pool;
    std::vector<int> lps;
    int ka_lp = -1, pc_lp = -1;  // spare HT siblings for the keep-alive and promotion-copy threads
    Q8Act xact_dec;
    const Q8Act *dec_xin[1] = {nullptr};
    std::vector<Q8Act> xact_pf;
    std::vector<Q8Act> hq_rows;
    float *gu_rows = nullptr;
    std::vector<const Q8Act *> xin_ptrs, hin_ptrs;
    CJob jobs[NE];
    int njobs = 0;
    std::atomic<int> jobs_left{0};
    float *y_out = nullptr;  // where the CPU writes expert outputs (rows of 4096)
    // stats & trace
    sx_stats S{};
    std::vector<int16_t> trace;
    int64_t gstep = 0;  // global layer step: token_index * NL + layer
    int64_t tok_index = 0;
    double invH = 1.0 / 4, invHv = 1.0 / 32;
    int seq = 0;
    // promotion copy thread: RAM slot -> pinned staging (memcpy) -> VRAM slot (async DMA on stc)
    std::thread pc_th;
    std::mutex pc_mu;
    std::condition_variable pc_cv;
    std::deque<int> pc_q;
    bool pc_stop = false;
    uint8_t *pc_stage[2] = {nullptr, nullptr};
    cudaEvent_t pc_ev[2] = {nullptr, nullptr};
    bool pc_used[2] = {false, false};
    // GPU DVFS keep-alive: a 1-warp spin kernel on a low-priority stream while generating
    std::thread ka_th;
    std::atomic<bool> ka_stop{false};
    std::atomic<double> ka_last{0.0};
    cudaStream_t st_ka = nullptr;
    int clock_khz = 2000000;
    bool prof = false;
    bool fused = true;
    bool graphs = true;           // decode via one CUDA graph per layer (WDDM: one submission instead of ~12)
    int pf_limit_decode = 6;      // NVMe prefetch reads in flight during decode
    int l2_mode = 2, l2_o_mb = 4; // L2 prefetch of the next layer's attention weights (0 off, 1 QKV, 2 QKV + part of O)
    bool attn_f32 = true;
    int asplit = 32;  // decode attention: positions split over this many blocks per KV head (0: one block per KV head)
    float *d_apart = nullptr;
    // big prefill (layer-major over the whole prompt; routed experts streamed to the GPU through borrowed VRAM slots)
    int bigpf_min = 128;          // prompts of at least this many tokens take this path (0 = never); env SX_BIGPF. 128: T2 turns
                                  // of 291-457 tokens 32% faster than the 256-token chunks (which re-read the experts per chunk)
    int bigpf_stage = 24;         // staging slots of the stream; env SX_BIGSTG
    int atile = 2;                // prefill attention: 0 one block per token, 1 tiled FP32, 2 tensor cores (f16 Q, P), 3 tensor cores with
                                  // Q as two f16 parts (f32-accurate scores); env SX_ATILE
    bool use_mmq = true;          // big prefill: tiled dp4a matmul (gpu::mmq) for routed + shared experts; env SX_MMQ=0: batch-8 mmvq
    bool ram_reg = false;         // SX_REGRAM=1: register the RAM slots with CUDA. Off: WDDM caps GPU-visible host memory (~7.6 GB here, 860 slots) and exhausting it makes later CUDA allocations fail (OOM)
    int ram_nreg = 0;
    double t_ram_reg = 0;
    cudaEvent_t pev[4] = {nullptr, nullptr, nullptr, nullptr};  // big prefill phase-1 timing (with bev[0..1])
    bool vborrowed = false;       // VRAM expert slots lent to a big prefill: no promotions
    cudaStream_t stb = nullptr;   // H2D stream of the expert stream
    std::vector<cudaEvent_t> stg_ready, stg_free, stg_cs;  // stg_cs: copy start (timing: DMA busy time = cs -> ready)
    double bc_t_dma = 0;                                    // GPU-side time of the staging copies
    uint8_t *stg_base = nullptr;
    size_t stg_slot_bytes = 0;
    int nstg = 0;
    int *hb_ids = nullptr, *hb_pids = nullptr, *hb_rows = nullptr;
    float *hb_w = nullptr, *hb_roww = nullptr;
    uint8_t *hb_jl = nullptr;
    size_t bjl_cap = 0;
    std::unique_ptr<BItem[]> bitems;
    std::atomic<int> bc_freed{0};  // stream items whose staging slot release is recorded on the compute stream
    double bc_t_free = 0, bc_t_io = 0, bc_t_copy = 0;  // copy thread: waiting for a free staging slot / for the NVMe read / in the H2D calls
    cudaEvent_t bev[4] = {nullptr, nullptr, nullptr, nullptr};  // timing: attention start/end, routed experts start/end
    std::thread bc_th;
    std::mutex bc_mu;
    std::condition_variable bc_cv;
    std::deque<int> bc_q;
    bool bc_stop = false;
    int pf2_n = 8;                // with prefetch=2: predicted ranks prefetched for layer l+2         // attention projections with f32 activations (SX_ATTNF32=0: q8_1 activations as llama.cpp)
    cudaGraphExec_t gx[NL + 1] = {};
    int *d_state = nullptr;       // [pos, seq base] for graph replays
    int prof_level = 0;
    cudaEvent_t pa[NL], pb[NL];
    cudaEvent_t pk[16];
    double pk_acc[16] = {0};
    int pk_n = 0, pk_count = 0;
};

static void keepalive_loop(Engine *E) {
    cudaSetDevice(0);
    if (E->ka_lp >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << E->ka_lp);
    cudaEvent_t ev[2];
    // blocking-sync events: the thread sleeps in the driver instead of polling (it must not steal a worker core)
    for (auto &e : ev) cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync);
    const long long cycles = (long long)E->clock_khz * 1000LL * 300 / 1000000;  // ~300 us at full clock
    int i = 0;
    bool started[2] = {false, false};
    while (!E->ka_stop.load()) {
        if (sx_now() - E->ka_last.load() > 1.0) {
            Sleep(5);
            continue;
        }
        if (started[i]) {
            cudaEventSynchronize(ev[i]);
        }
        gpu::spin(cycles, E->st_ka);
        cudaEventRecord(ev[i], E->st_ka);
        cudaStreamQuery(E->st_ka);
        started[i] = true;
        i ^= 1;
    }
    cudaStreamSynchronize(E->st_ka);
    for (auto &e : ev) cudaEventDestroy(e);
}

// -------------------------------------------------------------------------------------------------------------
static void *dev_alloc(Engine &E, size_t n) {
    n = (n + 255) & ~(size_t)255;
    if (E.dense_used + n > E.dense_cap) {
        sx_log("[sx] dense arena overflow\n");
        abort();
    }
    void *p = E.dense + E.dense_used;
    E.dense_used += n;
    return p;
}

static void *host_mapped(size_t n, void **dev) {
    void *p = nullptr;
    CK(cudaHostAlloc(&p, n, cudaHostAllocMapped));
    memset(p, 0, n);
    CK(cudaHostGetDevicePointer(dev, p, 0));
    return p;
}
static void *host_pinned(size_t n) {
    void *p = nullptr;
    CK(cudaHostAlloc(&p, n, cudaHostAllocDefault));
    return p;
}

// synchronous unbuffered read of [off, off+size) into dst (any alignment) through a pinned staging buffer
static void read_region(Engine &E, uint64_t off, size_t size, uint8_t *dst_host, void *dst_dev, uint8_t *stage, size_t stage_bytes) {
    const uint32_t A = E.io->align();
    size_t done = 0;
    while (done < size) {
        const uint64_t o = off + done;
        const uint64_t ao = o & ~(uint64_t)(A - 1);
        const size_t skew = (size_t)(o - ao);
        size_t want = std::min(size - done, stage_bytes - A);
        size_t len = (skew + want + A - 1) & ~(size_t)(A - 1);
        if (ao + len > E.gg.file_size) len = (size_t)(((E.gg.file_size - ao) + A - 1) & ~(uint64_t)(A - 1));
        IoTicket tk;
        const size_t CH = 4u << 20;
        for (size_t c = 0; c < len; c += CH) E.io->submit(ao + c, (uint32_t)std::min(CH, len - c), stage + c, &tk, true);
        while (tk.pending.load() > 0) Sleep(0);
        if (tk.failed.load()) {
            sx_log("[sx] read failed at %llu\n", (unsigned long long)ao);
            abort();
        }
        if (dst_host) memcpy(dst_host + done, stage + skew, want);
        if (dst_dev) CK(cudaMemcpy((uint8_t *)dst_dev + done, stage + skew, want, cudaMemcpyHostToDevice));
        done += want;
    }
}

static const GGUFTensor *T_(Engine &E, const std::string &n) {
    const GGUFTensor *t = E.gg.find(n);
    if (!t) {
        sx_log("[sx] missing tensor %s\n", n.c_str());
        abort();
    }
    return t;
}

static void *upload_tensor(Engine &E, const std::string &name, uint8_t *stage, size_t sb) {
    const GGUFTensor *t = T_(E, name);
    void *d = dev_alloc(E, t->nbytes);
    read_region(E, t->offset, t->nbytes, nullptr, d, stage, sb);
    return d;
}

static JobList *make_static_list(Engine &E, const std::vector<MatJob> &jobs) {
    std::vector<uint8_t> buf(sizeof(JobList) + 64 * std::max(0, (int)jobs.size() - SX_MAXJ), 0);
    JobList *jl = (JobList *)buf.data();
    jl->n = (int)jobs.size();
    jl->total = 0;
    MatJob *J = jl->jobs;
    for (size_t i = 0; i < jobs.size(); i++) {
        J[i] = jobs[i];
        J[i].row0 = jl->total;
        jl->total += jobs[i].nrows;
    }
    JobList *d = (JobList *)dev_alloc(E, buf.size());
    CK(cudaMemcpy(d, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    return d;
}

static MatJob mj(const void *W, size_t rb, int type, int nrows, int ncols, const void *x, int xs, float *y, int ys, int ntok) {
    MatJob j{};
    j.W = (const uint8_t *)W;
    j.row_bytes = (int64_t)rb;
    j.type = type;
    j.nrows = nrows;
    j.nblk = ncols / 256;
    j.x = x;
    j.x_stride = xs;
    j.y = y;
    j.y_stride = ys;
    j.ntok = ntok;
    return j;
}

// ------------------------------- expert cache ---------------------------------------------------------------
static inline double key_after_use(double key, double t, double invH, double w) {
    const double tl = t * invH;
    const double s = key < -1e299 ? 0.0 : std::exp2(key - tl);
    return std::log2(s + w) + tl;
}

static inline const uint8_t *slot_gate(const Engine &E, const RSlot &s, int l) { return s.base + E.L[l].skew_gate; }
static inline const uint8_t *slot_up(const Engine &E, const RSlot &s, int l) { return s.base + GUR + E.L[l].skew_up; }
static inline const uint8_t *slot_down(const Engine &E, const RSlot &s, int l) { return s.base + 2 * GUR + E.L[l].skew_down; }

// find a RAM slot of class cls: free first, else evict the lowest-key ready, unpinned, unprotected slot
static int alloc_ram_slot(Engine &E, int cls) {
    auto &P = E.rs[cls];
    int best = -1;
    double bk = 1e300;
    bool bdone = false;
    const int scan = E.scan_aware ? E.scan_layer : -1;
    for (int i = 0; i < (int)P.size(); i++) {
        RSlot &s = P[i];
        if (s.state == 0) return i;
        if (s.state == 1 && s.tk.pending.load(std::memory_order_acquire) == 0) s.state = 2;
        if (s.state != 2 || s.pin > 0 || s.protect >= E.gstep) continue;
        const double k = E.ex[s.owner].key;
        const bool done = scan >= 0 && s.owner / NE < scan;
        if ((done && !bdone) || (done == bdone && k < bk)) {
            bk = k;
            best = i;
            bdone = done;
        }
    }
    if (best >= 0) {
        RSlot &s = P[best];
        E.ex[s.owner].ram = -1;
        s.owner = -1;
        s.state = 0;
        s.prefetched = false;
    }
    return best;
}

static void issue_expert_read(Engine &E, int id, int si, bool demand) {
    const int l = id / NE, e = id % NE;
    const LayerW &W = E.L[l];
    RSlot &s = E.rs[W.cls][si];
    s.owner = id;
    s.state = 1;
    s.tk.failed = 0;
    E.ex[id].ram = si;
    struct R { uint64_t off; size_t size; int skew; uint8_t *dst; } regs[3] = {
        {W.off_gate + (uint64_t)e * GU_BYTES, GU_BYTES, W.skew_gate, s.base},
        {W.off_up + (uint64_t)e * GU_BYTES, GU_BYTES, W.skew_up, s.base + GUR},
        {W.off_down + (uint64_t)e * W.sz_down, W.sz_down, W.skew_down, s.base + 2 * GUR}};
    const size_t CH = (size_t)E.cfg.io_chunk_kib << 10;
    size_t total = 0;
    for (auto &r : regs) {
        const uint64_t ao = r.off - (uint64_t)r.skew;
        size_t len = r.size + (r.skew ? 4096 : 0);
        if (ao + len > E.gg.file_size) len = (size_t)(((E.gg.file_size - ao) + 4095) & ~(uint64_t)4095);
        for (size_t c = 0; c < len; c += CH) E.io->submit(ao + c, (uint32_t)std::min(CH, len - c), r.dst + c, &s.tk, demand);
        total += len;
    }
    if (demand) E.S.bytes_demand += total;
    else E.S.bytes_prefetch += total;
}

// make sure expert id is RAM-resident or loading; returns its slot (or -1 if no slot could be found)
static int ensure_ram(Engine &E, int id, bool demand, int64_t protect) {
    Expert &x = E.ex[id];
    const int cls = E.L[id / NE].cls;
    if (x.ram >= 0) {
        RSlot &s = E.rs[cls][x.ram];
        if (s.state == 1 && demand) E.io->promote(&s.tk);
        if (protect > s.protect) s.protect = protect;
        return x.ram;
    }
    const int si = alloc_ram_slot(E, cls);
    if (si < 0) return -1;
    issue_expert_read(E, id, si, demand);
    RSlot &s = E.rs[cls][si];
    s.protect = protect;
    s.prefetched = !demand;
    return si;
}

// elastic RAM cache (see Engine::ram_low); called between layers / tokens, never touches pinned, loading or protected slots
static void ram_elastic(Engine &E) {
    if (E.ram_low <= 0 || !E.ram_mem) return;
    const double t = now();
    if (t - E.ram_check_t < 0.1) return;
    E.ram_check_t = t;
    MEMORYSTATUSEX ms{sizeof(ms)};
    GlobalMemoryStatusEx(&ms);
    const int64_t avail = (int64_t)ms.ullAvailPhys;
    if (avail < E.ram_low) {
        struct C { double k; int c, i; };
        std::vector<C> cand;
        for (int c = 0; c < 2; c++)
            for (int i = 0; i < (int)E.rs[c].size(); i++) {
                RSlot &s = E.rs[c][i];
                if (s.state == 1 && s.tk.pending.load(std::memory_order_acquire) == 0) s.state = 2;
                if (s.state == 0) cand.push_back({-1e300, c, i});
                else if (s.state == 2 && s.pin == 0 && s.protect < E.gstep) cand.push_back({E.ex[s.owner].key, c, i});
            }
        std::sort(cand.begin(), cand.end(), [](const C &a, const C &b) { return a.k < b.k; });
        int64_t need = E.ram_target - avail;
        int n = 0;
        for (const C &x : cand) {
            if (need <= 0) break;
            if ((int)E.rs[x.c].size() - E.ram_given[x.c] <= E.ram_floor) continue;
            RSlot &s = E.rs[x.c][x.i];
            if (s.owner >= 0) {
                E.ex[s.owner].ram = -1;
                s.owner = -1;
            }
            s.state = 3;
            s.prefetched = false;
            if (s.reg) {
                cudaHostUnregister(s.base);
                s.reg = false;
                E.ram_nreg--;
            }
            VirtualUnlock(s.base, E.rslot_bytes[x.c]);
            VirtualFree(s.base, E.rslot_bytes[x.c], MEM_DECOMMIT);
            E.ram_given[x.c]++;
            need -= (int64_t)E.rslot_bytes[x.c];
            n++;
        }
        if (n) {
            E.ram_shrink_t = t;
            E.S.ram_shrinks++;
            E.S.ram_slots_released += n;
            if (E.cfg.verbose) sx_log("[sx] low memory (%.2f GiB available): %d expert slots given back\n", avail / 1073741824.0, n);
        }
    } else if (E.ram_given[0] + E.ram_given[1] > 0 && t - E.ram_shrink_t > 10.0 && avail > E.ram_regrow) {
        int64_t room = std::min<int64_t>(avail - E.ram_regrow, 1ll << 30);  // at most 1 GiB per check
        int n = 0;
        for (int c = 0, guard = 0; room > 0 && guard < 2 * (int)E.rs[0].size(); c ^= 1, guard++) {
            if (E.ram_given[c] == 0) {
                if (E.ram_given[c ^ 1] == 0) break;
                continue;
            }
            for (auto &s : E.rs[c]) {
                if (s.state != 3) continue;
                if (!VirtualAlloc(s.base, E.rslot_bytes[c], MEM_COMMIT, PAGE_READWRITE)) {
                    room = 0;
                    break;
                }
                VirtualLock(s.base, E.rslot_bytes[c]);
                if (E.ram_reg) {
                    if (cudaHostRegister(s.base, E.rslot_bytes[c], cudaHostRegisterDefault) == cudaSuccess) {
                        s.reg = true;
                        E.ram_nreg++;
                    } else
                        cudaGetLastError();
                }
                s.state = 0;
                E.ram_given[c]--;
                room -= (int64_t)E.rslot_bytes[c];
                n++;
                break;
            }
        }
        if (n) E.S.ram_slots_regrown += n;
    }
    E.S.ram_slots_active = (int64_t)(E.rs[0].size() + E.rs[1].size()) - E.ram_given[0] - E.ram_given[1];
}

static void promotions_poll(Engine &E);

static bool vram_query(Engine &E, int64_t &budget, int64_t &usage) {
    if (!E.dxgi) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO qi{};
    if (FAILED(((IDXGIAdapter3 *)E.dxgi)->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &qi))) return false;
    budget = (int64_t)qi.Budget;
    usage = (int64_t)qi.CurrentUsage;
    E.S.vram_budget_mib = budget >> 20;
    E.S.vram_usage_mib = usage >> 20;
    return true;
}

static void vram_set_slot(Engine &E, int idx, uint8_t *p) {
    VSlotH &v = E.vs[idx];
    v.base = p;
    v.dead = false;
    v.busy = 0;
    v.owner = -1;
    VSlot &d = E.hv_slots[idx];
    d.gate = p;
    d.up = p + GU_BYTES;
    d.down = p + 2 * GU_BYTES;
    d.pad = nullptr;
}

// between tokens (GPU idle but for promotions): over the budget -> free the coldest chunks; well under it -> take one back
static void vram_elastic(Engine &E) {
    if (!E.velastic || E.vchunks.empty() || E.vborrowed) return;
    const double t = now();
    if (t - E.vram_check_t < 0.2) return;
    E.vram_check_t = t;
    int64_t budget = 0, usage = 0;
    if (!vram_query(E, budget, usage)) return;
    if (usage > budget - E.vram_lo) {
        int64_t need = usage - (budget - E.vram_hi);
        for (;;) {  // promotions in flight write into VRAM slots: let them land first
            promotions_poll(E);
            bool busy = false;
            for (auto &P : E.promo) busy |= P.stage.load() != 0;
            if (!busy) break;
            Sleep(0);
        }
        std::vector<std::pair<double, int>> cand;  // coldest first: mean long-term score of the experts held, empty = coldest
        for (int k = 0; k < (int)E.vchunks.size(); k++) {
            const Engine::VChunk &c = E.vchunks[k];
            if (!c.live) continue;
            double sc = 0;
            for (int j = 0; j < c.n; j++) {
                const VSlotH &v = E.vs[c.first + j];
                sc += v.owner >= 0 ? std::max(-1e6, E.ex[v.owner].vkey) : -1e6;
            }
            cand.push_back({sc / c.n, k});
        }
        std::sort(cand.begin(), cand.end());
        std::vector<int> rel;
        for (const auto &x : cand) {
            if (need <= 0) break;
            Engine::VChunk &c = E.vchunks[x.second];
            for (int j = 0; j < c.n; j++) {
                VSlotH &v = E.vs[c.first + j];
                if (v.owner >= 0) {  // dropped: it is still in RAM or comes back from NVMe
                    gpu::set_int(E.d_vtab + v.owner, -1, E.st);
                    E.vtab_h[v.owner] = -1;
                    E.ex[v.owner].vram = -1;
                    v.owner = -1;
                }
                v.dead = true;
            }
            rel.push_back(x.second);
            need -= (int64_t)c.bytes;
        }
        if (!rel.empty()) {
            CK(cudaDeviceSynchronize());
            int n = 0;
            for (int k : rel) {
                Engine::VChunk &c = E.vchunks[k];
                cudaFree(c.mem);
                c.mem = nullptr;
                c.live = false;
                E.vram_bytes -= c.bytes;
                n += c.n;
            }
            E.vram_shrink_t = t;
            E.S.vram_shrinks++;
            E.S.vram_slots_released += n;
            if (E.cfg.verbose)
                sx_log("[sx] over the video memory budget (usage %lld MiB, budget %lld MiB): %d VRAM expert slots freed\n",
                       (long long)(usage >> 20), (long long)(budget >> 20), n);
        }
    } else if (t - E.vram_shrink_t > 15.0) {
        for (Engine::VChunk &c : E.vchunks) {
            if (c.live) continue;
            if (budget - usage < (int64_t)c.bytes + E.vram_regrow) break;
            if (cudaMalloc((void **)&c.mem, c.bytes) != cudaSuccess) {
                cudaGetLastError();
                c.mem = nullptr;
                break;
            }
            c.live = true;
            for (int j = 0; j < c.n; j++) vram_set_slot(E, c.first + j, c.mem + (size_t)j * E.vslot_b[c.cls]);
            CK(cudaMemcpy(E.d_vslots + c.first, E.hv_slots.data() + c.first, c.n * sizeof(VSlot), cudaMemcpyHostToDevice));
            E.vram_bytes += c.bytes;
            E.S.vram_slots_regrown += c.n;
            break;  // one chunk per check
        }
    }
    int live = 0;
    for (const auto &v : E.vs) live += !v.dead;
    E.S.vram_slots_active = live;
    E.S.vram_cache_gib = E.vram_bytes / 1073741824.0;
}

// ------------------------------- CPU expert work --------------------------------------------------------------
static void cpu_work(Engine &E, int tid, int nth) {
    const int nj = E.njobs;
    float *const gu_rows = E.gu_rows;
    float *const yo = E.y_out;
    int spins = 0;
    while (E.jobs_left.load(std::memory_order_acquire) > 0) {
        bool did = false;
        for (int q = 0; q < nj && !did; q++) {
            CJob &J = E.jobs[(q + tid) % nj];
            if (!J.ready.load(std::memory_order_acquire)) {
                if (J.tk && J.tk->pending.load(std::memory_order_acquire) == 0) {
                    if (J.ready.exchange(1) == 0) J.t_ready = now();
                } else
                    continue;
            }
            int c;
            if (J.gu_next.load(std::memory_order_relaxed) < NGU && (c = J.gu_next.fetch_add(1)) < NGU) {
                const int r0 = c * GU_CH;
                const bool up = r0 >= NFF;
                const int rr = up ? r0 - NFF : r0;
                cpu_gemv_q4k(up ? J.up : J.gate, 2304, rr, rr + GU_CH, J.xin, J.ntok, gu_rows + (size_t)J.r0 * 2 * NFF + (up ? NFF : 0), 2 * NFF);
                if (J.gu_done.fetch_add(1, std::memory_order_acq_rel) + 1 == NGU) {
                    for (int t = 0; t < J.ntok; t++) cpu_swiglu_q8(gu_rows + (size_t)(J.r0 + t) * 2 * NFF, NFF, E.hq_rows[J.r0 + t]);
                    J.act_ready.store(1, std::memory_order_release);
                }
                did = true;
            } else if (J.act_ready.load(std::memory_order_acquire) && J.dn_next.load(std::memory_order_relaxed) < NDN &&
                       (c = J.dn_next.fetch_add(1)) < NDN) {
                const int r0 = c * DN_CH;
                if (J.down_type == SX_Q6_K) cpu_gemv_q6k(J.down, J.down_rb, r0, r0 + DN_CH, J.hin, J.ntok, yo + (size_t)J.r0 * D, D);
                else cpu_gemv_q4k(J.down, J.down_rb, r0, r0 + DN_CH, J.hin, J.ntok, yo + (size_t)J.r0 * D, D);
                if (J.dn_done.fetch_add(1, std::memory_order_acq_rel) + 1 == NDN) E.jobs_left.fetch_sub(1, std::memory_order_acq_rel);
                did = true;
            }
        }
        if (!did) {
            _mm_pause();
            if (++spins > 64) {
                spins = 0;
                SwitchToThread();
            }
        }
    }
}

static void run_cpu_jobs(Engine &E) {
    if (E.njobs == 0) return;
    E.jobs_left.store(E.njobs, std::memory_order_release);
    const double t0 = now();
    E.pool->run([&E](int tid, int nth) { cpu_work(E, tid, nth); });
    E.S.t_cpu += now() - t0;
}

static void setup_job(Engine &E, CJob &J, int id, int k, int r0, int ntok) {
    const int l = id / NE;
    const LayerW &W = E.L[l];
    J.id = id;
    J.k = k;
    J.r0 = r0;
    J.ntok = ntok;
    J.cls = W.cls;
    J.slot = E.ex[id].ram;
    RSlot &s = E.rs[W.cls][J.slot];
    s.pin++;
    J.gate = slot_gate(E, s, l);
    J.up = slot_up(E, s, l);
    J.down = slot_down(E, s, l);
    J.down_type = W.down_type;
    J.down_rb = W.down_rb;
    const bool loaded = s.state == 2 || (s.state == 1 && s.tk.pending.load(std::memory_order_acquire) == 0);
    if (loaded) s.state = 2;
    J.tk = loaded ? nullptr : &s.tk;
    J.ready.store(loaded ? 1 : 0);
    J.gu_next = 0;
    J.gu_done = 0;
    J.dn_next = 0;
    J.dn_done = 0;
    J.act_ready = 0;
    J.t_ready = 0;
}

static void release_jobs(Engine &E) {
    for (int j = 0; j < E.njobs; j++) {
        CJob &J = E.jobs[j];
        RSlot &s = E.rs[J.cls][J.slot];
        if (s.tk.failed.load()) {
            sx_log("[sx] NVMe read of expert %d failed\n", J.id);
            abort();
        }
        s.state = 2;
        s.pin--;
    }
    E.njobs = 0;
}

// ------------------------------- VRAM promotions --------------------------------------------------------------
static void promo_copy_loop(Engine *E) {
    cudaSetDevice(0);
    if (E->pc_lp >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << E->pc_lp);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    int b = 0;
    for (;;) {
        int idx;
        {
            std::unique_lock<std::mutex> lk(E->pc_mu);
            E->pc_cv.wait(lk, [&] { return E->pc_stop || !E->pc_q.empty(); });
            if (E->pc_q.empty()) return;
            idx = E->pc_q.front();
            E->pc_q.pop_front();
        }
        Promo &P = E->promo[idx];
        if (E->pc_used[b]) cudaEventSynchronize(E->pc_ev[b]);
        uint8_t *st = E->pc_stage[b];
        size_t off = 0;
        for (int q = 0; q < 3; q++) {
            memcpy(st + off, P.src[q], P.len[q]);
            off += P.len[q];
        }
        cudaStreamWaitEvent(E->stc, P.ev_free, 0);
        cudaMemcpyAsync(P.dst, st, off, cudaMemcpyHostToDevice, E->stc);
        cudaEventRecord(E->pc_ev[b], E->stc);
        cudaEventRecord(P.ev_done, E->stc);
        cudaStreamQuery(E->stc);
        E->pc_used[b] = true;
        b ^= 1;
        P.stage.store(2, std::memory_order_release);
    }
}

static void promotions_poll(Engine &E) {
    for (auto &P : E.promo) {
        if (P.stage.load(std::memory_order_acquire) != 2) continue;
        if (cudaEventQuery(P.ev_done) != cudaSuccess) continue;
        // upload finished: commit the VRAM table entry in stream order, release the RAM copy (exclusive tiers)
        const int l = P.id / NE;
        gpu::set_int(E.d_vtab + P.id, P.vslot, E.st);
        E.vtab_h[P.id] = P.vslot;
        E.ex[P.id].vram = P.vslot;
        E.vs[P.vslot].owner = P.id;
        E.vs[P.vslot].busy = 0;
        RSlot &s = E.rs[E.L[l].cls][P.rslot];
        s.pin--;
        if (s.pin == 0 && s.owner == P.id) {
            E.ex[P.id].ram = -1;
            s.owner = -1;
            s.state = 0;
        }
        P.stage = 0;
        E.S.promotions++;
    }
}

// big-prefill stream: RAM slot -> VRAM staging slot (pageable H2D: the call returns once the source is consumed)
static void big_copy_loop(Engine *E) {
    cudaSetDevice(0);
    if (E->pc_lp >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << E->pc_lp);  // promotions are off meanwhile
    for (;;) {
        int i;
        {
            std::unique_lock<std::mutex> lk(E->bc_mu);
            E->bc_cv.wait(lk, [&] { return E->bc_stop || !E->bc_q.empty(); });
            if (E->bc_q.empty()) return;
            i = E->bc_q.front();
            E->bc_q.pop_front();
        }
        BItem &B = E->bitems[i];
        const int K = E->nstg;
        // the previous user of this staging slot (item i-K) must have its release recorded on the compute stream
        const double t0 = now();
        while (E->bc_freed.load(std::memory_order_acquire) < i - K + 1) SwitchToThread();
        if (i >= K) {
            cudaStreamWaitEvent(E->stb, E->stg_free[B.stg], 0);
            float ms = 0;  // copy time of item i-K (its events are reused now; done long ago in stream order)
            cudaEventSynchronize(E->stg_ready[B.stg]);
            if (cudaEventElapsedTime(&ms, E->stg_cs[B.stg], E->stg_ready[B.stg]) == cudaSuccess) E->bc_t_dma += ms * 1e-3;
        }
        const int l = B.id / NE;
        const LayerW &W = E->L[l];
        RSlot &rs = E->rs[W.cls][B.rslot];
        const double t1 = now();
        while (rs.tk.pending.load(std::memory_order_acquire) > 0) SwitchToThread();
        const double t2 = now();
        if (rs.tk.failed.load()) {
            B.enq.store(-1, std::memory_order_release);
            continue;
        }
        uint8_t *dst = E->stg_base + (size_t)B.stg * E->stg_slot_bytes;
        cudaEventRecord(E->stg_cs[B.stg], E->stb);
        cudaMemcpyAsync(dst, slot_gate(*E, rs, l), GU_BYTES, cudaMemcpyHostToDevice, E->stb);
        cudaMemcpyAsync(dst + GU_BYTES, slot_up(*E, rs, l), GU_BYTES, cudaMemcpyHostToDevice, E->stb);
        cudaMemcpyAsync(dst + 2 * GU_BYTES, slot_down(*E, rs, l), W.sz_down, cudaMemcpyHostToDevice, E->stb);
        cudaEventRecord(E->stg_ready[B.stg], E->stb);
        cudaStreamQuery(E->stb);
        const double t3 = now();
        E->bc_t_free += t1 - t0;
        E->bc_t_io += t2 - t1;
        E->bc_t_copy += t3 - t2;
        B.enq.store(1, std::memory_order_release);
    }
}

static int vram_free_slots(const Engine &E) {
    int n = 0;
    for (const auto &v : E.vs) n += v.owner < 0 && !v.busy && !v.dead;
    return n;
}

static void promotions_issue(Engine &E, int budget) {
    if (E.vs.empty() || budget <= 0 || E.vborrowed) return;
    for (int b = 0; b < budget; b++) {
        Promo *P = nullptr;
        for (auto &p : E.promo)
            if (p.stage.load() == 0) {
                P = &p;
                break;
            }
        if (!P) return;
        // best RAM-resident candidate (ready, not in VRAM)
        int best = -1;
        double bk = -1e300;
        for (int c = 0; c < 2; c++)
            for (auto &s : E.rs[c]) {
                if (s.state != 2 || s.owner < 0 || E.ex[s.owner].vram != -1) continue;
                const double k = E.ex[s.owner].vkey;
                if (k > bk) {
                    bk = k;
                    best = s.owner;
                }
            }
        if (best < 0) return;
        const int cls = E.L[best / NE].cls;
        // VRAM victim of that class: free slot first, else the lowest key (must be clearly colder)
        int vsl = -1;
        double vk = 1e300;
        for (int i = 0; i < (int)E.vs.size(); i++) {
            const VSlotH &v = E.vs[i];
            if (v.cls != cls || v.busy || v.dead) continue;
            if (v.owner < 0) {
                vsl = i;
                vk = -1e301;
                break;
            }
            const double k = E.ex[v.owner].vkey;
            if (k < vk) {
                vk = k;
                vsl = i;
            }
        }
        if (vsl < 0) return;
        if (E.vs[vsl].owner >= 0 && !(bk > vk + 0.5)) return;  // hysteresis: ~1.4x the CRF score
        VSlotH &v = E.vs[vsl];
        if (v.owner >= 0) {  // demote (dropped; it can come back from NVMe)
            gpu::set_int(E.d_vtab + v.owner, -1, E.st);
            E.vtab_h[v.owner] = -1;
            E.ex[v.owner].vram = -1;
            v.owner = -1;
        }
        v.busy = 1;
        const int l = best / NE;
        const LayerW &W = E.L[l];
        RSlot &s = E.rs[cls][E.ex[best].ram];
        s.pin++;
        P->id = best;
        P->vslot = vsl;
        P->rslot = E.ex[best].ram;
        CK(cudaEventRecord(P->ev_free, E.st));
        P->src[0] = slot_gate(E, s, l);
        P->src[1] = slot_up(E, s, l);
        P->src[2] = slot_down(E, s, l);
        P->len[0] = GU_BYTES;
        P->len[1] = GU_BYTES;
        P->len[2] = W.sz_down;
        P->dst = v.base;
        P->stage.store(1);
        {
            std::lock_guard<std::mutex> lk(E.pc_mu);
            E.pc_q.push_back((int)(P - E.promo.data()));
        }
        E.pc_cv.notify_one();
        // the RAM slot stays pinned until the copy is done; mark the expert so it is not promoted twice
        E.ex[best].vram = -2;
    }
}

// ------------------------------- decode -------------------------------------------------------------------
static void embed_to(Engine &E, int token, float *host_out) { cpu_dequant_q4k_row(E.tok_embd + (size_t)token * E.tok_rb, D, host_out); }

static void enqueue_front_decode(Engine &E, int l) {
    const LayerW &W = E.L[l];
    cudaStream_t s = E.st;
    const size_t kvoff = (size_t)l * E.ctx * KVD;
    const bool PKL = E.prof_level >= 2 && l == 20;
    if (PKL) cudaEventRecord(E.pk[0], s);
    if (E.prof) cudaEventRecord(E.pa[l], s);
    const bool p1 = E.cfg.prefetch >= 1 && l + 1 < NL, p2 = E.cfg.prefetch >= 2 && l + 2 < NL;
    if (E.fused) {
        gpu::norm_q8(E.d_h, nullptr, EPS, W.attn_norm, E.d_xn, E.d_xq, nullptr, nullptr, nullptr, nullptr, s);
        if (PKL) cudaEventRecord(E.pk[1], s);
        if (PKL) cudaEventRecord(E.pk[2], s);
        if (E.attn_f32) gpu::gemv_fx(W.fx_qkv, s);
        else gpu::mmvq_wn(W.jl_qkv, QKVD, 16, s);
        if (PKL) cudaEventRecord(E.pk[3], s);
        if (E.asplit > 0)
            gpu::attn_split(E.d_qkv, E.kc + kvoff, E.vc + kvoff, E.d_xq, NH, NKV, E.pos, nullptr, E.theta_scale, E.attn_scale, E.d_apart,
                            E.asplit, s, E.attn_f32 ? E.d_att : nullptr);
        else
            gpu::attn_fused(E.d_qkv, E.kc + kvoff, E.vc + kvoff, E.d_xq, NH, NKV, E.pos, nullptr, E.theta_scale, E.attn_scale, s,
                            E.attn_f32 ? E.d_att : nullptr);
        if (PKL) cudaEventRecord(E.pk[4], s);
        if (PKL) cudaEventRecord(E.pk[5], s);
        if (PKL) cudaEventRecord(E.pk[6], s);
        if (E.attn_f32) gpu::gemv_fx(W.fx_o, s);
        else gpu::mmvq_wn(W.jl_o, D, 32, s);
        if (PKL) cudaEventRecord(E.pk[7], s);
        gpu::norm_q8(E.d_h, E.d_o, EPS, W.post_norm, E.d_xn2, E.d_xq2, p1 ? E.L[l + 1].post_norm : nullptr, E.d_xp1,
                     p2 ? E.L[l + 2].post_norm : nullptr, E.d_xp2, s);
        if (PKL) cudaEventRecord(E.pk[8], s);
        if (PKL) cudaEventRecord(E.pk[9], s);
        gpu::gemv_f32_2(W.router, E.d_xn2, E.d_rl, p1 ? E.L[l + 1].router : nullptr, E.d_xp1, E.d_rl + NE, NE, D, s);
        if (p2) gpu::gemv_f32(E.L[l + 2].router, E.d_xp2, E.d_rl + 2 * NE, NE, D, 1, NE, s);
        if (PKL) cudaEventRecord(E.pk[10], s);
    } else {
    gpu::residual_norm(E.d_h, nullptr, D, 1, EPS, W.attn_norm, E.d_xn, nullptr, nullptr, nullptr, nullptr, s);
    if (PKL) cudaEventRecord(E.pk[1], s);
    gpu::quantize_q8_1(E.d_xn, E.d_xq, D, 1, nullptr, s);
    if (PKL) cudaEventRecord(E.pk[2], s);
    if (E.attn_f32) gpu::gemv_fx(W.fx_qkv, s);
    else gpu::mmvq(W.jl_qkv, QKVD, 1, s);
    if (PKL) cudaEventRecord(E.pk[3], s);
    gpu::rope_store(E.d_qkv, E.kc + kvoff, E.vc + kvoff, NH, NKV, HD, E.pos, 1, QKVD, E.theta_scale, s);
    if (PKL) cudaEventRecord(E.pk[4], s);
    gpu::attention(E.d_qkv, E.kc + kvoff, E.vc + kvoff, E.d_att, NH, NKV, HD, E.pos, 1, QKVD, E.attn_scale, s);
    if (PKL) cudaEventRecord(E.pk[5], s);
    gpu::quantize_q8_1(E.d_att, E.d_xq, QDIM, 1, nullptr, s);
    if (PKL) cudaEventRecord(E.pk[6], s);
    if (E.attn_f32) gpu::gemv_fx(W.fx_o, s);
    else gpu::mmvq(W.jl_o, D, 1, s);
    if (PKL) cudaEventRecord(E.pk[7], s);
    gpu::residual_norm(E.d_h, E.d_o, D, 1, EPS, W.post_norm, E.d_xn2, p1 ? E.L[l + 1].post_norm : nullptr, E.d_xp1,
                       p2 ? E.L[l + 2].post_norm : nullptr, E.d_xp2, s);
    if (PKL) cudaEventRecord(E.pk[8], s);
    gpu::quantize_q8_1(E.d_xn2, E.d_xq2, D, 1, nullptr, s);
    if (PKL) cudaEventRecord(E.pk[9], s);
    gpu::gemv_f32(W.router, E.d_xn2, E.d_rl, NE, D, 1, NE, s);
    if (p1) gpu::gemv_f32(E.L[l + 1].router, E.d_xp1, E.d_rl + NE, NE, D, 1, NE, s);
    if (p2) gpu::gemv_f32(E.L[l + 2].router, E.d_xp2, E.d_rl + 2 * NE, NE, D, 1, NE, s);
    if (PKL) cudaEventRecord(E.pk[10], s);
    }
    RouteArgs a{};
    a.logits = E.d_rl;
    a.bias = W.bias;
    a.pl1 = p1 ? E.d_rl + NE : nullptr;
    a.pb1 = p1 ? E.L[l + 1].bias : nullptr;
    a.pl2 = p2 ? E.d_rl + 2 * NE : nullptr;
    a.pb2 = p2 ? E.L[l + 2].bias : nullptr;
    a.vram_tab = E.d_vtab + l * NE;
    a.slots = E.d_vslots;
    a.down_type = W.down_type;
    a.down_row_bytes = (int64_t)W.down_rb;
    a.sh_gate = W.sh_gate;
    a.sh_up = W.sh_up;
    a.sh_down = W.sh_down;
    a.xq = E.d_xq2;
    a.gu = E.d_gu;
    a.hq = E.d_hq;
    a.ys = E.d_ys;
    a.jl_gu = E.d_jl_gu;
    a.jl_dn = E.d_jl_dn;
    a.dev_out = E.d_route + l;
    a.host_out = E.h_route_d + l;
    a.seq = ++E.seq;
    a.allow_gpu = E.vs.empty() ? 0 : 1;
    gpu::route_decode(a, E.h_xq_d + (size_t)l * XQ_BYTES, s);
    if (PKL) cudaEventRecord(E.pk[11], s);
    if (E.prof) cudaEventRecord(E.pb[l], s);
    if (E.fused) gpu::mmvq_wn(E.d_jl_gu, 2 * NFF * (NK + 1), 16, s);
    else gpu::mmvq(E.d_jl_gu, 2 * NFF * (NK + 1), 1, s);
    if (PKL) cudaEventRecord(E.pk[12], s);
    gpu::swiglu_q8(E.d_gu, E.d_hq, NFF, NK + 1, E.d_route + l, s);
    if (PKL) cudaEventRecord(E.pk[13], s);
    if (E.fused) gpu::mmvq_wn(E.d_jl_dn, D * (NK + 1), 5, s);
    else gpu::mmvq(E.d_jl_dn, D * (NK + 1), 1, s);
    if (PKL) cudaEventRecord(E.pk[14], s);
    cudaStreamQuery(s);  // flush the WDDM queue
}

// body of the per-layer decode graph: [combine of layer l-1] + attention block + routing + shared/VRAM experts of layer l
static void enqueue_layer_graph(Engine &E, int l) {
    cudaStream_t s = E.st;
    if (l > 0) gpu::moe_combine(E.d_h, E.d_ys, E.h_y_d, E.d_route + (l - 1), D, s);
    if (l == NL) {  // output head
        gpu::norm_q8(E.d_h, nullptr, EPS, E.out_norm, nullptr, E.d_xq, nullptr, nullptr, nullptr, nullptr, s);
        gpu::mmvq_wn(E.d_jl_out, NV, 16, s);
        gpu::argmax(E.d_logits, NV, E.h_tok_d, s);
        return;
    }
    const LayerW &W = E.L[l];
    const size_t kvoff = (size_t)l * E.ctx * KVD;
    const bool p1 = E.cfg.prefetch >= 1 && l + 1 < NL, p2 = E.cfg.prefetch >= 2 && l + 2 < NL;
    gpu::norm_q8(E.d_h, nullptr, EPS, W.attn_norm, E.d_xn, E.d_xq, nullptr, nullptr, nullptr, nullptr, s);
    if (E.attn_f32) gpu::gemv_fx(W.fx_qkv, s);
    else gpu::mmvq_wn(W.jl_qkv, QKVD, 16, s);
    if (E.asplit > 0)
        gpu::attn_split(E.d_qkv, E.kc + kvoff, E.vc + kvoff, E.d_xq, NH, NKV, 0, E.d_state, E.theta_scale, E.attn_scale, E.d_apart, E.asplit,
                        s, E.attn_f32 ? E.d_att : nullptr);
    else
        gpu::attn_fused(E.d_qkv, E.kc + kvoff, E.vc + kvoff, E.d_xq, NH, NKV, 0, E.d_state, E.theta_scale, E.attn_scale, s,
                        E.attn_f32 ? E.d_att : nullptr);
    if (E.attn_f32) gpu::gemv_fx(W.fx_o, s);
    else gpu::mmvq_wn(W.jl_o, D, 32, s);
    gpu::norm_q8(E.d_h, E.d_o, EPS, W.post_norm, E.d_xn2, E.d_xq2, p1 ? E.L[l + 1].post_norm : nullptr, E.d_xp1,
                 p2 ? E.L[l + 2].post_norm : nullptr, E.d_xp2, s);
    gpu::gemv_f32_2(W.router, E.d_xn2, E.d_rl, p1 ? E.L[l + 1].router : nullptr, E.d_xp1, E.d_rl + NE, NE, D, s);
    if (p2) gpu::gemv_f32(E.L[l + 2].router, E.d_xp2, E.d_rl + 2 * NE, NE, D, 1, NE, s);
    RouteArgs a{};
    a.logits = E.d_rl;
    a.bias = W.bias;
    a.pl1 = p1 ? E.d_rl + NE : nullptr;
    a.pb1 = p1 ? E.L[l + 1].bias : nullptr;
    a.pl2 = p2 ? E.d_rl + 2 * NE : nullptr;
    a.pb2 = p2 ? E.L[l + 2].bias : nullptr;
    a.vram_tab = E.d_vtab + l * NE;
    a.slots = E.d_vslots;
    a.down_type = W.down_type;
    a.down_row_bytes = (int64_t)W.down_rb;
    a.sh_gate = W.sh_gate;
    a.sh_up = W.sh_up;
    a.sh_down = W.sh_down;
    a.xq = E.d_xq2;
    a.gu = E.d_gu;
    a.hq = E.d_hq;
    a.ys = E.d_ys;
    a.jl_gu = E.d_jl_gu;
    a.jl_dn = E.d_jl_dn;
    a.dev_out = E.d_route + l;
    a.host_out = E.h_route_d + l;
    a.seq = l + 1;
    a.dseq = E.d_state + 1;
    a.allow_gpu = E.vs.empty() ? 0 : 1;
    gpu::route_decode(a, E.h_xq_d + (size_t)l * XQ_BYTES, s);
    gpu::mmvq_wn(E.d_jl_gu, 2 * NFF * (NK + 1), 16, s);
    gpu::swiglu_q8(E.d_gu, E.d_hq, NFF, NK + 1, E.d_route + l, s);
    gpu::mmvq_wn(E.d_jl_dn, D * (NK + 1), 5, s);
    // the GPU idles while the CPU computes this layer's experts: pull the next layer's attention weights into L2
    if (E.l2_mode > 0 && l + 1 < NL) {
        const LayerW &N = E.L[l + 1];
        gpu::l2_prefetch(N.wq, (size_t)QDIM * 2304, s);
        gpu::l2_prefetch(N.wk, (size_t)KVD * 2304, s);
        gpu::l2_prefetch(N.wv, (size_t)KVD * N.wv_rb, s);
        if (E.l2_mode >= 2) gpu::l2_prefetch(N.wo, (size_t)E.l2_o_mb << 20, s);
    }
}

static bool build_graphs(Engine &E) {
    for (int l = 0; l <= NL; l++) {
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(E.st, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
        enqueue_layer_graph(E, l);
        if (cudaStreamEndCapture(E.st, &g) != cudaSuccess || !g) return false;
        if (cudaGraphInstantiate(&E.gx[l], g, 0) != cudaSuccess) return false;
        cudaGraphDestroy(g);
    }
    return true;
}

static int decode_impl(Engine &E, int token, float *logits_out) {
    if (E.pos >= E.ctx) {
        sx_log("[sx] context full (%d)\n", E.ctx);
        return -1;
    }
    ram_elastic(E);
    vram_elastic(E);
    const double t0 = now();
    E.io->pf_limit = E.pf_limit_decode;
    const int64_t bd0 = E.S.bytes_demand, bp0 = E.S.bytes_prefetch;
    embed_to(E, token, E.h_emb);
    CK(cudaMemcpyAsync(E.d_h, E.h_emb, D * 4, cudaMemcpyHostToDevice, E.st));
    const int64_t gbase = E.tok_index * NL;
    int16_t *tr = nullptr;
    if (E.cfg.trace) {
        E.trace.resize(E.trace.size() + NL * NK);
        tr = E.trace.data() + E.trace.size() - NL * NK;
    }
    int seqbase = 0;
    if (E.graphs) {
        seqbase = E.seq;
        E.seq += 64;
        gpu::set_state(E.d_state, E.pos, seqbase, E.st);
        CK(cudaGraphLaunch(E.gx[0], E.st));
        cudaStreamQuery(E.st);
    } else
        enqueue_front_decode(E, 0);
    int ppred[8];
    bool ppred_nr[8];
    bool have_pred = false;
    for (int l = 0; l < NL; l++) {
        E.gstep = gbase + l;
        const int want = E.graphs ? seqbase + l + 1 : E.seq;
        volatile int *sq = &E.h_route[l].seq;
        const double tw = now();
        while (*sq != want) {
            _mm_pause();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        E.S.t_gpu_wait += now() - tw;
        E.S.t_dec_gpu_wait += now() - tw;
        const double ts = now();
        const RouteOut &r = E.h_route[l];
        const LayerW &W = E.L[l];
        // CPU experts of this layer
        cpu_load_q8_1((const block_q8_1 *)(E.h_xq + (size_t)l * XQ_BYTES), D, E.xact_dec);
        if (have_pred)
            for (int i = 0; i < 8; i++) {
                bool hit = false;
                for (int k = 0; k < NK; k++) hit |= r.ids[k] == ppred[i];
                E.S.pred_tot[i]++;
                E.S.pred_hit[i] += hit;
                if (ppred_nr[i]) {
                    E.S.pred_nr_tot[i]++;
                    E.S.pred_nr_hit[i] += hit;
                }
            }
        have_pred = false;
        if (l + 1 < NL)
            for (int i = 0; i < 8; i++) {
                ppred[i] = r.pred[i];
                const Expert &px = E.ex[(l + 1) * NE + r.pred[i]];
                ppred_nr[i] = px.vram == -1 && px.ram < 0;
                have_pred = true;
            }
        E.njobs = 0;
        for (int k = 0; k < NK; k++) {
            const int id = l * NE + r.ids[k];
            if (tr) tr[l * NK + k] = (int16_t)r.ids[k];
            Expert &x = E.ex[id];
            x.key = key_after_use(x.key, (double)E.tok_index, E.invH, 1.0);
            x.vkey = key_after_use(x.vkey, (double)E.tok_index, E.invHv, 1.0);
            if ((r.gpu_mask >> k) & 1) {
                E.S.sel_vram++;
                continue;
            }
            if (x.ram >= 0) {
                RSlot &s = E.rs[W.cls][x.ram];
                if (s.state == 2 || s.tk.pending.load() == 0) E.S.sel_ram++;
                else E.S.sel_inflight++;
                if (s.prefetched) {
                    E.S.prefetch_used++;
                    E.S.dec_prefetch_used++;
                    s.prefetched = false;
                }
            } else
                E.S.sel_miss++;
            int si = ensure_ram(E, id, true, E.gstep);
            if (si < 0) {
                sx_log("[sx] no RAM slot available\n");
                abort();
            }
            CJob &J = E.jobs[E.njobs++];
            setup_job(E, J, id, k, k, 1);
            J.xin = E.dec_xin;
            J.hin = E.hin_ptrs.data() + k;
        }
        // prefetch the predicted experts of the next layers
        for (int q = 0; q < 16; q++) {
            const int pe = r.pred[q];
            if (pe < 0) continue;
            if (q >= 8 && q - 8 >= E.pf2_n) continue;  // layer l+2: only the most reliable predicted ranks
            const int pl = l + 1 + q / 8;
            if (pl >= NL) continue;
            const int pid = pl * NE + pe;
            const Expert &px = E.ex[pid];
            if (px.vram != -1 || px.ram >= 0) {
                if (px.ram >= 0) {
                    RSlot &s = E.rs[E.L[pl].cls][px.ram];
                    if (s.protect < gbase + pl) s.protect = gbase + pl;
                }
                continue;
            }
            if (ensure_ram(E, pid, false, gbase + pl) >= 0) {
                E.S.prefetch_issued++;
                E.S.dec_prefetch_issued++;
            }
        }
        E.y_out = E.h_y;
        const double tc = now();
        E.S.t_dec_setup += tc - ts;
        bool pend = false;
        for (int j = 0; j < E.njobs; j++) pend |= !E.jobs[j].ready.load();
        run_cpu_jobs(E);
        const double te = now();
        E.S.t_dec_cpu += te - tc;
        if (pend) {
            double mx = tc;
            for (int j = 0; j < E.njobs; j++) mx = std::max(mx, E.jobs[j].t_ready);
            E.S.t_dec_stall += mx - tc;
            E.S.dec_layers_stalled++;
        }
        release_jobs(E);
        if (E.graphs) {
            CK(cudaGraphLaunch(E.gx[l + 1], E.st));  // combine(l) + layer l+1 (or the output head)
            cudaStreamQuery(E.st);
        } else {
            gpu::moe_combine(E.d_h, E.d_ys, E.h_y_d, E.d_route + l, D, E.st);
            if (l + 1 < NL) enqueue_front_decode(E, l + 1);
        }
    }
    // output head
    const double th = now();
    if (!E.graphs) {
        if (E.fused) gpu::norm_q8(E.d_h, nullptr, EPS, E.out_norm, nullptr, E.d_xq, nullptr, nullptr, nullptr, nullptr, E.st);
        else {
            gpu::residual_norm(E.d_h, nullptr, D, 1, EPS, E.out_norm, E.d_xn, nullptr, nullptr, nullptr, nullptr, E.st);
            gpu::quantize_q8_1(E.d_xn, E.d_xq, D, 1, nullptr, E.st);
        }
        gpu::mmvq(E.d_jl_out, NV, 1, E.st);
        gpu::argmax(E.d_logits, NV, E.h_tok_d, E.st);
    }
    if (logits_out) CK(cudaMemcpyAsync(E.h_logits, E.d_logits, (size_t)NV * 4, cudaMemcpyDeviceToHost, E.st));
    promotions_poll(E);
    promotions_issue(E, vram_free_slots(E) > 0 ? std::max(E.cfg.promote_per_token, 16) : E.cfg.promote_per_token);
    CK(cudaStreamSynchronize(E.st));
    E.S.t_dec_head += now() - th;
    if (E.prof && !E.graphs)
        for (int l = 0; l < NL; l++) {
            float ms = 0;
            cudaEventElapsedTime(&ms, E.pa[l], E.pb[l]);
            E.S.t_gpu_front += ms * 1e-3;
        }
    if (E.prof_level >= 2 && !E.graphs) {
        for (int i = 0; i < 14; i++) {
            float ms = 0;
            cudaEventElapsedTime(&ms, E.pk[i], E.pk[i + 1]);
            E.pk_acc[i] += ms * 1e-3;
        }
        E.pk_count++;
    }
    E.S.dec_bytes_demand += E.S.bytes_demand - bd0;
    E.S.dec_bytes_prefetch += E.S.bytes_prefetch - bp0;
    if (logits_out) memcpy(logits_out, E.h_logits, (size_t)NV * 4);
    E.pos++;
    E.tok_index++;
    E.S.tokens_decoded++;
    E.S.t_decode += now() - t0;
    return *(volatile int *)E.h_tok;
}

// ------------------------------- prefill (batched) ------------------------------------------------------------
static int upload_list(Engine &E, int which, const std::vector<MatJob> &jobs, bool tiles = false) {  // returns rows (tiles)
    JobList *h = (JobList *)E.hp_jl[which];
    const size_t bytes = sizeof(JobList) + 64 * std::max(0, (int)jobs.size() - SX_MAXJ);
    if (bytes > E.jl_cap_bytes) {
        sx_log("[sx] job list overflow (%zu jobs)\n", jobs.size());
        abort();
    }
    h->n = (int)jobs.size();
    h->total = 0;
    for (size_t i = 0; i < jobs.size(); i++) {
        h->jobs[i] = jobs[i];
        h->jobs[i].row0 = h->total;
        h->total += tiles ? gpu::mmq_tiles(jobs[i].nrows, jobs[i].ntok) : jobs[i].nrows;
    }
    CK(cudaMemcpyAsync(E.p_jl[which], h, bytes, cudaMemcpyHostToDevice, E.st));
    return h->total;
}

// prefill attention of E.p_qkv (nt tokens at pos0..) over the layer's KV cache into E.p_att
static void prefill_attention(Engine &E, const uint16_t *kc, const uint16_t *vc, int pos0, int nt, cudaStream_t s) {
    if (E.atile >= 2) gpu::attention_mma(E.p_qkv, kc, vc, E.p_att, NH, NKV, pos0, nt, QKVD, E.attn_scale, E.atile == 3, s);
    else if (E.atile == 1) gpu::attention_tile(E.p_qkv, kc, vc, E.p_att, NH, NKV, pos0, nt, QKVD, E.attn_scale, s);
    else gpu::attention(E.p_qkv, kc, vc, E.p_att, NH, NKV, HD, pos0, nt, QKVD, E.attn_scale, s);
}

static void chunk_jobs(std::vector<MatJob> &v, const void *W, size_t rb, int type, int nrows, int ncols, const uint8_t *x, int xs_blocks,
                       float *y, int ys, int nt) {
    for (int c = 0; c < nt; c += 8) {
        const int n = std::min(8, nt - c);
        v.push_back(mj(W, rb, type, nrows, ncols, x + (size_t)c * xs_blocks * 36, xs_blocks, y + (size_t)c * ys, ys, n));
    }
}

// debug: SX_DUMP=<prefix> appends per-layer float32 dumps of the prefill hidden states (after attention, after the FFN) and
// router logits to <prefix>_mid.f32 / _out.f32 / _rl.f32 (precision analysis against the float64 reference)
static void dump_dev(const char *prefix, const char *suffix, const void *dptr, size_t bytes, cudaStream_t s) {
    std::vector<uint8_t> h(bytes);
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(h.data(), dptr, bytes, cudaMemcpyDeviceToHost));
    std::string fn = std::string(prefix) + suffix;
    FILE *f = fopen(fn.c_str(), "ab");
    if (f) {
        fwrite(h.data(), 1, bytes, f);
        fclose(f);
    }
}

static int prefill_chunk(Engine &E, const int *tokens, int nt, bool last, float *logits_out) {
    cudaStream_t s = E.st;
    static const char *dump = getenv("SX_DUMP");
    const int pos0 = E.pos;
    for (int t = 0; t < nt; t++) embed_to(E, tokens[t], E.hp_emb + (size_t)t * D);
    CK(cudaMemcpyAsync(E.p_h, E.hp_emb, (size_t)nt * D * 4, cudaMemcpyHostToDevice, s));
    const int64_t gbase = E.tok_index * NL;
    std::vector<MatJob> jv;
    std::vector<int> cnt(NE), first(NE);
    const size_t tbase = E.trace.size();
    if (E.cfg.trace) E.trace.resize(tbase + (size_t)nt * NL * NK, -1);
    for (int l = 0; l < NL; l++) {
        E.gstep = gbase + l;
        E.scan_layer = l;
        ram_elastic(E);
        const LayerW &W = E.L[l];
        const size_t kvoff = (size_t)l * E.ctx * KVD;
        gpu::residual_norm(E.p_h, nullptr, D, nt, EPS, W.attn_norm, E.p_xn, nullptr, nullptr, nullptr, nullptr, s);
        if (E.attn_f32) {
            gpu::FxArgs fa = W.fx_qkv;
            fa.x = E.p_xn;
            fa.x_stride = D;
            fa.y[0] = E.p_qkv;
            fa.y[1] = E.p_qkv + QDIM;
            fa.y[2] = E.p_qkv + QDIM + KVD;
            fa.y_stride = QKVD;
            fa.ntok = nt;
            gpu::gemv_fx(fa, s);
        } else {
        gpu::quantize_q8_1(E.p_xn, E.p_xq, D, nt, nullptr, s);
        jv.clear();
        chunk_jobs(jv, W.wq, 2304, 12, QDIM, D, (const uint8_t *)E.p_xq, D / 32, E.p_qkv, QKVD, nt);
        chunk_jobs(jv, W.wk, 2304, 12, KVD, D, (const uint8_t *)E.p_xq, D / 32, E.p_qkv + QDIM, QKVD, nt);
        chunk_jobs(jv, W.wv, W.wv_rb, W.wv_type, KVD, D, (const uint8_t *)E.p_xq, D / 32, E.p_qkv + QDIM + KVD, QKVD, nt);
        upload_list(E, 0, jv);
        gpu::mmvq(E.p_jl[0], QKVD * ((nt + 7) / 8), 8, s);
        }
        gpu::rope_store(E.p_qkv, E.kc + kvoff, E.vc + kvoff, NH, NKV, HD, pos0, nt, QKVD, E.theta_scale, s);
        prefill_attention(E, E.kc + kvoff, E.vc + kvoff, pos0, nt, s);
        if (E.attn_f32) {
            gpu::FxArgs fa = W.fx_o;
            fa.x = E.p_att;
            fa.x_stride = QDIM;
            fa.y[0] = E.p_o;
            fa.y_stride = D;
            fa.ntok = nt;
            gpu::gemv_fx(fa, s);
        } else {
        gpu::quantize_q8_1(E.p_att, E.p_xq, QDIM, nt, nullptr, s);
        jv.clear();
        chunk_jobs(jv, W.wo, 4608, 12, D, QDIM, (const uint8_t *)E.p_xq, QDIM / 32, E.p_o, D, nt);
        upload_list(E, 1, jv);
        gpu::mmvq(E.p_jl[1], D * ((nt + 7) / 8), 8, s);
        }
        const bool p1 = E.cfg.prefetch >= 1 && l + 1 < NL;
        gpu::residual_norm(E.p_h, E.p_o, D, nt, EPS, W.post_norm, E.p_xn2, p1 ? E.L[l + 1].post_norm : nullptr, E.p_xp1, nullptr, nullptr, s);
        if (dump) dump_dev(dump, "_mid.f32", E.p_h, (size_t)nt * D * 4, s);
        gpu::quantize_q8_1(E.p_xn2, E.p_xq2, D, nt, nullptr, s);
        gpu::gemv_f32(W.router, E.p_xn2, E.p_rl, NE, D, nt, NE, s);
        if (dump) dump_dev(dump, "_rl.f32", E.p_rl, (size_t)nt * NE * 4, s);
        gpu::router_topk(E.p_rl, W.bias, E.p_ids, E.p_w, NE, NK, nt, s);
        if (p1) {
            gpu::gemv_f32(E.L[l + 1].router, E.p_xp1, E.p_rlp, NE, D, nt, NE, s);
            gpu::router_topk(E.p_rlp, E.L[l + 1].bias, E.p_pids, E.p_pw, NE, NK, nt, s);
            CK(cudaMemcpyAsync(E.hp_pids, E.p_pids, (size_t)nt * NK * 4, cudaMemcpyDeviceToHost, s));
        }
        CK(cudaMemcpyAsync(E.hp_ids, E.p_ids, (size_t)nt * NK * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(E.hp_xq2, E.p_xq2, (size_t)nt * XQ_BYTES, cudaMemcpyDeviceToHost, s));
        CK(cudaEventRecord(E.ev_pf, s));
        // shared expert on the GPU (all tokens)
        jv.clear();
        chunk_jobs(jv, W.sh_gate, 2304, 12, NFF, D, (const uint8_t *)E.p_xq2, D / 32, E.p_gu, 2 * NFF, nt);
        chunk_jobs(jv, W.sh_up, 2304, 12, NFF, D, (const uint8_t *)E.p_xq2, D / 32, E.p_gu + NFF, 2 * NFF, nt);
        upload_list(E, 2, jv);
        gpu::mmvq(E.p_jl[2], 2 * NFF * ((nt + 7) / 8), 8, s);
        gpu::swiglu_q8(E.p_gu, E.p_hq, NFF, nt, nullptr, s);
        jv.clear();
        chunk_jobs(jv, W.sh_down, W.down_rb, W.down_type, D, NFF, (const uint8_t *)E.p_hq, NFF / 32, E.p_sh, D, nt);
        upload_list(E, 3, jv);
        gpu::mmvq(E.p_jl[3], D * ((nt + 7) / 8), 8, s);
        cudaStreamQuery(s);
        const double tw = now();
        CK(cudaEventSynchronize(E.ev_pf));
        E.S.t_gpu_wait += now() - tw;
        // group the (token, k) assignments by expert
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < nt * NK; i++) cnt[E.hp_ids[i]]++;
        if (E.cfg.trace)
            for (int t = 0; t < nt; t++)
                for (int k = 0; k < NK; k++) E.trace[tbase + ((size_t)t * NL + l) * NK + k] = (int16_t)E.hp_ids[t * NK + k];
        // cache scores: every (token, k) use in token order (exact CRF / LRU semantics)
        for (int t = 0; t < nt; t++)
            for (int k = 0; k < NK; k++) {
                Expert &x = E.ex[l * NE + E.hp_ids[t * NK + k]];
                x.key = key_after_use(x.key, (double)(E.tok_index + t), E.invH, 1.0);
                x.vkey = key_after_use(x.vkey, (double)(E.tok_index + t), E.invHv, 1.0);
            }
        // CPU experts first, then GPU (VRAM) experts
        int r = 0;
        std::vector<int> gpu_exp;
        for (int e = 0; e < NE; e++) {
            if (!cnt[e]) continue;
            const int id = l * NE + e;
            Expert &x = E.ex[id];
            if (x.vram >= 0 && E.vtab_h[id] >= 0) {
                gpu_exp.push_back(e);
                continue;
            }
            first[e] = r;
            r += cnt[e];
        }
        const int r_cpu = r;
        for (int e : gpu_exp) {
            first[e] = r;
            r += cnt[e];
        }
        // rows: token of each row, and map[t*8+k] -> row
        std::vector<int> fill(first);
        std::vector<int> row_tok(nt * NK);
        for (int t = 0; t < nt; t++)
            for (int k = 0; k < NK; k++) {
                const int e = E.hp_ids[t * NK + k];
                const int row = fill[e]++;
                row_tok[row] = t;
                E.hp_map[t * NK + k] = row;
            }
        // CPU inputs
        for (int t = 0; t < nt; t++) cpu_load_q8_1((const block_q8_1 *)(E.hp_xq2 + (size_t)t * XQ_BYTES), D, E.xact_pf[t]);
        for (int i = 0; i < nt * NK; i++) {
            E.xin_ptrs[i] = &E.xact_pf[row_tok[i]];
            E.hin_ptrs[i] = &E.hq_rows[i];
        }
        // jobs (demand reads for the missing experts of this layer); with a small cache, run what fits and go on
        E.njobs = 0;
        E.y_out = E.hp_y;
        for (int e = 0; e < NE; e++) {
            if (!cnt[e] || first[e] >= r_cpu) continue;
            const int id = l * NE + e;
            if (ensure_ram(E, id, true, E.gstep) < 0) {
                run_cpu_jobs(E);
                release_jobs(E);
                if (ensure_ram(E, id, true, E.gstep) < 0) {
                    sx_log("[sx] prefill: no RAM slot available\n");
                    abort();
                }
            }
            CJob &J = E.jobs[E.njobs++];
            setup_job(E, J, id, 0, first[e], cnt[e]);
            J.xin = E.xin_ptrs.data() + first[e];
            J.hin = E.hin_ptrs.data() + first[e];
        }
        // prefetch for layer l+1: every expert predicted for some token
        if (p1) {
            std::vector<char> seen(NE, 0);
            for (int i = 0; i < nt * NK; i++) {
                const int pe = E.hp_pids[i];
                if (seen[pe]) continue;
                seen[pe] = 1;
                const int pid = (l + 1) * NE + pe;
                const Expert &px = E.ex[pid];
                if (px.vram != -1 || px.ram >= 0) continue;
                if (ensure_ram(E, pid, false, gbase + l + 1) >= 0) E.S.prefetch_issued++;
            }
        }
        // GPU experts: gather their inputs, gate/up, swiglu, down -> p_y rows
        if (!gpu_exp.empty()) {
            std::vector<int> grow;
            for (int e : gpu_exp)
                for (int q = 0; q < cnt[e]; q++) grow.push_back(row_tok[first[e] + q]);
            memcpy(E.hp_grows, grow.data(), grow.size() * 4);
            CK(cudaMemcpyAsync(E.p_grows, E.hp_grows, grow.size() * 4, cudaMemcpyHostToDevice, s));
            gpu::gather_q8(E.p_xq2, E.p_gx, E.p_grows, (int)grow.size(), D / 32, s);
            // gate/up rows go to p_gu (reused: shared expert is done with it by stream order), swiglu -> p_hq, down -> p_y
            jv.clear();
            int gr = 0;
            for (int e : gpu_exp) {
                const int id = l * NE + e;
                const VSlotH &v = E.vs[E.vtab_h[id]];
                const uint8_t *g = v.base, *u = v.base + GU_BYTES, *dn = v.base + 2 * GU_BYTES;
                const uint8_t *xg = (const uint8_t *)E.p_gx + (size_t)gr * XQ_BYTES;
                chunk_jobs(jv, g, 2304, 12, NFF, D, xg, D / 32, E.p_gu + (size_t)gr * 2 * NFF, 2 * NFF, cnt[e]);
                chunk_jobs(jv, u, 2304, 12, NFF, D, xg, D / 32, E.p_gu + (size_t)gr * 2 * NFF + NFF, 2 * NFF, cnt[e]);
                gr += cnt[e];
            }
            upload_list(E, 0, jv);
            gpu::mmvq(E.p_jl[0], 2 * NFF * gr, 8, s);
            gpu::swiglu_q8(E.p_gu, E.p_hq, NFF, gr, nullptr, s);
            jv.clear();
            gr = 0;
            for (int e : gpu_exp) {
                const int id = l * NE + e;
                const VSlotH &v = E.vs[E.vtab_h[id]];
                const uint8_t *dn = v.base + 2 * GU_BYTES;
                chunk_jobs(jv, dn, W.down_rb, W.down_type, D, NFF, (const uint8_t *)E.p_hq + (size_t)gr * (NFF / 32) * 36, NFF / 32,
                           E.p_y + (size_t)(r_cpu + gr) * D, D, cnt[e]);
                gr += cnt[e];
            }
            upload_list(E, 1, jv);
            gpu::mmvq(E.p_jl[1], D * gr, 8, s);
            cudaStreamQuery(s);
        }
        E.y_out = E.hp_y;
        run_cpu_jobs(E);
        release_jobs(E);
        if (r_cpu > 0) CK(cudaMemcpyAsync(E.p_y, E.hp_y, (size_t)r_cpu * D * 4, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(E.p_map, E.hp_map, (size_t)nt * NK * 4, cudaMemcpyHostToDevice, s));
        gpu::moe_combine_batch(E.p_h, E.p_y, E.p_map, E.p_w, E.p_sh, D, NK, nt, s);
        // host buffers hp_map / hp_y / hp_grows are reused by the next layer: wait until the copies are consumed
        CK(cudaStreamSynchronize(s));
        if (dump) dump_dev(dump, "_out.f32", E.p_h, (size_t)nt * D * 4, s);
    }
    E.pos += nt;
    E.tok_index += nt;
    E.S.tokens_prefilled += nt;
    int tok = -1;
    if (last) {
        // output head for the last token only
        float *hl = E.p_h + (size_t)(nt - 1) * D;
        gpu::residual_norm(hl, nullptr, D, 1, EPS, E.out_norm, E.d_xn, nullptr, nullptr, nullptr, nullptr, s);
        gpu::quantize_q8_1(E.d_xn, E.d_xq, D, 1, nullptr, s);
        gpu::mmvq(E.d_jl_out, NV, 1, s);
        gpu::argmax(E.d_logits, NV, E.h_tok_d, s);
        if (logits_out) CK(cudaMemcpyAsync(E.h_logits, E.d_logits, (size_t)NV * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        if (logits_out) memcpy(logits_out, E.h_logits, (size_t)NV * 4);
        tok = *(volatile int *)E.h_tok;
    }
    return tok;
}

// ------------------------------- big prefill ------------------------------------------------------------------
// Long prompts, layer-major: all n tokens go through layer l before layer l+1, so each routed expert of a layer is fetched
// once for the whole prompt (the chunked path re-reads most of the 58 GB of experts every 256 tokens) and is computed on
// the GPU over all its tokens. Non-resident experts stream RAM slot -> VRAM staging slot (pageable H2D on a copy thread,
// NVMe -> RAM reads issued up front); the hidden states of the prompt, its q8_1 FFN inputs, the row lists and the job lists
// live in the first class-0 VRAM expert slots, lent for the duration (their experts are dropped; promotions refill them).
static size_t arena_list(uint8_t *arena, size_t &used, size_t cap, const std::vector<MatJob> &jobs, int *ntiles = nullptr) {
    const size_t bytes = sizeof(JobList) + 64 * std::max(0, (int)jobs.size() - SX_MAXJ);
    if (used + bytes > cap) {
        sx_log("[sx] big prefill: job arena overflow\n");
        abort();
    }
    JobList *h = (JobList *)(arena + used);
    h->n = (int)jobs.size();
    h->total = 0;
    for (size_t i = 0; i < jobs.size(); i++) {
        h->jobs[i] = jobs[i];
        h->jobs[i].row0 = h->total;
        h->total += ntiles ? gpu::mmq_tiles(jobs[i].nrows, jobs[i].ntok) : jobs[i].nrows;
    }
    if (ntiles) *ntiles = h->total;
    const size_t off = used;
    used += bytes;
    return off;
}

static int prefill_big(Engine &E, const int *tokens, int n, float *logits_out) {
    cudaStream_t s = E.st;
    const int pos0 = E.pos, T = E.T, RB = E.T * NK;  // RB: rows of the expert scratch buffers (p_gx/p_gu/p_hq/p_y)
    auto al = [](size_t x) { return (x + 255) & ~(size_t)255; };
    const size_t slotb = 2 * GU_BYTES + sx_row_bytes(SX_Q6_K, NFF) * D;  // class-0 VRAM slot stride
    const size_t need = al((size_t)n * D * 4) + al((size_t)n * XQ_BYTES) + 2 * al((size_t)n * NK * 4) + al(E.bjl_cap);
    const int ncls0 = E.vcore;  // only the core is contiguous
    int K = E.bigpf_stage, nb = 0;
    for (;; K--) {
        nb = (int)((need + slotb - 1) / slotb) + K;
        if (nb <= ncls0 - 2 || K <= 4) break;
    }
    if (E.vs.empty() || nb > ncls0 - 2) return -2;  // not enough VRAM slots to lend: chunked path
    const double t0 = now();
    // lend the first nb class-0 VRAM slots (contiguous): wait for promotions in flight, drop the resident experts
    E.vborrowed = true;
    for (;;) {
        promotions_poll(E);
        bool busy = false;
        for (auto &P : E.promo) busy |= P.stage.load() != 0;
        if (!busy) break;
        Sleep(0);
    }
    for (int i = 0; i < nb; i++) {
        VSlotH &v = E.vs[i];
        if (v.owner >= 0) {
            gpu::set_int(E.d_vtab + v.owner, -1, s);
            E.vtab_h[v.owner] = -1;
            E.ex[v.owner].vram = -1;
            v.owner = -1;
        }
        v.busy = 1;
    }
    uint8_t *R = E.vs[0].base;
    size_t o = 0;
    float *b_h = (float *)(R + o);
    o += al((size_t)n * D * 4);
    uint8_t *b_xq2 = R + o;
    o += al((size_t)n * XQ_BYTES);
    int *b_rows = (int *)(R + o);
    o += al((size_t)n * NK * 4);
    float *b_roww = (float *)(R + o);
    o += al((size_t)n * NK * 4);
    uint8_t *b_jl = R + o;
    o += al(E.bjl_cap);
    E.stg_base = R + (o + slotb - 1) / slotb * slotb;
    E.stg_slot_bytes = slotb;
    E.nstg = K;
    E.bc_freed.store(0);
    // embeddings
    for (int c = 0; c < n; c += T) {
        const int nt = std::min(T, n - c);
        for (int t = 0; t < nt; t++) embed_to(E, tokens[c + t], E.hp_emb + (size_t)t * D);
        CK(cudaMemcpyAsync(b_h + (size_t)c * D, E.hp_emb, (size_t)nt * D * 4, cudaMemcpyHostToDevice, s));
        CK(cudaStreamSynchronize(s));
    }
    const int64_t gbase = E.tok_index * NL;
    const size_t tbase = E.trace.size();
    if (E.cfg.trace) E.trace.resize(tbase + (size_t)n * NL * NK, -1);
    std::vector<MatJob> jv;
    std::vector<int> cnt(NE), first(NE), fillp(NE);
    std::vector<char> seen(NE);
    struct Sub { size_t gu, dn; int r0, rr, tgu, tdn; };
    struct Ex { int e, item; const uint8_t *w; std::vector<Sub> sub; };
    std::vector<Ex> order;
    int item = 0;
    double t_attn = 0, t_moe = 0, t_wait = 0, t_attn_gpu = 0, t_moe_gpu = 0;
    double t_p1[4] = {0, 0, 0, 0};  // phase-1 GPU time: attn norm + QKV, O projection, FFN norm + routers + top-k, shared expert
    std::vector<std::pair<int, int>> unpin;  // (class, RAM slot) of streamed experts: unpinned once their DMA is surely done
    auto flush_unpin = [&] {
        for (auto &p : unpin) E.rs[p.first][p.second].pin--;
        unpin.clear();
    };
    bool moe_pending = false;
    E.bc_t_free = E.bc_t_io = E.bc_t_copy = E.bc_t_dma = 0;
    int64_t h2d = 0;
    for (int l = 0; l < NL; l++) {
        E.gstep = gbase + l;
        E.scan_layer = l;
        ram_elastic(E);
        const LayerW &W = E.L[l];
        const size_t kvoff = (size_t)l * E.ctx * KVD;
        const bool p1 = E.cfg.prefetch >= 1 && l + 1 < NL;
        const double ta = now();
        // ---- phase 1: attention, routing, shared expert (sub-chunks of T tokens)
        for (int c = 0; c < n; c += T) {
            const int nt = std::min(T, n - c);
            float *h = b_h + (size_t)c * D;
            CK(cudaEventRecord(E.pev[0], s));
            gpu::residual_norm(h, nullptr, D, nt, EPS, W.attn_norm, E.p_xn, nullptr, nullptr, nullptr, nullptr, s);
            if (E.attn_f32) {
                gpu::FxArgs fa = W.fx_qkv;
                fa.x = E.p_xn;
                fa.x_stride = D;
                fa.y[0] = E.p_qkv;
                fa.y[1] = E.p_qkv + QDIM;
                fa.y[2] = E.p_qkv + QDIM + KVD;
                fa.y_stride = QKVD;
                fa.ntok = nt;
                gpu::gemv_fx(fa, s);
            } else {
                gpu::quantize_q8_1(E.p_xn, E.p_xq, D, nt, nullptr, s);
                jv.clear();
                chunk_jobs(jv, W.wq, 2304, 12, QDIM, D, (const uint8_t *)E.p_xq, D / 32, E.p_qkv, QKVD, nt);
                chunk_jobs(jv, W.wk, 2304, 12, KVD, D, (const uint8_t *)E.p_xq, D / 32, E.p_qkv + QDIM, QKVD, nt);
                chunk_jobs(jv, W.wv, W.wv_rb, W.wv_type, KVD, D, (const uint8_t *)E.p_xq, D / 32, E.p_qkv + QDIM + KVD, QKVD, nt);
                upload_list(E, 0, jv);
                gpu::mmvq(E.p_jl[0], QKVD * ((nt + 7) / 8), 8, s);
            }
            CK(cudaEventRecord(E.bev[0], s));
            gpu::rope_store(E.p_qkv, E.kc + kvoff, E.vc + kvoff, NH, NKV, HD, pos0 + c, nt, QKVD, E.theta_scale, s);
            prefill_attention(E, E.kc + kvoff, E.vc + kvoff, pos0 + c, nt, s);
            CK(cudaEventRecord(E.bev[1], s));
            if (E.attn_f32) {
                gpu::FxArgs fa = W.fx_o;
                fa.x = E.p_att;
                fa.x_stride = QDIM;
                fa.y[0] = E.p_o;
                fa.y_stride = D;
                fa.ntok = nt;
                gpu::gemv_fx(fa, s);
            } else {
                gpu::quantize_q8_1(E.p_att, E.p_xq, QDIM, nt, nullptr, s);
                jv.clear();
                chunk_jobs(jv, W.wo, 4608, 12, D, QDIM, (const uint8_t *)E.p_xq, QDIM / 32, E.p_o, D, nt);
                upload_list(E, 1, jv);
                gpu::mmvq(E.p_jl[1], D * ((nt + 7) / 8), 8, s);
            }
            CK(cudaEventRecord(E.pev[1], s));
            gpu::residual_norm(h, E.p_o, D, nt, EPS, W.post_norm, E.p_xn2, p1 ? E.L[l + 1].post_norm : nullptr, E.p_xp1, nullptr, nullptr, s);
            uint8_t *xq = b_xq2 + (size_t)c * XQ_BYTES;
            gpu::quantize_q8_1(E.p_xn2, xq, D, nt, nullptr, s);
            gpu::gemv_f32(W.router, E.p_xn2, E.p_rl, NE, D, nt, NE, s);
            gpu::router_topk(E.p_rl, W.bias, E.p_ids, E.p_w, NE, NK, nt, s);
            CK(cudaMemcpyAsync(E.hb_ids + (size_t)c * NK, E.p_ids, (size_t)nt * NK * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(E.hb_w + (size_t)c * NK, E.p_w, (size_t)nt * NK * 4, cudaMemcpyDeviceToHost, s));
            if (p1) {
                gpu::gemv_f32(E.L[l + 1].router, E.p_xp1, E.p_rlp, NE, D, nt, NE, s);
                gpu::router_topk(E.p_rlp, E.L[l + 1].bias, E.p_pids, E.p_pw, NE, NK, nt, s);
                CK(cudaMemcpyAsync(E.hb_pids + (size_t)c * NK, E.p_pids, (size_t)nt * NK * 4, cudaMemcpyDeviceToHost, s));
            }
            // shared expert: h += shared(x2)
            CK(cudaEventRecord(E.pev[2], s));
            jv.clear();
            if (E.use_mmq) {
                jv.push_back(mj(W.sh_gate, 2304, 12, NFF, D, xq, D / 32, E.p_gu, 2 * NFF, nt));
                jv.push_back(mj(W.sh_up, 2304, 12, NFF, D, xq, D / 32, E.p_gu + NFF, 2 * NFF, nt));
                gpu::mmq(E.p_jl[2], upload_list(E, 2, jv, true), s);
            } else {
                chunk_jobs(jv, W.sh_gate, 2304, 12, NFF, D, xq, D / 32, E.p_gu, 2 * NFF, nt);
                chunk_jobs(jv, W.sh_up, 2304, 12, NFF, D, xq, D / 32, E.p_gu + NFF, 2 * NFF, nt);
                upload_list(E, 2, jv);
                gpu::mmvq(E.p_jl[2], 2 * NFF * ((nt + 7) / 8), 8, s);
            }
            gpu::swiglu_q8(E.p_gu, E.p_hq, NFF, nt, nullptr, s);
            jv.clear();
            if (E.use_mmq) {
                jv.push_back(mj(W.sh_down, W.down_rb, W.down_type, D, NFF, E.p_hq, NFF / 32, E.p_sh, D, nt));
                gpu::mmq(E.p_jl[3], upload_list(E, 3, jv, true), s);
            } else {
                chunk_jobs(jv, W.sh_down, W.down_rb, W.down_type, D, NFF, (const uint8_t *)E.p_hq, NFF / 32, E.p_sh, D, nt);
                upload_list(E, 3, jv);
                gpu::mmvq(E.p_jl[3], D * ((nt + 7) / 8), 8, s);
            }
            gpu::add_inplace(h, E.p_sh, (size_t)nt * D, s);
            CK(cudaEventRecord(E.pev[3], s));
            CK(cudaStreamSynchronize(s));  // host job lists / routing buffers are reused by the next sub-chunk
            flush_unpin();                 // the stream waited for every staging copy issued so far
            float ms = 0;
            cudaEventElapsedTime(&ms, E.bev[0], E.bev[1]);
            t_attn_gpu += ms * 1e-3;
            cudaEventElapsedTime(&ms, E.pev[0], E.bev[0]);
            t_p1[0] += ms * 1e-3;
            cudaEventElapsedTime(&ms, E.bev[1], E.pev[1]);
            t_p1[1] += ms * 1e-3;
            cudaEventElapsedTime(&ms, E.pev[1], E.pev[2]);
            t_p1[2] += ms * 1e-3;
            cudaEventElapsedTime(&ms, E.pev[2], E.pev[3]);
            t_p1[3] += ms * 1e-3;
            if (moe_pending) {
                cudaEventElapsedTime(&ms, E.bev[2], E.bev[3]);
                t_moe_gpu += ms * 1e-3;
                moe_pending = false;
            }
        }
        const double tb = now();
        t_attn += tb - ta;
        // ---- phase 2: routed experts of layer l over all n tokens
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < n * NK; i++) cnt[E.hb_ids[i]]++;
        if (E.cfg.trace)
            for (int t = 0; t < n; t++)
                for (int k = 0; k < NK; k++) E.trace[tbase + ((size_t)t * NL + l) * NK + k] = (int16_t)E.hb_ids[t * NK + k];
        for (int t = 0; t < n; t++)
            for (int k = 0; k < NK; k++) {
                Expert &x = E.ex[l * NE + E.hb_ids[t * NK + k]];
                x.key = key_after_use(x.key, (double)(E.tok_index + t), E.invH, 1.0);
                x.vkey = key_after_use(x.vkey, (double)(E.tok_index + t), E.invHv, 1.0);
            }
        int r = 0;
        for (int e = 0; e < NE; e++) {
            first[e] = r;
            r += cnt[e];
        }
        fillp = first;
        for (int t = 0; t < n; t++)
            for (int k = 0; k < NK; k++) {
                const int row = fillp[E.hb_ids[t * NK + k]]++;
                E.hb_rows[row] = t;
                E.hb_roww[row] = E.hb_w[t * NK + k];
            }
        CK(cudaMemcpyAsync(b_rows, E.hb_rows, (size_t)n * NK * 4, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(b_roww, E.hb_roww, (size_t)n * NK * 4, cudaMemcpyHostToDevice, s));
        // weights: VRAM-resident experts first, then the streamed ones: RAM-ready, then loading, then missing (read now)
        order.clear();
        std::vector<int> ready, loading, missing;
        for (int e = 0; e < NE; e++) {
            if (!cnt[e]) continue;
            const int id = l * NE + e;
            const Expert &x = E.ex[id];
            if (x.vram >= 0 && E.vtab_h[id] >= 0) {
                order.push_back({e, -1, E.vs[E.vtab_h[id]].base, {}});
                continue;
            }
            if (x.ram >= 0) {
                const RSlot &rs = E.rs[E.L[l].cls][x.ram];
                (rs.state == 2 || rs.tk.pending.load() == 0 ? ready : loading).push_back(e);
            } else
                missing.push_back(e);
        }
        for (auto *grp : {&ready, &loading, &missing})
            for (int e : *grp) {
                const int id = l * NE + e;
                const int si = ensure_ram(E, id, true, E.gstep);
                if (si < 0) {  // cannot happen with the pool sizes required by sx_prefill (>= 3 layers of slots per class)
                    sx_log("[sx] big prefill: no RAM slot available\n");
                    abort();
                }
                E.rs[E.L[l].cls][si].pin++;
                BItem &B = E.bitems[item];
                B.id = id;
                B.rslot = si;
                B.stg = item % K;
                B.enq.store(0);
                order.push_back({e, item, E.stg_base + (size_t)B.stg * slotb, {}});
                {
                    std::lock_guard<std::mutex> lk(E.bc_mu);
                    E.bc_q.push_back(item);
                }
                E.bc_cv.notify_one();
                item++;
                h2d += 2 * GU_BYTES + W.sz_down;
            }
        // prefetch layer l+1: every expert predicted for some token
        if (p1) {
            std::fill(seen.begin(), seen.end(), 0);
            for (int i = 0; i < n * NK; i++) {
                const int pe = E.hb_pids[i];
                if (seen[pe]) continue;
                seen[pe] = 1;
                const int pid = (l + 1) * NE + pe;
                const Expert &px = E.ex[pid];
                if (px.vram != -1 || px.ram >= 0) continue;
                if (ensure_ram(E, pid, false, gbase + l + 1) >= 0) E.S.prefetch_issued++;
            }
        }
        // job lists of the whole layer (one upload): per expert, sub-batches of at most RB rows
        size_t used = 0;
        for (auto &x : order) {
            const uint8_t *g = x.w, *u = x.w + GU_BYTES, *dn = x.w + 2 * GU_BYTES;
            for (int r0 = 0; r0 < cnt[x.e]; r0 += RB) {
                const int rr = std::min(RB, cnt[x.e] - r0);
                Sub sb{0, 0, first[x.e] + r0, rr, 0, 0};
                jv.clear();
                if (E.use_mmq) {
                    jv.push_back(mj(g, 2304, 12, NFF, D, E.p_gx, D / 32, E.p_gu, 2 * NFF, rr));
                    jv.push_back(mj(u, 2304, 12, NFF, D, E.p_gx, D / 32, E.p_gu + NFF, 2 * NFF, rr));
                } else {
                    chunk_jobs(jv, g, 2304, 12, NFF, D, (const uint8_t *)E.p_gx, D / 32, E.p_gu, 2 * NFF, rr);
                    chunk_jobs(jv, u, 2304, 12, NFF, D, (const uint8_t *)E.p_gx, D / 32, E.p_gu + NFF, 2 * NFF, rr);
                }
                sb.gu = arena_list(E.hb_jl, used, E.bjl_cap, jv, E.use_mmq ? &sb.tgu : nullptr);
                jv.clear();
                if (E.use_mmq)
                    jv.push_back(mj(dn, W.down_rb, W.down_type, D, NFF, E.p_hq, NFF / 32, E.p_y, D, rr));
                else
                    chunk_jobs(jv, dn, W.down_rb, W.down_type, D, NFF, (const uint8_t *)E.p_hq, NFF / 32, E.p_y, D, rr);
                sb.dn = arena_list(E.hb_jl, used, E.bjl_cap, jv, E.use_mmq ? &sb.tdn : nullptr);
                x.sub.push_back(sb);
            }
        }
        CK(cudaMemcpyAsync(b_jl, E.hb_jl, used, cudaMemcpyHostToDevice, s));
        CK(cudaEventRecord(E.bev[2], s));
        // issue: each expert after its weights are in VRAM; h[t] += w * expert(x2[t])
        for (auto &x : order) {
            if (x.item >= 0) {
                BItem &B = E.bitems[x.item];
                const double tw = now();
                int st;
                while ((st = B.enq.load(std::memory_order_acquire)) == 0) SwitchToThread();
                t_wait += now() - tw;
                if (st < 0) {
                    sx_log("[sx] NVMe read of expert %d failed\n", B.id);
                    abort();
                }
                RSlot &rs = E.rs[E.L[l].cls][B.rslot];
                rs.state = 2;
                unpin.emplace_back(E.L[l].cls, B.rslot);  // a DMA from a registered slot may still be running
                CK(cudaStreamWaitEvent(s, E.stg_ready[B.stg], 0));
            }
            for (const Sub &sb : x.sub) {
                gpu::gather_q8(b_xq2, E.p_gx, b_rows + sb.r0, sb.rr, D / 32, s);
                if (E.use_mmq) {
                    gpu::mmq((const JobList *)(b_jl + sb.gu), sb.tgu, s);
                    gpu::swiglu_q8(E.p_gu, E.p_hq, NFF, sb.rr, nullptr, s);
                    gpu::mmq((const JobList *)(b_jl + sb.dn), sb.tdn, s);
                } else {
                    const int nj = (sb.rr + 7) / 8;
                    gpu::mmvq((const JobList *)(b_jl + sb.gu), 2 * NFF * nj, 8, s);
                    gpu::swiglu_q8(E.p_gu, E.p_hq, NFF, sb.rr, nullptr, s);
                    gpu::mmvq((const JobList *)(b_jl + sb.dn), D * nj, 8, s);
                }
                gpu::scatter_add(b_h, E.p_y, b_rows + sb.r0, b_roww + sb.r0, sb.rr, D, s);
            }
            if (x.item >= 0) {
                CK(cudaEventRecord(E.stg_free[E.bitems[x.item].stg], s));
                E.bc_freed.store(x.item + 1, std::memory_order_release);
            }
            cudaStreamQuery(s);
        }
        CK(cudaEventRecord(E.bev[3], s));
        moe_pending = true;
        t_moe += now() - tb;
    }
    CK(cudaStreamSynchronize(s));
    flush_unpin();
    if (moe_pending) {
        float ms = 0;
        cudaEventElapsedTime(&ms, E.bev[2], E.bev[3]);
        t_moe_gpu += ms * 1e-3;
    }
    E.pos += n;
    E.tok_index += n;
    E.S.tokens_prefilled += n;
    // output head for the last token
    float *hl = b_h + (size_t)(n - 1) * D;
    gpu::residual_norm(hl, nullptr, D, 1, EPS, E.out_norm, E.d_xn, nullptr, nullptr, nullptr, nullptr, s);
    gpu::quantize_q8_1(E.d_xn, E.d_xq, D, 1, nullptr, s);
    gpu::mmvq(E.d_jl_out, NV, 1, s);
    gpu::argmax(E.d_logits, NV, E.h_tok_d, s);
    if (logits_out) CK(cudaMemcpyAsync(E.h_logits, E.d_logits, (size_t)NV * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaStreamSynchronize(E.stb));
    for (int i = std::max(0, item - K); i < item; i++) {  // copies of the last K items (the copy thread timed the others)
        float ms = 0;
        if (cudaEventElapsedTime(&ms, E.stg_cs[i % K], E.stg_ready[i % K]) == cudaSuccess) E.bc_t_dma += ms * 1e-3;
    }
    if (logits_out) memcpy(logits_out, E.h_logits, (size_t)NV * 4);
    const int tok = *(volatile int *)E.h_tok;
    // give the slots back (empty: promotions refill them)
    for (int i = 0; i < nb; i++) E.vs[i].busy = 0;
    E.vborrowed = false;
    E.S.t_pf_attn += t_attn;
    E.S.t_pf_moe += t_moe;
    E.S.t_pf_wait += t_wait;
    E.S.t_pf_attn_gpu += t_attn_gpu;
    E.S.t_pf_moe_gpu += t_moe_gpu;
    E.S.t_pf_cp_free += E.bc_t_free;
    E.S.t_pf_cp_io += E.bc_t_io;
    E.S.t_pf_cp_copy += E.bc_t_copy;
    E.S.pf_h2d_bytes += h2d;
    E.S.pf_big_calls++;
    if (E.cfg.verbose)
        sx_log("[sx] big prefill %d tokens (%s, %d RAM slots registered): %.2f s (phase 1 %.2f s: GPU norm+QKV %.2f, attention %.2f, "
               "O %.2f, norm+routers %.2f, shared expert %.2f s; routed experts %.2f s [%.2f s GPU] of which waiting for weights "
               "%.2f s), %.1f GB streamed to VRAM, %d slots lent (%d staging); copy thread: slot wait %.2f s, NVMe wait %.2f s, H2D "
               "calls %.2f s, DMA busy %.2f s (%.1f GB/s)\n", n, E.use_mmq ? "mmq" : "mmvq", E.ram_nreg, now() - t0, t_attn, t_p1[0],
               t_attn_gpu, t_p1[1], t_p1[2], t_p1[3], t_moe, t_moe_gpu, t_wait, h2d / 1e9, nb, K, E.bc_t_free, E.bc_t_io, E.bc_t_copy,
               E.bc_t_dma, E.bc_t_dma > 0 ? h2d / 1e9 / E.bc_t_dma : 0.0);
    return tok;
}

// ------------------------------- creation -----------------------------------------------------------------
static bool create_impl(Engine &E, const char *path) {
    std::string err;
    if (!E.gg.open(path, err)) {
        sx_log("[sx] %s\n", err.c_str());
        return false;
    }
    const int64_t nl = E.gg.get_i("glm4moe.block_count", -1), ne = E.gg.get_i("glm4moe.expert_count", -1);
    const int64_t nemb = E.gg.get_i("glm4moe.embedding_length", -1), nff = E.gg.get_i("glm4moe.expert_feed_forward_length", -1);
    if (nl != NL || ne != NE || nemb != D || nff != NFF) {
        sx_log("[sx] unexpected model shape (layers %lld experts %lld embd %lld ff %lld)\n", nl, ne, nemb, nff);
        return false;
    }
    const double base = E.gg.get_f("glm4moe.rope.freq_base", 1e6);
    E.theta_scale = powf((float)base, -2.0f / HD);
    E.attn_scale = 1.0f / sqrtf((float)HD);
    E.invH = 1.0 / std::max(1, E.cfg.half_life);
    E.invHv = 1.0 / std::max(1, E.cfg.vram_half_life > 0 ? E.cfg.vram_half_life : 32);
    E.ctx = E.cfg.ctx;
    E.T = std::max(8, E.cfg.prefill_chunk);

    // CPU topology & threads: caller on P-core 0, I/O completions on its HT sibling, workers on the other cores
    std::vector<int> P, PH, EC;
    cpu_topology(P, PH, EC);
    std::vector<int> order = P;
    for (int x : EC) order.push_back(x);
    for (int x : PH) order.push_back(x);
    int nth = E.cfg.n_threads > 0 ? E.cfg.n_threads : (int)(P.size() + EC.size());
    nth = std::min<int>(nth, (int)order.size());
    E.lps.assign(order.begin(), order.begin() + nth);
    const int io_lp = PH.empty() ? -1 : PH[0];
    {
        std::vector<int> spare;
        for (int x : PH)
            if (x != io_lp && std::find(E.lps.begin(), E.lps.end(), x) == E.lps.end()) spare.push_back(x);
        if (!spare.empty()) E.ka_lp = spare.back();
        if (spare.size() >= 2) E.pc_lp = spare[spare.size() - 2];
    }
    SetThreadAffinityMask(GetCurrentThread(), 1ull << E.lps[0]);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

    E.io = std::make_unique<DirectReader>();
    if (!E.io->open(path, E.cfg.io_qd, io_lp, err)) {
        sx_log("[sx] %s\n", err.c_str());
        return false;
    }

    // CUDA
    CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    {
        IDXGIFactory4 *f = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void **)&f)) && f) {
            LUID luid;
            memcpy(&luid, prop.luid, sizeof(luid));
            IDXGIAdapter3 *ad = nullptr;
            if (SUCCEEDED(f->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), (void **)&ad))) E.dxgi = ad;
            f->Release();
        }
    }
    E.nsm = prop.multiProcessorCount;
    gpu::set_num_sms(E.nsm);
    int prio_lo = 0, prio_hi = 0;
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&E.st, cudaStreamNonBlocking, prio_hi));
    CK(cudaStreamCreateWithPriority(&E.stc, cudaStreamNonBlocking, prio_hi));
    CK(cudaStreamCreateWithPriority(&E.st_ka, cudaStreamNonBlocking, prio_lo));
    {
        int khz = 0;
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0) == cudaSuccess && khz > 0) E.clock_khz = khz;
    }
    if (E.cfg.keepalive) E.ka_th = std::thread(keepalive_loop, &E);
    {
        char buf[16] = {0};
        E.prof = GetEnvironmentVariableA("SX_PROFILE", buf, sizeof(buf)) > 0 && buf[0] >= '1' && buf[0] <= '9';
        E.prof_level = E.prof ? buf[0] - '0' : 0;
        char fb[8] = {0};
        if (GetEnvironmentVariableA("SX_FUSED", fb, sizeof(fb)) > 0 && fb[0] == '0') E.fused = false;
        if (GetEnvironmentVariableA("SX_GRAPH", fb, sizeof(fb)) > 0 && fb[0] == '0') E.graphs = false;
        if (GetEnvironmentVariableA("SX_PFLIMIT", fb, sizeof(fb)) > 0) E.pf_limit_decode = std::max(1, atoi(fb));
        if (GetEnvironmentVariableA("SX_L2", fb, sizeof(fb)) > 0) E.l2_mode = atoi(fb);
        if (GetEnvironmentVariableA("SX_ATTNF32", fb, sizeof(fb)) > 0) E.attn_f32 = atoi(fb) != 0;
        if (GetEnvironmentVariableA("SX_ASPLIT", fb, sizeof(fb)) > 0) E.asplit = std::min(64, std::max(0, atoi(fb)));
        if (GetEnvironmentVariableA("SX_BIGPF", fb, sizeof(fb)) > 0) E.bigpf_min = std::max(0, atoi(fb));
        if (GetEnvironmentVariableA("SX_BIGSTG", fb, sizeof(fb)) > 0) E.bigpf_stage = std::min(64, std::max(4, atoi(fb)));
        if (GetEnvironmentVariableA("SX_SCAN", fb, sizeof(fb)) > 0) E.scan_aware = atoi(fb) != 0;
        if (GetEnvironmentVariableA("SX_MMQ", fb, sizeof(fb)) > 0) E.use_mmq = atoi(fb) != 0;
        if (GetEnvironmentVariableA("SX_ATILE", fb, sizeof(fb)) > 0) E.atile = std::min(3, std::max(0, atoi(fb)));
        if (GetEnvironmentVariableA("SX_VELASTIC", fb, sizeof(fb)) > 0) E.velastic = atoi(fb) != 0;
        if (GetEnvironmentVariableA("SX_VLO_MB", fb, sizeof(fb)) > 0) E.vram_lo = (int64_t)atoi(fb) << 20;
        if (GetEnvironmentVariableA("SX_VHI_MB", fb, sizeof(fb)) > 0) E.vram_hi = (int64_t)atoi(fb) << 20;
        if (GetEnvironmentVariableA("SX_FXMM", fb, sizeof(fb)) > 0) gpu::gemv_fx_set_mm(std::min(2, std::max(0, atoi(fb))));
        if (GetEnvironmentVariableA("SX_REGRAM", fb, sizeof(fb)) > 0) E.ram_reg = atoi(fb) != 0;
        if (GetEnvironmentVariableA("SX_PF2N", fb, sizeof(fb)) > 0) E.pf2_n = std::min(8, std::max(0, atoi(fb)));
        if (GetEnvironmentVariableA("SX_L2O", fb, sizeof(fb)) > 0) E.l2_o_mb = std::min(18, std::max(0, atoi(fb)));
        if (E.prof_level >= 2)
            for (auto &e : E.pk) CK(cudaEventCreate(&e));
        if (E.prof)
            for (int l = 0; l < NL; l++) {
                CK(cudaEventCreate(&E.pa[l]));
                CK(cudaEventCreate(&E.pb[l]));
            }
    }
    CK(cudaEventCreateWithFlags(&E.ev_pf, cudaEventDisableTiming));

    // dense weights + KV + scratch in one arena
    size_t dense_bytes = 0;
    auto tb = [&](const std::string &n) { return (T_(E, n)->nbytes + 255) & ~(size_t)255; };
    for (int l = 0; l < NL; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char *n : {"attn_norm.weight", "post_attention_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "attn_q.weight",
                              "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                              "ffn_down_shexp.weight"})
            dense_bytes += tb(p + n);
    }
    dense_bytes += tb("output_norm.weight") + tb("output.weight");
    const size_t kv_bytes = (size_t)NL * E.ctx * KVD * 2 * 2;
    const int T = E.T;
    size_t scratch = 0;
    auto add = [&](size_t n) { scratch += (n + 255) & ~(size_t)255; };
    // decode
    add(D * 4); add(D * 4); add(QKVD * 4); add(QDIM * 4); add(D * 4); add(D * 4); add(D * 4); add(D * 4); add(3 * NE * 4);
    add((NK + 1) * 2 * NFF * 4); add((NK + 1) * D * 4); add((size_t)NV * 4); add((QDIM / 32) * 36); add(XQ_BYTES);
    add((NK + 1) * (NFF / 32) * 36); add(sizeof(JobList)); add(sizeof(JobList)); add(sizeof(RouteOut) * NL); add(NL * NE * 4);
    add((size_t)NH * 64 * 132 * 4);  // split-K attention partials (up to 64 splits)
    // prefill
    add((size_t)T * D * 4 * 6); add((size_t)T * QKVD * 4); add((size_t)T * QDIM * 4); add((size_t)T * NE * 4 * 2);
    add((size_t)T * NK * 4 * 6); add((size_t)T * NK * 2 * NFF * 4); add((size_t)T * D * 4); add((size_t)T * NK * D * 4);
    add((size_t)T * (QDIM / 32) * 36); add((size_t)T * XQ_BYTES); add((size_t)T * NK * (NFF / 32) * 36); add((size_t)T * NK * XQ_BYTES);
    const int max_jobs = 3 * ((T + 7) / 8) + 4 * NE * ((T + 7) / 8) / 4 + 2 * NE + 64;
    E.jl_cap_bytes = sizeof(JobList) + (size_t)64 * max_jobs;
    for (int i = 0; i < 4; i++) add(E.jl_cap_bytes);
    E.dense_cap = dense_bytes + kv_bytes + scratch + (4 << 20);
    size_t vfree = 0, vtotal = 0;
    CK(cudaMemGetInfo(&vfree, &vtotal));
    if (E.cfg.verbose)
        sx_log("[sx] VRAM free %.2f GiB; dense %.2f GiB, KV %.2f GiB (ctx %d), scratch %.2f GiB\n", vfree / 1073741824.0, dense_bytes / 1073741824.0,
               kv_bytes / 1073741824.0, E.ctx, scratch / 1073741824.0);
    if (E.dense_cap + (256ull << 20) > vfree) {
        sx_log("[sx] not enough VRAM\n");
        return false;
    }
    CK(cudaMalloc((void **)&E.dense, E.dense_cap));
    E.kc = (uint16_t *)dev_alloc(E, kv_bytes / 2);
    E.vc = (uint16_t *)dev_alloc(E, kv_bytes / 2);

    const size_t SB = 64u << 20;
    uint8_t *stage = (uint8_t *)host_pinned(SB);
    const double tl0 = now();
    for (int l = 0; l < NL; l++) {
        LayerW &W = E.L[l];
        const std::string p = "blk." + std::to_string(l) + ".";
        W.attn_norm = (float *)upload_tensor(E, p + "attn_norm.weight", stage, SB);
        W.post_norm = (float *)upload_tensor(E, p + "post_attention_norm.weight", stage, SB);
        W.router = (float *)upload_tensor(E, p + "ffn_gate_inp.weight", stage, SB);
        W.bias = (float *)upload_tensor(E, p + "exp_probs_b.bias", stage, SB);
        W.wq = (const uint8_t *)upload_tensor(E, p + "attn_q.weight", stage, SB);
        W.wk = (const uint8_t *)upload_tensor(E, p + "attn_k.weight", stage, SB);
        W.wv = (const uint8_t *)upload_tensor(E, p + "attn_v.weight", stage, SB);
        W.wo = (const uint8_t *)upload_tensor(E, p + "attn_output.weight", stage, SB);
        W.sh_gate = (const uint8_t *)upload_tensor(E, p + "ffn_gate_shexp.weight", stage, SB);
        W.sh_up = (const uint8_t *)upload_tensor(E, p + "ffn_up_shexp.weight", stage, SB);
        W.sh_down = (const uint8_t *)upload_tensor(E, p + "ffn_down_shexp.weight", stage, SB);
        const GGUFTensor *tv = T_(E, p + "attn_v.weight");
        W.wv_type = tv->type;
        W.wv_rb = sx_row_bytes(tv->type, D);
        const GGUFTensor *tg = T_(E, p + "ffn_gate_exps.weight"), *tu = T_(E, p + "ffn_up_exps.weight"), *td = T_(E, p + "ffn_down_exps.weight");
        const GGUFTensor *tsd = T_(E, p + "ffn_down_shexp.weight");
        if (tg->type != SX_Q4_K || tu->type != SX_Q4_K || (td->type != SX_Q4_K && td->type != SX_Q6_K) || tsd->type != td->type ||
            T_(E, p + "attn_q.weight")->type != SX_Q4_K || T_(E, p + "attn_k.weight")->type != SX_Q4_K ||
            T_(E, p + "attn_output.weight")->type != SX_Q4_K || T_(E, p + "ffn_gate_shexp.weight")->type != SX_Q4_K ||
            T_(E, p + "ffn_up_shexp.weight")->type != SX_Q4_K || (tv->type != SX_Q4_K && tv->type != SX_Q6_K)) {
            sx_log("[sx] unexpected tensor types in layer %d\n", l);
            return false;
        }
        W.down_type = td->type;
        W.down_rb = sx_row_bytes(td->type, NFF);
        W.sz_down = W.down_rb * D;
        W.cls = td->type == SX_Q6_K ? 0 : 1;
        W.off_gate = tg->offset;
        W.off_up = tu->offset;
        W.off_down = td->offset;
        W.skew_gate = (int)(tg->offset & 4095);
        W.skew_up = (int)(tu->offset & 4095);
        W.skew_down = (int)(td->offset & 4095);
    }
    E.out_norm = (float *)upload_tensor(E, "output_norm.weight", stage, SB);
    const GGUFTensor *to = T_(E, "output.weight");
    if (to->type != SX_Q6_K) {
        sx_log("[sx] output.weight is not Q6_K\n");
        return false;
    }
    E.w_output = (const uint8_t *)upload_tensor(E, "output.weight", stage, SB);
    // token embeddings stay in RAM
    const GGUFTensor *te = T_(E, "token_embd.weight");
    E.tok_rb = sx_row_bytes(te->type, D);
    E.tok_embd = (uint8_t *)VirtualAlloc(nullptr, te->nbytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    read_region(E, te->offset, te->nbytes, E.tok_embd, nullptr, stage, SB);
    CK(cudaFreeHost(stage));
    if (E.cfg.verbose) sx_log("[sx] dense weights loaded in %.2f s\n", now() - tl0);

    // decode buffers
    E.d_h = (float *)dev_alloc(E, D * 4);
    E.d_xn = (float *)dev_alloc(E, D * 4);
    E.d_qkv = (float *)dev_alloc(E, QKVD * 4);
    E.d_att = (float *)dev_alloc(E, QDIM * 4);
    E.d_apart = (float *)dev_alloc(E, (size_t)NH * 64 * 132 * 4);
    E.d_o = (float *)dev_alloc(E, D * 4);
    E.d_xn2 = (float *)dev_alloc(E, D * 4);
    E.d_xp1 = (float *)dev_alloc(E, D * 4);
    E.d_xp2 = (float *)dev_alloc(E, D * 4);
    E.d_rl = (float *)dev_alloc(E, 3 * NE * 4);
    E.d_gu = (float *)dev_alloc(E, (NK + 1) * 2 * NFF * 4);
    E.d_ys = (float *)dev_alloc(E, (NK + 1) * D * 4);
    E.d_logits = (float *)dev_alloc(E, (size_t)NV * 4);
    E.d_xq = dev_alloc(E, (QDIM / 32) * 36);
    E.d_xq2 = dev_alloc(E, XQ_BYTES);
    E.d_hq = dev_alloc(E, (NK + 1) * (NFF / 32) * 36);
    E.d_jl_gu = (JobList *)dev_alloc(E, sizeof(JobList));
    E.d_jl_dn = (JobList *)dev_alloc(E, sizeof(JobList));
    E.d_route = (RouteOut *)dev_alloc(E, sizeof(RouteOut) * NL);
    E.d_vtab = (int *)dev_alloc(E, NL * NE * 4);
    E.d_state = (int *)dev_alloc(E, 64);
    E.p_h = (float *)dev_alloc(E, (size_t)T * D * 4);
    E.p_xn = (float *)dev_alloc(E, (size_t)T * D * 4);
    E.p_o = (float *)dev_alloc(E, (size_t)T * D * 4);
    E.p_xn2 = (float *)dev_alloc(E, (size_t)T * D * 4);
    E.p_xp1 = (float *)dev_alloc(E, (size_t)T * D * 4);
    E.p_sh = (float *)dev_alloc(E, (size_t)T * D * 4);
    E.p_qkv = (float *)dev_alloc(E, (size_t)T * QKVD * 4);
    E.p_att = (float *)dev_alloc(E, (size_t)T * QDIM * 4);
    E.p_rl = (float *)dev_alloc(E, (size_t)T * NE * 4);
    E.p_rlp = (float *)dev_alloc(E, (size_t)T * NE * 4);
    E.p_ids = (int *)dev_alloc(E, (size_t)T * NK * 4);
    E.p_pids = (int *)dev_alloc(E, (size_t)T * NK * 4);
    E.p_w = (float *)dev_alloc(E, (size_t)T * NK * 4);
    E.p_pw = (float *)dev_alloc(E, (size_t)T * NK * 4);
    E.p_map = (int *)dev_alloc(E, (size_t)T * NK * 4);
    E.p_grows = (int *)dev_alloc(E, (size_t)T * NK * 4);
    E.p_gu = (float *)dev_alloc(E, (size_t)T * NK * 2 * NFF * 4);
    E.p_y = (float *)dev_alloc(E, (size_t)T * NK * D * 4);
    E.p_xq = dev_alloc(E, (size_t)T * (QDIM / 32) * 36);
    E.p_xq2 = dev_alloc(E, (size_t)T * XQ_BYTES);
    E.p_hq = dev_alloc(E, (size_t)T * NK * (NFF / 32) * 36);
    E.p_gx = dev_alloc(E, (size_t)T * NK * XQ_BYTES);
    for (int i = 0; i < 4; i++) {
        E.p_jl[i] = (JobList *)dev_alloc(E, E.jl_cap_bytes);
        E.hp_jl[i] = (uint8_t *)host_pinned(E.jl_cap_bytes);
    }
    E.hp_ids = (int *)host_pinned((size_t)T * NK * 4);
    E.hp_pids = (int *)host_pinned((size_t)T * NK * 4);
    E.hp_map = (int *)host_pinned((size_t)T * NK * 4);
    E.hp_grows = (int *)host_pinned((size_t)T * NK * 4);
    E.hp_xq2 = (uint8_t *)host_pinned((size_t)T * XQ_BYTES);
    E.hp_y = (float *)host_pinned((size_t)T * NK * D * 4);
    E.hp_emb = (float *)host_pinned((size_t)T * D * 4);
    void *dv;
    E.h_route = (RouteOut *)host_mapped(sizeof(RouteOut) * NL, &dv);
    E.h_route_d = (RouteOut *)dv;
    E.h_xq = (uint8_t *)host_mapped(XQ_BYTES * NL, &dv);
    E.h_xq_d = (uint8_t *)dv;
    E.h_y = (float *)host_mapped((size_t)NK * D * 4, &dv);
    E.h_y_d = (float *)dv;
    E.h_tok = (int *)host_mapped(64, &dv);
    E.h_tok_d = (int *)dv;
    E.h_emb = (float *)host_pinned(D * 4);
    E.h_logits = (float *)host_pinned((size_t)NV * 4);
    for (int l = 0; l < NL; l++) {
        LayerW &W = E.L[l];
        W.jl_qkv = make_static_list(E, {mj(W.wq, 2304, 12, QDIM, D, E.d_xq, 0, E.d_qkv, 0, 1), mj(W.wk, 2304, 12, KVD, D, E.d_xq, 0, E.d_qkv + QDIM, 0, 1),
                                        mj(W.wv, W.wv_rb, W.wv_type, KVD, D, E.d_xq, 0, E.d_qkv + QDIM + KVD, 0, 1)});
        W.jl_o = make_static_list(E, {mj(W.wo, 4608, 12, D, QDIM, E.d_xq, 0, E.d_o, 0, 1)});
        gpu::FxArgs &q = W.fx_qkv;
        q.nm = 3;
        q.nblk = D / 256;
        q.W[0] = W.wq, q.rb[0] = 2304, q.type[0] = 12, q.rows[0] = QDIM, q.y[0] = E.d_qkv;
        q.W[1] = W.wk, q.rb[1] = 2304, q.type[1] = 12, q.rows[1] = KVD, q.y[1] = E.d_qkv + QDIM;
        q.W[2] = W.wv, q.rb[2] = (int64_t)W.wv_rb, q.type[2] = W.wv_type, q.rows[2] = KVD, q.y[2] = E.d_qkv + QDIM + KVD;
        q.x = E.d_xn, q.x_stride = 0, q.y_stride = 0, q.ntok = 1;
        gpu::FxArgs &o = W.fx_o;
        o.nm = 1;
        o.nblk = QDIM / 256;
        o.W[0] = W.wo, o.rb[0] = 4608, o.type[0] = 12, o.rows[0] = D, o.y[0] = E.d_o;
        o.x = E.d_att, o.x_stride = 0, o.y_stride = 0, o.ntok = 1;
    }
    E.d_jl_out = make_static_list(E, {mj(E.w_output, sx_row_bytes(SX_Q6_K, D), 14, NV, D, E.d_xq, 0, E.d_logits, 0, 1)});
    CK(cudaMemset(E.d_vtab, 0xff, NL * NE * 4));
    E.vtab_h.assign(NL * NE, -1);

    // VRAM expert cache: what is left
    CK(cudaMemGetInfo(&vfree, &vtotal));
    const size_t vslot_bytes[2] = {2 * GU_BYTES + sx_row_bytes(SX_Q6_K, NFF) * D, 3 * GU_BYTES};
    size_t vbudget = 0;
    if (E.cfg.vram_cache_gib < 0) {
        const double reserve = E.cfg.vram_reserve_gib * 1073741824.0;
        vbudget = vfree > reserve ? (size_t)(vfree - reserve) : 0;
    } else
        vbudget = (size_t)(E.cfg.vram_cache_gib * 1073741824.0);
    const int nv_pair = (int)(vbudget / (vslot_bytes[0] + vslot_bytes[1]));
    E.vslot_b[0] = vslot_bytes[0], E.vslot_b[1] = vslot_bytes[1];
    if (nv_pair > 0) {
        E.vcore = std::min(nv_pair, 64);
        if (cudaMalloc((void **)&E.vram_mem, (size_t)E.vcore * vslot_bytes[0]) != cudaSuccess) {
            cudaGetLastError();
            E.vram_mem = nullptr;
            E.vcore = 0;
        }
    }
    if (E.vram_mem) {
        // slot index: class 0 at [0, nv_pair), class 1 at [nv_pair, 2 nv_pair); the core is class-0 [0, vcore)
        E.vs.assign(2 * (size_t)nv_pair, VSlotH{});
        E.hv_slots.assign(2 * (size_t)nv_pair, VSlot{});
        for (int i = 0; i < 2 * nv_pair; i++) {
            E.vs[i].cls = i < nv_pair ? 0 : 1;
            E.vs[i].dead = true;
        }
        for (int i = 0; i < E.vcore; i++) vram_set_slot(E, i, E.vram_mem + (size_t)i * vslot_bytes[0]);
        E.vram_bytes = (size_t)E.vcore * vslot_bytes[0];
        const int CHN = 8;
        for (int c = 0; c < 2; c++)
            for (int i0 = c == 0 ? E.vcore : 0; i0 < nv_pair; i0 += CHN) {
                Engine::VChunk ch;
                ch.cls = c;
                ch.first = c * nv_pair + i0;
                ch.n = std::min(CHN, nv_pair - i0);
                ch.bytes = (size_t)ch.n * vslot_bytes[c];
                if (cudaMalloc((void **)&ch.mem, ch.bytes) == cudaSuccess) {
                    ch.live = true;
                    for (int j = 0; j < ch.n; j++) vram_set_slot(E, ch.first + j, ch.mem + (size_t)j * vslot_bytes[c]);
                    E.vram_bytes += ch.bytes;
                } else {
                    cudaGetLastError();
                    ch.mem = nullptr;
                }
                E.vchunks.push_back(ch);
            }
        E.d_vslots = (VSlot *)dev_alloc(E, E.hv_slots.size() * sizeof(VSlot));
        CK(cudaMemcpy(E.d_vslots, E.hv_slots.data(), E.hv_slots.size() * sizeof(VSlot), cudaMemcpyHostToDevice));
    } else
        E.d_vslots = (VSlot *)dev_alloc(E, sizeof(VSlot));
    {
        int live = 0;
        for (const auto &v : E.vs) live += !v.dead;
        E.S.vram_slots = live;
        E.S.vram_slots_active = live;
    }
    E.S.vram_cache_gib = E.vram_bytes / 1073741824.0;
    E.promo = std::vector<Promo>(32);
    for (auto &p : E.promo) {
        CK(cudaEventCreateWithFlags(&p.ev_free, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&p.ev_done, cudaEventDisableTiming));
    }
    if (!E.vs.empty()) {
        const size_t sb = 2 * GU_BYTES + sx_row_bytes(SX_Q6_K, NFF) * D;
        for (int b = 0; b < 2; b++) {
            CK(cudaHostAlloc((void **)&E.pc_stage[b], sb, cudaHostAllocDefault));
            CK(cudaEventCreateWithFlags(&E.pc_ev[b], cudaEventDisableTiming));
        }
        E.pc_th = std::thread(promo_copy_loop, &E);
    }
    // big prefill: host routing buffers (pinned, sized for the context), job arena, staging events, stream thread
    {
        const size_t rn = (size_t)E.ctx * NK;
        E.hb_ids = (int *)host_pinned(rn * 4);
        E.hb_pids = (int *)host_pinned(rn * 4);
        E.hb_rows = (int *)host_pinned(rn * 4);
        E.hb_w = (float *)host_pinned(rn * 4);
        E.hb_roww = (float *)host_pinned(rn * 4);
        const size_t nsub = NE + rn / ((size_t)E.T * NK) + 2;
        E.bjl_cap = nsub * 2 * sizeof(JobList) + 64 * 3 * ((size_t)E.ctx + nsub) + 4096;
        E.hb_jl = (uint8_t *)host_pinned(E.bjl_cap);
        E.stg_ready.resize(E.bigpf_stage);
        E.stg_free.resize(E.bigpf_stage);
        E.stg_cs.resize(E.bigpf_stage);
        for (auto &e : E.stg_ready) CK(cudaEventCreate(&e));
        for (auto &e : E.stg_cs) CK(cudaEventCreate(&e));
        for (auto &e : E.stg_free) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&E.stb, cudaStreamNonBlocking));
        for (auto &e : E.bev) CK(cudaEventCreate(&e));
        for (auto &e : E.pev) CK(cudaEventCreate(&e));
        E.bitems.reset(new BItem[NL * NE]);
        E.bc_th = std::thread(big_copy_loop, &E);
    }

    // RAM expert cache
    E.rslot_bytes[0] = 2 * GUR + sx_row_bytes(SX_Q6_K, NFF) * D + 4096;
    E.rslot_bytes[1] = 3 * GUR;
    MEMORYSTATUSEX ms{sizeof(ms)};
    GlobalMemoryStatusEx(&ms);
    size_t rbudget;
    if (E.cfg.ram_cache_gib > 0) rbudget = (size_t)(E.cfg.ram_cache_gib * 1073741824.0);
    else {
        const double avail = (double)ms.ullAvailPhys - E.cfg.ram_reserve_gib * 1073741824.0 - (double)T * NK * (2 * NFF * 4 + 4096);
        rbudget = avail > 0 ? (size_t)avail : 0;
    }
    const int nr_pair = (int)(rbudget / (E.rslot_bytes[0] + E.rslot_bytes[1]));
    E.ram_bytes = (size_t)nr_pair * (E.rslot_bytes[0] + E.rslot_bytes[1]);
    if (nr_pair < 64) {
        sx_log("[sx] not enough RAM for the expert cache (%.2f GiB available)\n", ms.ullAvailPhys / 1073741824.0);
        return false;
    }
    E.ram_mem = (uint8_t *)VirtualAlloc(nullptr, E.ram_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!E.ram_mem) {
        sx_log("[sx] VirtualAlloc of %.2f GiB failed\n", E.ram_bytes / 1073741824.0);
        return false;
    }
    // keep the cache resident: raise the working-set minimum and lock it (no paging -> no pagefile thrashing)
    {
        SIZE_T wmin = E.ram_bytes + (1536ull << 20), wmax = E.ram_bytes + (4096ull << 20);
        bool ok = SetProcessWorkingSetSizeEx(GetCurrentProcess(), wmin, wmax, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
        bool locked = ok && VirtualLock(E.ram_mem, E.ram_bytes);
        if (E.cfg.verbose) sx_log("[sx] RAM cache %.2f GiB (%d+%d slots) %s\n", E.ram_bytes / 1073741824.0, nr_pair, nr_pair,
                                  locked ? "locked" : "NOT locked");
    }
    {
        uint8_t *p = E.ram_mem;
        for (int c = 0; c < 2; c++) {
            E.rs[c] = std::vector<RSlot>(nr_pair);
            for (int i = 0; i < nr_pair; i++) {
                E.rs[c][i].base = p;
                p += E.rslot_bytes[c];
            }
        }
    }
    if (E.ram_reg) {  // page-lock for the GPU's DMA engine (already VirtualLock'ed); per slot, so the elastic shrink can give one back
        const double tr = now();
        int nreg = 0;
        bool ok = true;
        for (int i = 0; i < nr_pair && ok; i++)
            for (int c = 0; c < 2 && ok; c++) {
                RSlot &rs = E.rs[c][i];
                if (cudaHostRegister(rs.base, E.rslot_bytes[c], cudaHostRegisterDefault) == cudaSuccess) {
                    rs.reg = true;
                    nreg++;
                } else {
                    cudaGetLastError();
                    ok = false;
                }
            }
        E.ram_nreg = nreg;
        E.t_ram_reg = now() - tr;
        if (E.cfg.verbose) sx_log("[sx] RAM cache: %d of %d slots registered for DMA in %.2f s\n", nreg, 2 * nr_pair, E.t_ram_reg);
    }
    E.S.ram_slots = 2 * nr_pair;
    E.S.ram_cache_gib = E.ram_bytes / 1073741824.0;
    E.S.ram_slots_active = 2 * nr_pair;
    {
        char eb[32];
        if (GetEnvironmentVariableA("SX_RAMLOW_MB", eb, sizeof(eb)) > 0) E.ram_low = (int64_t)atoi(eb) << 20;
        E.ram_target = std::max<int64_t>(E.ram_target, E.ram_low + (1ll << 30));
        E.ram_regrow = (int64_t)(std::max(E.cfg.ram_reserve_gib, 3.0) * 1073741824.0) + (512ll << 20);
    }

    // CPU buffers
    E.xact_dec.alloc(D);
    E.dec_xin[0] = &E.xact_dec;
    E.xact_pf.resize(T);
    for (auto &a : E.xact_pf) a.alloc(D);
    E.hq_rows.resize((size_t)T * NK);
    for (auto &a : E.hq_rows) a.alloc(NFF);
    E.gu_rows = (float *)_aligned_malloc((size_t)T * NK * 2 * NFF * 4, 64);
    E.xin_ptrs.assign((size_t)T * NK, &E.xact_dec);
    E.hin_ptrs.resize((size_t)T * NK);
    for (size_t i = 0; i < E.hin_ptrs.size(); i++) E.hin_ptrs[i] = &E.hq_rows[i];
    E.pool = std::make_unique<SpinPool>(nth, E.lps, 1500.0);  // spin through the GPU phase between layers
    if (E.cfg.verbose)
        sx_log("[sx] threads %d (VNNI %d), VRAM expert slots %d (%.2f GiB), RAM expert slots %d (%.2f GiB)\n", nth, (int)cpu_has_vnni(),
               E.S.vram_slots, E.vram_bytes / 1073741824.0, 2 * nr_pair, E.ram_bytes / 1073741824.0);
    {
        int64_t b = 0, us = 0;
        if (vram_query(E, b, us) && E.cfg.verbose)
            sx_log("[sx] video memory budget %lld MiB, usage %lld MiB (elastic VRAM cache %s, %d releasable chunks)\n", (long long)(b >> 20),
                   (long long)(us >> 20), E.velastic ? "on" : "off", (int)E.vchunks.size());
    }
    CK(cudaDeviceSynchronize());
    if (E.graphs && !build_graphs(E)) {
        sx_log("[sx] CUDA graph capture failed (%s); using direct launches\n", cudaGetErrorString(cudaGetLastError()));
        E.graphs = false;
    }
    CK(cudaDeviceSynchronize());
    {
        char kb[8] = {0};
        if (GetEnvironmentVariableA("SX_KBENCH", kb, sizeof(kb)) > 0 && kb[0] == '1') {
            E.ka_last = now();  // keep-alive on: measure at full clocks
            Sleep(300);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            auto bench = [&](const char *name, double mb, int it, auto fn) {
                for (int i = 0; i < 5; i++) fn();
                cudaEventRecord(e0, E.st);
                for (int i = 0; i < it; i++) fn();
                cudaEventRecord(e1, E.st);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                const double us = 1e3 * ms / it;
                sx_log("[kbench] %-28s %8.1f us  %6.1f GB/s\n", name, us, mb * 1e6 / (us * 1e-6) / 1e9);
            };
            {   // numerical self-test of gemv_fx against a double-precision CPU product (layer 0: Q4_K q/k/o, Q6_K v)
                const LayerW &W0 = E.L[0];
                auto deq_row = [&](const uint8_t *dev_row, int type, int ncols, std::vector<double> &out) {
                    const size_t rb = type == 12 ? (size_t)ncols / 256 * 144 : (size_t)ncols / 256 * 210;
                    std::vector<uint8_t> h(rb);
                    CK(cudaMemcpy(h.data(), dev_row, rb, cudaMemcpyDeviceToHost));
                    out.assign(ncols, 0.0);
                    if (type == 12) {
                        std::vector<float> f(ncols);
                        cpu_dequant_q4k_row(h.data(), ncols, f.data());
                        for (int i = 0; i < ncols; i++) out[i] = f[i];
                    } else {
                        for (int b = 0; b < ncols / 256; b++) {
                            const uint8_t *B = h.data() + (size_t)b * 210, *ql = B, *qh = B + 128;
                            const int8_t *sc = (const int8_t *)(B + 192);
                            uint16_t dh;
                            memcpy(&dh, B + 208, 2);
                            const double d = (double)sx_h2f(dh);
                            for (int n = 0; n < 2; n++)
                                for (int l = 0; l < 32; l++) {
                                    const int is = l / 16;
                                    const int q1 = ((ql[64 * n + l] & 0xF) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32;
                                    const int q2 = ((ql[64 * n + l + 32] & 0xF) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32;
                                    const int q3 = ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32;
                                    const int q4 = ((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32;
                                    double *y = out.data() + 256 * b + 128 * n;
                                    y[l] = d * sc[8 * n + is] * q1;
                                    y[l + 32] = d * sc[8 * n + is + 2] * q2;
                                    y[l + 64] = d * sc[8 * n + is + 4] * q3;
                                    y[l + 96] = d * sc[8 * n + is + 6] * q4;
                                }
                        }
                    }
                };
                const int NTT = 100;
                std::vector<float> xh((size_t)NTT * QDIM);
                for (size_t i = 0; i < xh.size(); i++) xh[i] = (float)(sin(0.37 * i) * (1.0 + 4.0 * ((i % 97) == 0)));
                CK(cudaMemcpy(E.d_xn, xh.data(), D * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(E.d_att, xh.data(), QDIM * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(E.p_xn, xh.data(), (size_t)NTT * D * 4, cudaMemcpyHostToDevice));
                gpu::gemv_fx(W0.fx_qkv, E.st);
                gpu::gemv_fx(W0.fx_o, E.st);
                gpu::FxArgs fa = W0.fx_qkv;
                fa.x = E.p_xn, fa.x_stride = D, fa.y[0] = E.p_qkv, fa.y[1] = E.p_qkv + QDIM, fa.y[2] = E.p_qkv + QDIM + KVD;
                fa.y_stride = QKVD, fa.ntok = NTT;
                gpu::gemv_fx(fa, E.st);
                CK(cudaDeviceSynchronize());
                std::vector<float> yq(QKVD), yo(D), yp((size_t)NTT * QKVD);
                CK(cudaMemcpy(yq.data(), E.d_qkv, QKVD * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(yo.data(), E.d_o, D * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(yp.data(), E.p_qkv, (size_t)NTT * QKVD * 4, cudaMemcpyDeviceToHost));
                double emax = 0;
                std::vector<double> wr;
                auto check = [&](const uint8_t *Wb, size_t rb, int type, int ncols, int row, const float *x, float got) {
                    deq_row(Wb + (size_t)row * rb, type, ncols, wr);
                    double ref = 0, mag = 0;
                    for (int i = 0; i < ncols; i++) ref += wr[i] * x[i], mag += fabs(wr[i] * x[i]);
                    emax = std::max(emax, fabs(ref - got) / mag);
                };
                for (int r = 0; r < QDIM; r += 509) check(W0.wq, 2304, 12, D, r, xh.data(), yq[r]);
                for (int r = 0; r < KVD; r += 97) check(W0.wk, 2304, 12, D, r, xh.data(), yq[QDIM + r]);
                for (int r = 0; r < KVD; r += 97) check(W0.wv, W0.wv_rb, W0.wv_type, D, r, xh.data(), yq[QDIM + KVD + r]);
                for (int r = 0; r < D; r += 211) check(W0.wo, 4608, 12, QDIM, r, xh.data(), yo[r]);
                for (int t = 0; t < NTT; t += 13) {
                    for (int r = 3; r < QDIM; r += 1531) check(W0.wq, 2304, 12, D, r, xh.data() + (size_t)t * D, yp[(size_t)t * QKVD + r]);
                    for (int r = 5; r < KVD; r += 331) check(W0.wv, W0.wv_rb, W0.wv_type, D, r, xh.data() + (size_t)t * D, yp[(size_t)t * QKVD + QDIM + KVD + r]);
                }
                sx_log("[kbench] gemv_fx self-test (v type %d): max |err| / sum|w*x| = %.3e\n", W0.wv_type, emax);
            }
            const LayerW &W = E.L[20];
            const double qkv_mb = (8192.0 + 1024) * 2304 / 1e6 + 1024.0 * W.wv_rb / 1e6, o_mb = 4096.0 * 4608 / 1e6;
            {   // prefill projections over 256 tokens: 8-token k_gemv_fx passes vs the tiled k_fxmm
                gpu::FxArgs fq = W.fx_qkv;
                fq.x = E.p_xn, fq.x_stride = D, fq.y[0] = E.p_qkv, fq.y[1] = E.p_qkv + QDIM, fq.y[2] = E.p_qkv + QDIM + KVD;
                fq.y_stride = QKVD, fq.ntok = E.T;
                gpu::FxArgs fo = W.fx_o;
                fo.x = E.p_att, fo.x_stride = QDIM, fo.y[0] = E.p_o, fo.y_stride = D, fo.ntok = E.T;
                static const char *nmq[3] = {"qkv gemv_fx 256 tok (8-tok)", "qkv fxmm 256 tok (64x64)", "qkv fxmm2 256 tok (128x64)"};
                static const char *nmo[3] = {"o gemv_fx 256 tok (8-tok)", "o fxmm 256 tok (64x64)", "o fxmm2 256 tok (128x64)"};
                std::vector<float> yr((size_t)E.T * QKVD), y2((size_t)E.T * QKVD);
                for (int mm = 0; mm < 3; mm++) {
                    gpu::gemv_fx_set_mm(mm);
                    bench(nmq[mm], qkv_mb, 5, [&] { gpu::gemv_fx(fq, E.st); });
                    bench(nmo[mm], o_mb, 5, [&] { gpu::gemv_fx(fo, E.st); });
                    CK(cudaStreamSynchronize(E.st));
                    CK(cudaMemcpy(mm == 0 ? yr.data() : y2.data(), E.p_qkv, yr.size() * 4, cudaMemcpyDeviceToHost));
                    if (mm > 0) {
                        double em = 0, am = 0;
                        for (size_t i = 0; i < yr.size(); i++) {
                            em = std::max(em, (double)fabsf(yr[i] - y2[i]));
                            am = std::max(am, (double)fabsf(yr[i]));
                        }
                        sx_log("[kbench]   %s vs 8-token passes: max|diff| %.3e (max|y| %.2f)\n", nmq[mm], em, am);
                    }
                }
                gpu::gemv_fx_set_mm(2);
            }
            bench("qkv mmvq (4 warps/row)", qkv_mb, 200, [&] { gpu::mmvq(W.jl_qkv, QKVD, 1, E.st); });
            bench("qkv mmvq_w (warp/row)", qkv_mb, 200, [&] { gpu::mmvq_w(W.jl_qkv, QKVD, E.st); });
            bench("qkv mmvq_wn (unrolled)", qkv_mb, 200, [&] { gpu::mmvq_wn(W.jl_qkv, QKVD, 16, E.st); });
            bench("o mmvq (4 warps/row)", o_mb, 200, [&] { gpu::mmvq(W.jl_o, D, 1, E.st); });
            bench("o mmvq_w (warp/row)", o_mb, 200, [&] { gpu::mmvq_w(W.jl_o, D, E.st); });
            bench("o mmvq_wn (unrolled)", o_mb, 200, [&] { gpu::mmvq_wn(W.jl_o, D, 32, E.st); });
            for (int R : {1, 2, 4}) {
                gpu::gemv_fx_set_rows(R);
                char nm[64];
                snprintf(nm, sizeof nm, "qkv gemv_fx (f32 acts) R=%d", R);
                bench(nm, qkv_mb, 200, [&] { gpu::gemv_fx(W.fx_qkv, E.st); });
                snprintf(nm, sizeof nm, "o gemv_fx (f32 acts) R=%d", R);
                bench(nm, o_mb, 200, [&] { gpu::gemv_fx(W.fx_o, E.st); });
            }
            gpu::gemv_fx_set_rows(1);
            {
                gpu::FxArgs fa = W.fx_qkv;
                fa.x = E.p_xn, fa.x_stride = D, fa.y[0] = E.p_qkv, fa.y[1] = E.p_qkv + QDIM, fa.y[2] = E.p_qkv + QDIM + KVD;
                fa.y_stride = QKVD, fa.ntok = 100;
                bench("qkv gemv_fx x100 tokens", qkv_mb, 10, [&] { gpu::gemv_fx(fa, E.st); });
            }
            bench("head mmvq", 660.6, 20, [&] { gpu::mmvq(E.d_jl_out, NV, 1, E.st); });
            bench("head mmvq_w", 660.6, 20, [&] { gpu::mmvq_w(E.d_jl_out, NV, E.st); });
            bench("head mmvq_wn (unrolled)", 660.6, 20, [&] { gpu::mmvq_wn(E.d_jl_out, NV, 16, E.st); });
            bench("norm_q8", 0.05, 200, [&] { gpu::norm_q8(E.d_h, nullptr, EPS, W.attn_norm, nullptr, E.d_xq, nullptr, nullptr, nullptr, nullptr, E.st); });
            bench("router gemv x2", 4.2, 200, [&] { gpu::gemv_f32_2(W.router, E.d_xn2, E.d_rl, E.L[21].router, E.d_xp1, E.d_rl + NE, NE, D, E.st); });
            {   // split-K attention: numerical self-test against the one-block-per-KV-head kernel, then timing by position
                const int P = std::min(E.ctx - 1, 8191);
                std::vector<uint16_t> kvh((size_t)(P + 1) * KVD);
                uint32_t rs = 12345;
                auto rnd = [&] { rs = rs * 1664525u + 1013904223u; return ((rs >> 8) & 0xFFFF) / 32768.0f - 1.0f; };
                CK(cudaStreamSynchronize(E.st));
                for (auto &x : kvh) x = sx_f2h(rnd());
                CK(cudaMemcpy(E.kc, kvh.data(), kvh.size() * 2, cudaMemcpyHostToDevice));
                for (auto &x : kvh) x = sx_f2h(rnd());
                CK(cudaMemcpy(E.vc, kvh.data(), kvh.size() * 2, cudaMemcpyHostToDevice));
                std::vector<float> q(QKVD), o1(QDIM), o2(QDIM);
                for (int pp : {0, 1, 63, 64, 65, 200, 1000, 2047, 4095, P}) {
                    if (pp > P) continue;
                    for (auto &x : q) x = 3.0f * rnd();
                    CK(cudaStreamSynchronize(E.st));  // E.st is non-blocking: plain cudaMemcpy does not wait for it
                    CK(cudaMemcpy(E.d_qkv, q.data(), QKVD * 4, cudaMemcpyHostToDevice));
                    gpu::attn_fused(E.d_qkv, E.kc, E.vc, E.d_xq, NH, NKV, pp, nullptr, E.theta_scale, E.attn_scale, E.st, E.d_att);
                    CK(cudaStreamSynchronize(E.st));
                    CK(cudaMemcpy(o1.data(), E.d_att, QDIM * 4, cudaMemcpyDeviceToHost));
                    gpu::attn_split(E.d_qkv, E.kc, E.vc, E.d_xq, NH, NKV, pp, nullptr, E.theta_scale, E.attn_scale, E.d_apart,
                                    std::max(1, E.asplit), E.st, E.d_att);
                    CK(cudaStreamSynchronize(E.st));
                    CK(cudaMemcpy(o2.data(), E.d_att, QDIM * 4, cudaMemcpyDeviceToHost));
                    double emax = 0, omax = 0;
                    for (int i = 0; i < QDIM; i++) {
                        emax = std::max(emax, (double)fabsf(o1[i] - o2[i]));
                        omax = std::max(omax, (double)fabsf(o1[i]));
                    }
                    sx_log("[kbench] attn split vs fused pos %5d: max |diff| %.3e (max |out| %.3f)\n", pp, emax, omax);
                }
                for (int pp : {200, 1000, 2000, 4000, 8000}) {
                    if (pp > P) continue;
                    const double mb = (pp + 1.0) * KVD * 2 * 2 / 1e6;
                    char nm[64];
                    snprintf(nm, sizeof nm, "attn_fused pos %d", pp);
                    bench(nm, mb, 50, [&] { gpu::attn_fused(E.d_qkv, E.kc, E.vc, E.d_xq, NH, NKV, pp, nullptr, E.theta_scale, E.attn_scale, E.st, E.d_att); });
                    for (int ns : {16, 32, 64}) {
                        snprintf(nm, sizeof nm, "attn_split%d pos %d", ns, pp);
                        bench(nm, mb, 50, [&] {
                            gpu::attn_split(E.d_qkv, E.kc, E.vc, E.d_xq, NH, NKV, pp, nullptr, E.theta_scale, E.attn_scale, E.d_apart, ns, E.st, E.d_att);
                        });
                    }
                }
                {   // tiled prefill attention against k_attention (same K/V): 256 tokens at the start and at late positions
                    const int NTq = E.T;
                    std::vector<float> qq((size_t)NTq * QKVD), a1((size_t)NTq * QDIM), a2((size_t)NTq * QDIM);
                    for (auto &x : qq) x = 3.0f * rnd();
                    CK(cudaStreamSynchronize(E.st));
                    CK(cudaMemcpy(E.p_qkv, qq.data(), qq.size() * 4, cudaMemcpyHostToDevice));
                    auto tma = [&](auto fn) {
                        fn();
                        cudaEventRecord(e0, E.st);
                        for (int i = 0; i < 5; i++) fn();
                        cudaEventRecord(e1, E.st);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        return 1e3 * ms / 5;
                    };
                    for (int p0 : {0, 1000, 3840, P + 1 - NTq}) {
                        if (p0 < 0 || p0 + NTq - 1 > P) continue;
                        gpu::attention(E.p_qkv, E.kc, E.vc, E.p_att, NH, NKV, HD, p0, NTq, QKVD, E.attn_scale, E.st);
                        CK(cudaStreamSynchronize(E.st));
                        CK(cudaMemcpy(a1.data(), E.p_att, a1.size() * 4, cudaMemcpyDeviceToHost));
                        gpu::attention_tile(E.p_qkv, E.kc, E.vc, E.p_att, NH, NKV, p0, NTq, QKVD, E.attn_scale, E.st);
                        CK(cudaStreamSynchronize(E.st));
                        CK(cudaMemcpy(a2.data(), E.p_att, a2.size() * 4, cudaMemcpyDeviceToHost));
                        double emax = 0, omax = 0;
                        for (size_t i = 0; i < a1.size(); i++) {
                            emax = std::max(emax, (double)fabsf(a1[i] - a2[i]));
                            omax = std::max(omax, (double)fabsf(a1[i]));
                        }
                        const double to = tma([&] { gpu::attention(E.p_qkv, E.kc, E.vc, E.p_att, NH, NKV, HD, p0, NTq, QKVD, E.attn_scale, E.st); });
                        const double tt = tma([&] { gpu::attention_tile(E.p_qkv, E.kc, E.vc, E.p_att, NH, NKV, p0, NTq, QKVD, E.attn_scale, E.st); });
                        const double fl = 4.0 * NH * 128 * ((double)NTq * p0 + NTq * (NTq + 1) / 2.0);  // QK + PV flops
                        sx_log("[kbench] prefill attention 256 tok at pos %5d: tile-old max|diff| %.3e (max|out| %.3f) | old %9.1f us, tile "
                               "%9.1f us (%.2f TFLOPS)\n", p0, emax, omax, to, tt, fl / (tt * 1e-6) / 1e12);
                        for (int qsp = 0; qsp < 2; qsp++) {
                            gpu::attention_mma(E.p_qkv, E.kc, E.vc, E.p_att, NH, NKV, p0, NTq, QKVD, E.attn_scale, qsp == 1, E.st);
                            CK(cudaStreamSynchronize(E.st));
                            CK(cudaMemcpy(a2.data(), E.p_att, a2.size() * 4, cudaMemcpyDeviceToHost));
                            double emm = 0, ess = 0, ens = 0;
                            for (size_t i = 0; i < a1.size(); i++) {
                                const double dd = (double)a1[i] - a2[i];
                                emm = std::max(emm, fabs(dd));
                                ess += dd * dd;
                                ens += (double)a1[i] * a1[i];
                            }
                            const double tmm =
                                tma([&] { gpu::attention_mma(E.p_qkv, E.kc, E.vc, E.p_att, NH, NKV, p0, NTq, QKVD, E.attn_scale, qsp == 1, E.st); });
                            sx_log("[kbench]   tensor cores%s: mma-old max|diff| %.3e, rel. rms %.2e | %9.1f us (%.2f TFLOPS)\n",
                                   qsp ? " (Q hi+lo)" : "", emm, sqrt(ess / std::max(ens, 1e-30)), tmm, fl / (tmm * 1e-6) / 1e12);
                        }
                    }
                }
                CK(cudaStreamSynchronize(E.st));
                CK(cudaMemset(E.kc, 0, kvh.size() * 2));
                CK(cudaMemset(E.vc, 0, kvh.size() * 2));
            }
            {   // MMQ (tiled dp4a) against the batch-8 MMVQ on the same q8_1 inputs: identical integer dot products, only the f32
                // summation order differs. Shapes of the big prefill's experts: gate/up 2 x 1280 x 4096 (Q4_K), down 4096 x 1280.
                const int NTm = E.T * NK;
                std::vector<float> hx((size_t)NTm * D);
                uint32_t rng = 12345u;
                for (auto &v : hx) {
                    rng = rng * 1664525u + 1013904223u;
                    v = ((float)(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * 4.0f;
                }
                CK(cudaMemcpy(E.p_y, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
                gpu::quantize_q8_1(E.p_y, E.p_gx, D, NTm, nullptr, E.st);
                CK(cudaStreamSynchronize(E.st));
                std::vector<float> ra((size_t)NTm * D), rq((size_t)NTm * D);  // D >= 2 * NFF: gate+up and down outputs
                auto tmk = [&](auto fn) {
                    for (int i = 0; i < 3; i++) fn();
                    cudaEventRecord(e0, E.st);
                    for (int i = 0; i < 20; i++) fn();
                    cudaEventRecord(e1, E.st);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    return 1e3 * ms / 20;
                };
                auto cmp = [&](size_t cnt, double &emax, double &amax) {
                    emax = 0;
                    amax = 0;
                    for (size_t i = 0; i < cnt; i++) {
                        emax = std::max(emax, (double)fabsf(ra[i] - rq[i]));
                        amax = std::max(amax, (double)fabsf(ra[i]));
                    }
                };
                for (int li : {0, 6}) {
                    const LayerW &WL = E.L[li];
                    for (int ntk : {64, 128, 512, 2048}) {
                        std::vector<MatJob> jv, jq;
                        chunk_jobs(jv, WL.sh_gate, 2304, 12, NFF, D, (const uint8_t *)E.p_gx, D / 32, E.p_gu, 2 * NFF, ntk);
                        chunk_jobs(jv, WL.sh_up, 2304, 12, NFF, D, (const uint8_t *)E.p_gx, D / 32, E.p_gu + NFF, 2 * NFF, ntk);
                        jq.push_back(mj(WL.sh_gate, 2304, 12, NFF, D, E.p_gx, D / 32, E.p_gu, 2 * NFF, ntk));
                        jq.push_back(mj(WL.sh_up, 2304, 12, NFF, D, E.p_gx, D / 32, E.p_gu + NFF, 2 * NFF, ntk));
                        upload_list(E, 0, jv);
                        const int tq = upload_list(E, 1, jq, true);
                        const int nr = 2 * NFF * ((ntk + 7) / 8);
                        gpu::mmvq(E.p_jl[0], nr, 8, E.st);
                        CK(cudaStreamSynchronize(E.st));
                        CK(cudaMemcpy(ra.data(), E.p_gu, (size_t)ntk * 2 * NFF * 4, cudaMemcpyDeviceToHost));
                        gpu::mmq(E.p_jl[1], tq, E.st);
                        CK(cudaStreamSynchronize(E.st));
                        CK(cudaMemcpy(rq.data(), E.p_gu, (size_t)ntk * 2 * NFF * 4, cudaMemcpyDeviceToHost));
                        double emax, amax;
                        cmp((size_t)ntk * 2 * NFF, emax, amax);
                        const double tv = tmk([&] { gpu::mmvq(E.p_jl[0], nr, 8, E.st); });
                        const double tm = tmk([&] { gpu::mmq(E.p_jl[1], tq, E.st); });
                        const double ops = 2.0 * 2 * NFF * D * ntk;
                        sx_log("[kbench] L%d gate+up ntok %4d: mmq-mmvq max|diff| %.2e (max|y| %.2f) | mmvq %8.1f us, mmq %8.1f us (%.1f TOPS)\n",
                               li, ntk, emax, amax, tv, tm, ops / (tm * 1e-6) / 1e12);
                        // down (type of the layer) on swiglu(gate, up)
                        gpu::swiglu_q8(E.p_gu, E.p_hq, NFF, ntk, nullptr, E.st);
                        jv.clear();
                        jq.clear();
                        chunk_jobs(jv, WL.sh_down, WL.down_rb, WL.down_type, D, NFF, (const uint8_t *)E.p_hq, NFF / 32, E.p_y, D, ntk);
                        jq.push_back(mj(WL.sh_down, WL.down_rb, WL.down_type, D, NFF, E.p_hq, NFF / 32, E.p_y, D, ntk));
                        upload_list(E, 2, jv);
                        const int tq2 = upload_list(E, 3, jq, true);
                        const int nr2 = D * ((ntk + 7) / 8);
                        gpu::mmvq(E.p_jl[2], nr2, 8, E.st);
                        CK(cudaStreamSynchronize(E.st));
                        CK(cudaMemcpy(ra.data(), E.p_y, (size_t)ntk * D * 4, cudaMemcpyDeviceToHost));
                        gpu::mmq(E.p_jl[3], tq2, E.st);
                        CK(cudaStreamSynchronize(E.st));
                        CK(cudaMemcpy(rq.data(), E.p_y, (size_t)ntk * D * 4, cudaMemcpyDeviceToHost));
                        cmp((size_t)ntk * D, emax, amax);
                        const double tv2 = tmk([&] { gpu::mmvq(E.p_jl[2], nr2, 8, E.st); });
                        const double tm2 = tmk([&] { gpu::mmq(E.p_jl[3], tq2, E.st); });
                        const double ops2 = 2.0 * D * NFF * ntk;
                        sx_log("[kbench] L%d down Q%d  ntok %4d: mmq-mmvq max|diff| %.2e (max|y| %.2f) | mmvq %8.1f us, mmq %8.1f us (%.1f TOPS)\n",
                               li, WL.down_type == 14 ? 6 : 4, ntk, emax, amax, tv2, tm2, ops2 / (tm2 * 1e-6) / 1e12);
                    }
                }
            }
            if (E.graphs) bench("layer graph (no experts)", qkv_mb + o_mb + 4.2, 100, [&] { cudaGraphLaunch(E.gx[20], E.st); });
            CK(cudaDeviceSynchronize());
        }
    }
    {   // SX_H2DBENCH=1: RAM slot -> VRAM copies exactly as the big prefill's copy thread issues them (3 per expert, 10.2 MB),
        // from pageable (VirtualLock'ed only) and from cudaHostRegister'ed slots
        char hb[8] = {0};
        if (GetEnvironmentVariableA("SX_H2DBENCH", hb, sizeof(hb)) > 0 && hb[0] == '1' && !E.vs.empty() && E.L[0].cls == 0) {
            VSlotH &v = E.vs[0];
            if (v.owner >= 0) {
                gpu::set_int(E.d_vtab + v.owner, -1, E.st);
                E.vtab_h[v.owner] = -1;
                E.ex[v.owner].vram = -1;
                v.owner = -1;
            }
            v.busy = 1;
            CK(cudaStreamSynchronize(E.st));
            uint8_t *dst = v.base;
            const LayerW &W0 = E.L[0];
            std::vector<RSlot *> src;
            for (int i = 0; i < std::min<int>(48, (int)E.rs[0].size()); i++) src.push_back(&E.rs[0][i]);
            auto run = [&](const char *name, int reps) {
                CK(cudaStreamSynchronize(E.stb));
                const double t0 = now();
                double tcall = 0;
                for (int r = 0; r < reps; r++)
                    for (RSlot *rs : src) {
                        const double ta = now();
                        cudaMemcpyAsync(dst, slot_gate(E, *rs, 0), GU_BYTES, cudaMemcpyHostToDevice, E.stb);
                        cudaMemcpyAsync(dst + GU_BYTES, slot_up(E, *rs, 0), GU_BYTES, cudaMemcpyHostToDevice, E.stb);
                        cudaMemcpyAsync(dst + 2 * GU_BYTES, slot_down(E, *rs, 0), W0.sz_down, cudaMemcpyHostToDevice, E.stb);
                        tcall += now() - ta;
                    }
                CK(cudaStreamSynchronize(E.stb));
                const double tt = now() - t0;
                const double gb = (double)reps * src.size() * (2.0 * GU_BYTES + W0.sz_down) / 1e9;
                sx_log("[h2dbench] %-10s %.2f GB in %.3f s = %5.2f GB/s (host time inside the calls %.3f s)\n", name, gb, tt, gb / tt, tcall);
            };
            int was = 0;
            for (RSlot *rs : src)
                if (rs->reg) {
                    cudaHostUnregister(rs->base);
                    rs->reg = false;
                    was++;
                }
            run("pageable", 3);
            run("pageable", 3);
            const double tr = now();
            int ok = 0;
            for (RSlot *rs : src)
                if (cudaHostRegister(rs->base, E.rslot_bytes[0], cudaHostRegisterDefault) == cudaSuccess) {
                    rs->reg = true;
                    ok++;
                } else
                    cudaGetLastError();
            const double trr = now() - tr;
            sx_log("[h2dbench] cudaHostRegister of %d slots (%.2f GB): %.3f s = %.1f GB/s\n", ok, ok * E.rslot_bytes[0] / 1e9, trr,
                   ok * E.rslot_bytes[0] / 1e9 / trr);
            run("registered", 3);
            run("registered", 3);
            // on the fly: register the slot just before its copies, unregister it KK items later (at most KK slots pinned at once),
            // with an idle and with a busy compute stream (does cudaHostUnregister wait for unrelated GPU work?)
            for (int busy = 0; busy < 2; busy++) {
                for (RSlot *rs : src)
                    if (rs->reg) {
                        cudaHostUnregister(rs->base);
                        rs->reg = false;
                    }
                CK(cudaDeviceSynchronize());
                if (busy) gpu::spin(2500000000LL, E.st);  // ~1 s kernel on the compute stream
                const int KK = 8;
                cudaEvent_t ev[KK];
                for (auto &e : ev) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
                double treg = 0, tunreg = 0, tmax = 0;
                const int nit = 3 * (int)src.size();
                const double t0 = now();
                for (int i = 0; i < nit; i++) {
                    RSlot *rs = src[i % src.size()];
                    if (i >= KK) {
                        RSlot *old = src[(i - KK) % src.size()];
                        cudaEventSynchronize(ev[i % KK]);
                        const double ta = now();
                        if (old->reg) {
                            cudaHostUnregister(old->base);
                            old->reg = false;
                        }
                        const double du = now() - ta;
                        tunreg += du;
                        tmax = std::max(tmax, du);
                    }
                    const double tb = now();
                    if (!rs->reg && cudaHostRegister(rs->base, E.rslot_bytes[0], cudaHostRegisterDefault) == cudaSuccess) rs->reg = true;
                    treg += now() - tb;
                    cudaMemcpyAsync(dst, slot_gate(E, *rs, 0), GU_BYTES, cudaMemcpyHostToDevice, E.stb);
                    cudaMemcpyAsync(dst + GU_BYTES, slot_up(E, *rs, 0), GU_BYTES, cudaMemcpyHostToDevice, E.stb);
                    cudaMemcpyAsync(dst + 2 * GU_BYTES, slot_down(E, *rs, 0), W0.sz_down, cudaMemcpyHostToDevice, E.stb);
                    cudaEventRecord(ev[i % KK], E.stb);
                }
                CK(cudaStreamSynchronize(E.stb));
                const double tt = now() - t0;
                const double gb = (double)nit * (2.0 * GU_BYTES + W0.sz_down) / 1e9;
                sx_log("[h2dbench] on-the-fly %s: %.2f GB in %.3f s = %5.2f GB/s | register %.3f ms/slot, unregister %.3f ms/slot (max %.1f ms)\n",
                       busy ? "(busy GPU)" : "(idle GPU)", gb, tt, gb / tt, 1e3 * treg / nit, 1e3 * tunreg / (nit - KK), 1e3 * tmax);
                CK(cudaDeviceSynchronize());
                for (auto &e : ev) cudaEventDestroy(e);
            }
            if (!was)
                for (RSlot *rs : src)
                    if (rs->reg) {
                        cudaHostUnregister(rs->base);
                        rs->reg = false;
                    }
            v.busy = 0;
        }
    }
    return true;
}

}  // namespace

// ================================ C API ======================================================================
SX_API void sx_default_config(sx_config *c) {
    memset(c, 0, sizeof(*c));
    c->ctx = 4096;
    c->ram_cache_gib = 0;
    c->ram_reserve_gib = 5.0;
    c->vram_cache_gib = -1;
    c->vram_reserve_gib = 0.45;
    c->n_threads = 0;
    c->io_qd = 16;
    c->io_chunk_kib = 1024;
    c->prefetch = 1;
    c->half_life = 4;
    c->promote_per_token = 6;
    c->prefill_chunk = 256;
    c->verbose = 1;
    c->trace = 0;
    c->keepalive = 1;
    c->vram_half_life = 32;
}

SX_API void *sx_create(const char *path, const sx_config *cfg) {
    Engine *E = new Engine();
    if (cfg) E->cfg = *cfg;
    else sx_default_config(&E->cfg);
    if (!create_impl(*E, path)) {
        E->ka_stop = true;
        if (E->ka_th.joinable()) E->ka_th.join();
        {
            std::lock_guard<std::mutex> lk(E->pc_mu);
            E->pc_stop = true;
        }
        E->pc_cv.notify_all();
        if (E->pc_th.joinable()) E->pc_th.join();
        delete E;
        return nullptr;
    }
    return E;
}

SX_API void sx_destroy(void *h) {
    Engine *E = (Engine *)h;
    if (!E) return;
    if (E->prof_level >= 2 && E->pk_count > 0) {
        static const char *nm[14] = {"attn_norm", "quant", "qkv_mmvq", "rope_store", "attention", "quant_att", "o_mmvq", "post_norm",
                                     "quant_ffn", "router_gemv", "route_decode", "gu_mmvq", "swiglu", "down_mmvq"};
        double tot = 0;
        for (int i = 0; i < 14; i++) tot += E->pk_acc[i];
        sx_log("[sx] layer-20 GPU kernels (us/token, %d tokens):", E->pk_count);
        for (int i = 0; i < 14; i++) sx_log(" %s %.1f", nm[i], 1e6 * E->pk_acc[i] / E->pk_count);
        sx_log(" | total %.1f\n", 1e6 * tot / E->pk_count);
    }
    E->ka_stop = true;
    if (E->ka_th.joinable()) E->ka_th.join();
    {
        std::lock_guard<std::mutex> lk(E->pc_mu);
        E->pc_stop = true;
    }
    E->pc_cv.notify_all();
    if (E->pc_th.joinable()) E->pc_th.join();
    {
        std::lock_guard<std::mutex> lk(E->bc_mu);
        E->bc_stop = true;
    }
    E->bc_cv.notify_all();
    if (E->bc_th.joinable()) E->bc_th.join();
    cudaDeviceSynchronize();
    E->pool.reset();
    E->io.reset();
    for (int c = 0; c < 2; c++)
        for (auto &rs : E->rs[c])
            if (rs.reg) {
                cudaHostUnregister(rs.base);
                rs.reg = false;
            }
    if (E->ram_mem) VirtualFree(E->ram_mem, 0, MEM_RELEASE);
    if (E->tok_embd) VirtualFree(E->tok_embd, 0, MEM_RELEASE);
    if (E->dxgi) ((IDXGIAdapter3 *)E->dxgi)->Release();
    delete E;
    cudaDeviceReset();
}

SX_API void sx_reset(void *h) { ((Engine *)h)->pos = 0; }
SX_API int sx_pos(void *h) { return ((Engine *)h)->pos; }
SX_API int sx_set_pos(void *h, int pos) {
    Engine &E = *(Engine *)h;
    if (pos >= 0 && pos <= E.pos) E.pos = pos;
    return E.pos;
}

SX_API int sx_prefill(void *h, const int *tokens, int n, float *logits_out) {
    Engine &E = *(Engine *)h;
    if (n <= 0) return -1;
    if (E.pos + n > E.ctx) {
        sx_log("[sx] prompt does not fit in the context\n");
        return -1;
    }
    const double t0 = now();
    E.ka_last = t0;
    E.io->pf_limit = 64;
    int tok = -2;
    ram_elastic(E);
    vram_elastic(E);
    const bool pools_ok = (int)E.rs[0].size() - E.ram_given[0] >= 3 * NE && (int)E.rs[1].size() - E.ram_given[1] >= 3 * NE;
    if (E.bigpf_min > 0 && n >= E.bigpf_min && pools_ok) tok = prefill_big(E, tokens, n, logits_out);
    if (tok == -2)
        for (int c = 0; c < n; c += E.T) {
            const int nt = std::min(E.T, n - c);
            tok = prefill_chunk(E, tokens + c, nt, c + nt == n, logits_out);
        }
    E.scan_layer = -1;
    // start filling free VRAM expert slots with the prompt's hottest experts (background DMA during decode)
    promotions_poll(E);
    promotions_issue(E, std::min(32, vram_free_slots(E)));
    E.S.t_prefill += now() - t0;
    return tok;
}

SX_API int sx_decode(void *h, int token, float *logits_out) {
    Engine &E = *(Engine *)h;
    E.ka_last = now();
    return decode_impl(E, token, logits_out);
}

SX_API void sx_get_stats(void *h, sx_stats *s) {
    Engine &E = *(Engine *)h;
    E.S.io_busy_s = E.io->busy_seconds();
    E.S.io_bytes = (int64_t)E.io->bytes_read();
    int64_t rr = 0, vr = 0;
    for (int c = 0; c < 2; c++)
        for (auto &x : E.rs[c]) rr += x.owner >= 0;
    for (auto &v : E.vs) vr += v.owner >= 0;
    E.S.ram_resident = rr;
    E.S.vram_resident = vr;
    *s = E.S;
}

SX_API void sx_reset_stats(void *h) {
    Engine &E = *(Engine *)h;
    const sx_stats keep = E.S;
    memset(&E.S, 0, sizeof(E.S));
    E.S.ram_cache_gib = keep.ram_cache_gib;
    E.S.vram_cache_gib = keep.vram_cache_gib;
    E.S.ram_slots = keep.ram_slots;
    E.S.vram_slots = keep.vram_slots;
    E.S.ram_slots_active = keep.ram_slots_active;
}

SX_API int sx_get_trace(void *h, int16_t *out, int cap) {
    Engine &E = *(Engine *)h;
    const int n = (int)(E.trace.size() / (NL * NK));
    if (out) memcpy(out, E.trace.data(), (size_t)std::min(n, cap) * NL * NK * 2);
    return n;
}

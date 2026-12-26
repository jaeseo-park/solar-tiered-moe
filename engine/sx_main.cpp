// sx_main.cpp - command-line driver for the sx engine (testing / profiling)
// usage: sx_main <model.gguf> <tokens.txt> <n_gen> [key=value ...]
//   tokens.txt: whitespace-separated prompt token ids
//   keys: ram=<GiB> vram=<GiB> threads=<n> qd=<n> prefetch=<0|1|2> ctx=<n> trace=<file> logits=<file> repeat=<n>
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "engine.h"
#include "common.h"

static std::string to_utf8(const wchar_t *w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}
static FILE *fopen_u8(const std::string &p, const wchar_t *mode) {
    int n = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, w.data(), n);
    return _wfopen(w.c_str(), mode);
}

int wmain(int argc, wchar_t **wargv) {
    std::vector<std::string> args8;
    for (int i = 0; i < argc; i++) args8.push_back(to_utf8(wargv[i]));
    std::vector<char *> argv_v;
    for (auto &s : args8) argv_v.push_back(s.data());
    char **argv = argv_v.data();
    if (argc < 4) {
        fprintf(stderr, "usage: sx_main <model.gguf> <tokens.txt> <n_gen> [key=value ...]\n");
        return 1;
    }
    SetConsoleOutputCP(65001);
    sx_config cfg;
    sx_default_config(&cfg);
    std::string trace_file, logits_file;
    int repeat = 1;
    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos) continue;
        std::string k = a.substr(0, eq), v = a.substr(eq + 1);
        if (k == "ram") cfg.ram_cache_gib = atof(v.c_str());
        else if (k == "ramres") cfg.ram_reserve_gib = atof(v.c_str());
        else if (k == "vram") cfg.vram_cache_gib = atof(v.c_str());
        else if (k == "vramres") cfg.vram_reserve_gib = atof(v.c_str());
        else if (k == "threads") cfg.n_threads = atoi(v.c_str());
        else if (k == "qd") cfg.io_qd = atoi(v.c_str());
        else if (k == "chunk") cfg.io_chunk_kib = atoi(v.c_str());
        else if (k == "prefetch") cfg.prefetch = atoi(v.c_str());
        else if (k == "ctx") cfg.ctx = atoi(v.c_str());
        else if (k == "hl") cfg.half_life = atoi(v.c_str());
        else if (k == "promote") cfg.promote_per_token = atoi(v.c_str());
        else if (k == "trace") { cfg.trace = 1; trace_file = v; }
        else if (k == "logits") logits_file = v;
        else if (k == "repeat") repeat = atoi(v.c_str());
        else if (k == "ka") cfg.keepalive = atoi(v.c_str());
        else if (k == "vhl") cfg.vram_half_life = atoi(v.c_str());
    }
    std::vector<int> toks;
    {
        FILE *f = fopen_u8(argv[2], L"r");
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
        int t;
        while (fscanf(f, "%d", &t) == 1) toks.push_back(t);
        fclose(f);
    }
    const int n_gen = atoi(argv[3]);
    double t0 = sx_now();
    void *h = sx_create(argv[1], &cfg);
    if (!h) { fprintf(stderr, "sx_create failed\n"); return 1; }
    printf("load %.2f s\n", sx_now() - t0);
    std::vector<float> logits(196608);
    FILE *lf = logits_file.empty() ? nullptr : fopen_u8(logits_file, L"wb");
    for (int rep = 0; rep < repeat; rep++) {
        sx_reset(h);
        sx_reset_stats(h);
        double tp = sx_now();
        int tok = sx_prefill(h, toks.data(), (int)toks.size(), lf ? logits.data() : nullptr);
        double ttft = sx_now() - tp;
        if (lf) fwrite(logits.data(), 4, logits.size(), lf);
        printf("[run %d] prefill %zu tokens: %.3f s  first token %d\n", rep, toks.size(), ttft, tok);
        std::vector<int> out{tok};
        double td = sx_now();
        std::vector<double> per;
        for (int i = 1; i < n_gen; i++) {
            double ti = sx_now();
            tok = sx_decode(h, tok, lf ? logits.data() : nullptr);
            per.push_back(sx_now() - ti);
            if (lf) fwrite(logits.data(), 4, logits.size(), lf);
            out.push_back(tok);
            if (tok == 2) break;
        }
        double dt = sx_now() - td;
        sx_stats s;
        sx_get_stats(h, &s);
        printf("[run %d] decode %zu tokens: %.3f s = %.3f tok/s\n", rep, per.size(), dt, per.size() / std::max(dt, 1e-9));
        printf("tokens:");
        for (int t : out) printf(" %d", t);
        printf("\n");
        const double nsel = (double)(s.sel_vram + s.sel_ram + s.sel_inflight + s.sel_miss);
        printf("sel: vram %.1f%% ram %.1f%% inflight %.1f%% miss %.1f%% | NVMe demand %.2f GB prefetch %.2f GB (%.3f GB/tok) | prefetch issued %lld used %lld | promo %lld\n",
               100 * s.sel_vram / std::max(nsel, 1.0), 100 * s.sel_ram / std::max(nsel, 1.0), 100 * s.sel_inflight / std::max(nsel, 1.0),
               100 * s.sel_miss / std::max(nsel, 1.0), s.bytes_demand / 1e9, s.bytes_prefetch / 1e9,
               (s.bytes_demand + s.bytes_prefetch) / 1e9 / std::max<int64_t>(1, s.tokens_decoded + s.tokens_prefilled), (long long)s.prefetch_issued,
               (long long)s.prefetch_used, (long long)s.promotions);
        printf("time: decode %.3f gpu_wait %.3f cpu %.3f prefill %.3f | io busy %.2f s, %.2f GB | ram %lld/%d vram %lld/%d\n", s.t_decode, s.t_gpu_wait, s.t_cpu,
               s.t_prefill, s.io_busy_s, s.io_bytes / 1e9, (long long)s.ram_resident, s.ram_slots, (long long)s.vram_resident, s.vram_slots);
        const double nl = std::max<double>(1.0, (double)s.tokens_decoded * 48);
        printf("decode/layer: gpu_wait %.3f ms, setup %.3f ms, cpu %.3f ms (stall %.3f ms in %lld of %.0f layers) | head %.2f ms/tok | gpu front %.3f ms/layer\n",
               1e3 * s.t_dec_gpu_wait / nl, 1e3 * s.t_dec_setup / nl, 1e3 * s.t_dec_cpu / nl, 1e3 * s.t_dec_stall / nl, (long long)s.dec_layers_stalled, nl,
               1e3 * s.t_dec_head / std::max<int64_t>(1, s.tokens_decoded), 1e3 * s.t_gpu_front / nl);
        printf("decode NVMe: demand %.3f GB/tok prefetch %.3f GB/tok | prefetch issued %lld used %lld\n",
               s.dec_bytes_demand / 1e9 / std::max<int64_t>(1, s.tokens_decoded), s.dec_bytes_prefetch / 1e9 / std::max<int64_t>(1, s.tokens_decoded),
               (long long)s.dec_prefetch_issued, (long long)s.dec_prefetch_used);
        printf("pred precision by rank (all):    ");
        for (int i = 0; i < 8; i++) printf(" %.2f", s.pred_hit[i] / (double)std::max<int64_t>(1, s.pred_tot[i]));
        printf("\npred precision by rank (non-res): ");
        for (int i = 0; i < 8; i++) printf(" %.2f(%lld)", s.pred_nr_hit[i] / (double)std::max<int64_t>(1, s.pred_nr_tot[i]), (long long)s.pred_nr_tot[i]);
        printf("\n");
        fflush(stdout);
    }
    if (lf) fclose(lf);
    if (!trace_file.empty()) {
        int n = sx_get_trace(h, nullptr, 0);
        std::vector<int16_t> tr((size_t)n * 48 * 8);
        sx_get_trace(h, tr.data(), n);
        FILE *f = fopen_u8(trace_file, L"wb");
        fwrite(tr.data(), 2, tr.size(), f);
        fclose(f);
        printf("trace: %d tokens -> %s\n", n, trace_file.c_str());
    }
    sx_destroy(h);
    return 0;
}

// dio.cpp - unbuffered overlapped NVMe reader
#define NOMINMAX
#include <windows.h>
#include "dio.h"
#include "gguf.h"

static const ULONG_PTR KEY_IO = 1, KEY_WAKE = 2;

bool DirectReader::open(const std::string &path_utf8, int max_qd, int affinity_lp, std::string &err) {
    HANDLE h = CreateFileW(sx_utf8_to_wide(path_utf8).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "CreateFile(NO_BUFFERING) failed"; return false; }
    // sector size of the volume: unbuffered I/O needs offsets/sizes/buffers aligned to it (use >= 4096)
    DWORD spc, bps, fc, tc;
    std::wstring w = sx_utf8_to_wide(path_utf8);
    wchar_t root[4] = {w.size() > 1 ? w[0] : L'C', L':', L'\\', 0};
    if (GetDiskFreeSpaceW(root, &spc, &bps, &fc, &tc)) align_ = std::max<uint32_t>(4096, bps);
    HANDLE io = CreateIoCompletionPort(h, nullptr, KEY_IO, 1);
    if (!io) { CloseHandle(h); err = "CreateIoCompletionPort failed"; return false; }
    h_ = h; iocp_ = io; max_qd_ = max_qd;
    slots_.resize(max_qd);
    for (auto &s : slots_) s.used = false;
    th_ = std::thread([this, affinity_lp] { loop(affinity_lp); });
    return true;
}

DirectReader::~DirectReader() {
    if (iocp_) {
        stop_ = true;
        PostQueuedCompletionStatus((HANDLE)iocp_, 0, KEY_WAKE, nullptr);
        if (th_.joinable()) th_.join();
        CloseHandle((HANDLE)iocp_);
    }
    if (h_) CloseHandle((HANDLE)h_);
}

void DirectReader::submit(uint64_t off, uint32_t size, void *dst, IoTicket *t, bool demand) {
    t->pending.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(mu_);
        (demand ? qd_ : qp_).push_back({off, size, dst, t, !demand});
    }
    PostQueuedCompletionStatus((HANDLE)iocp_, 0, KEY_WAKE, nullptr);
}

void DirectReader::promote(IoTicket *t) {
    bool moved = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = qp_.begin(); it != qp_.end();) {
            if (it->t == t) { Req q = *it; q.pf = false; qd_.push_back(q); it = qp_.erase(it); moved = true; }
            else ++it;
        }
    }
    if (moved) PostQueuedCompletionStatus((HANDLE)iocp_, 0, KEY_WAKE, nullptr);
}

int DirectReader::cancel(IoTicket *t) {
    int n = 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = qp_.begin(); it != qp_.end();) {
        if (it->t == t) { it = qp_.erase(it); n++; }
        else ++it;
    }
    if (n) t->pending.fetch_sub(n);
    return n;
}

double DirectReader::busy_seconds() const {
    std::lock_guard<std::mutex> lk(busy_mu_);
    return busy_acc_ + (busy_since_ >= 0 ? sx_now() - busy_since_ : 0.0);
}

// called on the I/O thread only
bool DirectReader::issue_one() {
    int si = -1;
    for (int i = 0; i < max_qd_; i++) if (!slots_[i].used) { si = i; break; }
    if (si < 0) return false;
    Req r;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!qd_.empty()) { r = qd_.front(); qd_.pop_front(); }
        else if (!qp_.empty() && pf_inflight_ < pf_limit) { r = qp_.front(); qp_.pop_front(); }
        else return false;
    }
    Slot &s = slots_[si];
    memset(&s.ov, 0, sizeof(s.ov));
    s.ov.Offset = (DWORD)r.off; s.ov.OffsetHigh = (DWORD)(r.off >> 32);
    s.r = r; s.used = true;
    if (r.pf) pf_inflight_++;
    if (inflight_.fetch_add(1) == 0) { std::lock_guard<std::mutex> lk(busy_mu_); busy_since_ = sx_now(); }
    if (!ReadFile((HANDLE)h_, r.dst, r.size, nullptr, &s.ov) && GetLastError() != ERROR_IO_PENDING) {
        sx_log("[dio] ReadFile failed err=%lu off=%llu size=%u\n", GetLastError(), (unsigned long long)r.off, r.size);
        s.used = false;
        if (r.pf) pf_inflight_--;
        if (inflight_.fetch_sub(1) == 1) { std::lock_guard<std::mutex> lk(busy_mu_); busy_acc_ += sx_now() - busy_since_; busy_since_ = -1; }
        r.t->failed.store(1);
        r.t->pending.fetch_sub(1);
    }
    return true;
}

void DirectReader::loop(int lp) {
    if (lp >= 0) SetThreadAffinityMask(GetCurrentThread(), 1ull << lp);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    for (;;) {
        while (issue_one()) {}
        DWORD n = 0; ULONG_PTR key = 0; OVERLAPPED *ov = nullptr;
        BOOL ok = GetQueuedCompletionStatus((HANDLE)iocp_, &n, &key, &ov, INFINITE);
        if (key == KEY_WAKE) { if (stop_ && inflight_.load() == 0) return; continue; }
        if (!ov) continue;
        Slot *s = CONTAINING_RECORD(ov, Slot, ov);
        IoTicket *t = s->r.t;
        if (!ok || n < s->r.size) {
            // a short read can only happen at the end of the file; the requested sizes stay inside it
            if (!ok) { sx_log("[dio] read failed err=%lu\n", GetLastError()); t->failed.store(1); }
        }
        bytes_ += n;
        n_done_++;
        s->used = false;
        if (s->r.pf) pf_inflight_--;
        if (inflight_.fetch_sub(1) == 1) { std::lock_guard<std::mutex> lk(busy_mu_); busy_acc_ += sx_now() - busy_since_; busy_since_ = -1; }
        t->pending.fetch_sub(1, std::memory_order_release);
        if (stop_ && inflight_.load() == 0) return;
    }
}

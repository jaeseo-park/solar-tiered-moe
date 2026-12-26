// dio.h - unbuffered overlapped NVMe reader (FILE_FLAG_NO_BUFFERING | OVERLAPPED, IOCP) with a two-level priority queue
#pragma once
#include "common.h"
#include <atomic>
#include <deque>
#include <mutex>
#include <thread>

struct IoTicket {
    std::atomic<int> pending{0};   // outstanding reads of this ticket; 0 = all done
    std::atomic<int> failed{0};
    int tag = -1;                  // user tag (expert key)
};

class DirectReader {
public:
    // max_qd: reads in flight on the device; affinity_lp: logical processor of the completion thread (-1 = any)
    bool open(const std::string &path_utf8, int max_qd, int affinity_lp, std::string &err);
    ~DirectReader();
    // offset, size and dst must be aligned to align(); demand = true goes ahead of every queued prefetch
    void submit(uint64_t offset, uint32_t size, void *dst, IoTicket *t, bool demand);
    // move every queued (not yet issued) read of ticket t to the demand queue
    void promote(IoTicket *t);
    // drop queued (not yet issued) prefetch reads of ticket t; returns number dropped (their pending count is decremented)
    int cancel(IoTicket *t);
    uint32_t align() const { return align_; }
    uint64_t bytes_read() const { return bytes_.load(); }
    uint64_t reads_done() const { return n_done_.load(); }
    double busy_seconds() const;  // time with >= 1 read in flight
    int in_flight() const { return inflight_.load(); }
private:
    struct Req { uint64_t off; uint32_t size; void *dst; IoTicket *t; bool pf; };
    struct Slot { OVERLAPPED ov; Req r; bool used; };
    int pf_inflight_ = 0;  // I/O thread only
  public:
    std::atomic<int> pf_limit{64};  // prefetch reads in flight at most (the rest of the queue depth is kept for demand reads)
  private:
    void *h_ = nullptr, *iocp_ = nullptr;
    uint32_t align_ = 4096;
    int max_qd_ = 8;
    std::vector<Slot> slots_;
    std::deque<Req> qd_, qp_;  // demand, prefetch
    std::mutex mu_;
    std::thread th_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> bytes_{0}, n_done_{0};
    std::atomic<int> inflight_{0};
    double busy_acc_ = 0, busy_since_ = -1;
    mutable std::mutex busy_mu_;
    void loop(int lp);
    bool issue_one();
};

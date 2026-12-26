// gguf.cpp - GGUF header parser
#define NOMINMAX
#include <windows.h>
#include <cstdarg>
#include "gguf.h"

double sx_now() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static FILE *g_logf = nullptr;
void sx_log(const char *fmt, ...) {
    char buf[2048];
    va_list ap; va_start(ap, fmt); vsnprintf(buf, sizeof(buf), fmt, ap); va_end(ap);
    fputs(buf, stderr); fflush(stderr);
    if (g_logf) { fputs(buf, g_logf); fflush(g_logf); }
}

std::wstring sx_utf8_to_wide(const std::string &s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

namespace {
struct Reader {
    HANDLE h = INVALID_HANDLE_VALUE;
    std::vector<uint8_t> buf;
    size_t pos = 0, len = 0;
    uint64_t file_pos = 0;  // file offset of buf[0]
    bool fill(size_t need) {
        if (len - pos >= need) return true;
        // shift and read more
        memmove(buf.data(), buf.data() + pos, len - pos);
        file_pos += pos; len -= pos; pos = 0;
        if (buf.size() < need + (1 << 20)) buf.resize(need + (4 << 20));
        DWORD got = 0;
        if (!ReadFile(h, buf.data() + len, (DWORD)(buf.size() - len), &got, nullptr)) return false;
        len += got;
        return len - pos >= need;
    }
    template <class T> bool rd(T &v) { if (!fill(sizeof(T))) return false; memcpy(&v, &buf[pos], sizeof(T)); pos += sizeof(T); return true; }
    bool rstr(std::string &s) {
        uint64_t n; if (!rd(n)) return false; if (!fill((size_t)n)) return false;
        s.assign((const char *)&buf[pos], (size_t)n); pos += (size_t)n; return true;
    }
    bool skip(uint64_t n) { while (n > 0) { size_t k = (size_t)std::min<uint64_t>(n, 1 << 20); if (!fill(k)) return false; pos += k; n -= k; } return true; }
    uint64_t tell() const { return file_pos + pos; }
};

size_t scalar_size(int t) {
    switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; }
    return 0;
}

bool read_value(Reader &r, int t, GGUFValue &v) {
    v.type = t;
    switch (t) {
        case 0: { uint8_t x; if (!r.rd(x)) return false; v.i = x; v.f = x; return true; }
        case 1: { int8_t x; if (!r.rd(x)) return false; v.i = x; v.f = x; return true; }
        case 2: { uint16_t x; if (!r.rd(x)) return false; v.i = x; v.f = x; return true; }
        case 3: { int16_t x; if (!r.rd(x)) return false; v.i = x; v.f = x; return true; }
        case 4: { uint32_t x; if (!r.rd(x)) return false; v.i = x; v.f = x; return true; }
        case 5: { int32_t x; if (!r.rd(x)) return false; v.i = x; v.f = x; return true; }
        case 6: { float x; if (!r.rd(x)) return false; v.f = x; v.i = (int64_t)x; return true; }
        case 7: { uint8_t x; if (!r.rd(x)) return false; v.b = x != 0; v.i = x; return true; }
        case 8: return r.rstr(v.s);
        case 10: { uint64_t x; if (!r.rd(x)) return false; v.i = (int64_t)x; v.f = (double)x; return true; }
        case 11: { int64_t x; if (!r.rd(x)) return false; v.i = x; v.f = (double)x; return true; }
        case 12: { double x; if (!r.rd(x)) return false; v.f = x; v.i = (int64_t)x; return true; }
        case 9: {
            uint32_t at; uint64_t n; if (!r.rd(at) || !r.rd(n)) return false;
            v.arr_type = (int)at; v.arr_n = n;
            if (at == 8) { for (uint64_t k = 0; k < n; k++) { std::string s; if (!r.rstr(s)) return false; } return true; }
            size_t es = scalar_size((int)at);
            if (es == 0) return false;
            if (n <= 4096 && at != 6 && at != 12) {
                for (uint64_t k = 0; k < n; k++) { GGUFValue e; if (!read_value(r, (int)at, e)) return false; v.arr_i.push_back(e.i); }
                return true;
            }
            return r.skip(n * es);
        }
    }
    return false;
}
}  // namespace

bool GGUFFile::open(const std::string &path_utf8, std::string &err) {
    path = path_utf8;
    Reader r;
    r.h = CreateFileW(sx_utf8_to_wide(path_utf8).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                      FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (r.h == INVALID_HANDLE_VALUE) { err = "cannot open " + path_utf8; return false; }
    LARGE_INTEGER sz; GetFileSizeEx(r.h, &sz); file_size = (uint64_t)sz.QuadPart;
    uint32_t magic, ver; uint64_t n_t, n_kv;
    bool ok = r.rd(magic) && r.rd(ver) && r.rd(n_t) && r.rd(n_kv);
    if (!ok || magic != 0x46554747u) { CloseHandle(r.h); err = "not a GGUF file"; return false; }
    for (uint64_t i = 0; i < n_kv && ok; i++) {
        std::string k; uint32_t t; GGUFValue v;
        ok = r.rstr(k) && r.rd(t) && read_value(r, (int)t, v);
        if (ok) kv[k] = v;
    }
    alignment = (uint32_t)get_i("general.alignment", 32);
    std::vector<uint64_t> rel;
    for (uint64_t i = 0; i < n_t && ok; i++) {
        GGUFTensor t; uint32_t nd, tt; uint64_t off;
        ok = r.rstr(t.name) && r.rd(nd);
        t.nd = (int)nd;
        for (uint32_t d = 0; d < nd && ok; d++) { uint64_t x; ok = r.rd(x); t.ne[d] = (int64_t)x; }
        ok = ok && r.rd(tt) && r.rd(off);
        t.type = (int)tt;
        rel.push_back(off);
        tensors.push_back(t);
    }
    if (!ok) { CloseHandle(r.h); err = "truncated GGUF header"; return false; }
    uint64_t hdr_end = r.tell();
    data_start = (hdr_end + alignment - 1) / alignment * alignment;
    for (size_t i = 0; i < tensors.size(); i++) {
        auto &t = tensors[i];
        t.offset = data_start + rel[i];
        int64_t rows = t.ne[1] * t.ne[2] * t.ne[3];
        t.nbytes = sx_row_bytes(t.type, t.ne[0]) * (uint64_t)rows;
        index[t.name] = (int)i;
    }
    CloseHandle(r.h);
    return true;
}

// common.h - shared definitions for the Solar-Open-100B streaming MoE engine ("sx")
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

#define SX_QK_K 256
#define SX_QK8_1 32

// ggml type ids used by this model
enum sx_type : int { SX_F32 = 0, SX_F16 = 1, SX_Q8_0 = 8, SX_Q4_K = 12, SX_Q5_K = 13, SX_Q6_K = 14, SX_BF16 = 30 };

#pragma pack(push, 1)
struct block_q4_K {           // 144 bytes / 256 weights
    uint16_t d;               // fp16 super-block scale for quantized scales
    uint16_t dmin;            // fp16 super-block scale for quantized mins
    uint8_t scales[12];       // 8 x (6-bit scale, 6-bit min)
    uint8_t qs[128];          // 4-bit quants
};
struct block_q6_K {           // 210 bytes / 256 weights
    uint8_t ql[128];          // lower 4 bits
    uint8_t qh[64];           // upper 2 bits
    int8_t scales[16];        // 8-bit scales per 16 weights
    uint16_t d;               // fp16 super-block scale
};
struct block_q8_1 {           // 36 bytes / 32 activations (llama.cpp CUDA MMVQ activation format)
    uint16_t d;               // fp16 scale
    uint16_t s;               // fp16 d * sum(qs)
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(block_q4_K) == 144, "q4_K");
static_assert(sizeof(block_q6_K) == 210, "q6_K");
static_assert(sizeof(block_q8_1) == 36, "q8_1");

static inline size_t sx_row_bytes(int type, int64_t ncols) {
    switch (type) {
        case SX_F32: return (size_t)ncols * 4;
        case SX_F16: case SX_BF16: return (size_t)ncols * 2;
        case SX_Q8_0: return (size_t)(ncols / 32) * 34;
        case SX_Q4_K: return (size_t)(ncols / 256) * 144;
        case SX_Q5_K: return (size_t)(ncols / 256) * 176;
        case SX_Q6_K: return (size_t)(ncols / 256) * 210;
    }
    return 0;
}

// IEEE half <-> float (host side)
static inline float sx_h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff, f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 31) f = sign | 0x7f800000 | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float r; memcpy(&r, &f, 4); return r;
}
static inline uint16_t sx_f2h(float x) {  // round-to-nearest-even, matches __float2half
    uint32_t f; memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000; int32_t exp = (int32_t)((f >> 23) & 0xff) - 127 + 15; uint32_t man = f & 0x7fffff;
    if (((f >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00 | (man ? 0x200 : 0));
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000; uint32_t shift = (uint32_t)(14 - exp); uint32_t h = man >> shift; uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (man >> 13); uint32_t rem = man & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (uint16_t)h;
}

double sx_now();  // seconds (QPC)
void sx_log(const char *fmt, ...);

// gguf.h - minimal GGUF v3 header reader (metadata + tensor table). No weights are loaded here.
#pragma once
#include "common.h"
#include <map>

struct GGUFTensor {
    std::string name;
    int type = 0;
    int nd = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;   // absolute file offset of the data
    uint64_t nbytes = 0;
};

struct GGUFValue {
    int type = -1;          // gguf value type
    int64_t i = 0;
    double f = 0;
    bool b = false;
    std::string s;
    int arr_type = -1;
    uint64_t arr_n = 0;
    std::vector<int64_t> arr_i;  // only for small int arrays
};

struct GGUFFile {
    std::string path;
    uint64_t file_size = 0;
    uint64_t data_start = 0;
    uint32_t alignment = 32;
    std::map<std::string, GGUFValue> kv;
    std::vector<GGUFTensor> tensors;
    std::map<std::string, int> index;

    bool open(const std::string &path_utf8, std::string &err);
    const GGUFTensor *find(const std::string &name) const {
        auto it = index.find(name);
        return it == index.end() ? nullptr : &tensors[it->second];
    }
    int64_t get_i(const std::string &k, int64_t def) const {
        auto it = kv.find(k); return it == kv.end() ? def : it->second.i;
    }
    double get_f(const std::string &k, double def) const {
        auto it = kv.find(k); return it == kv.end() ? def : it->second.f;
    }
};

std::wstring sx_utf8_to_wide(const std::string &s);

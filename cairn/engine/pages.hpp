#pragma once

#include <cstdint>

namespace basalt::kernels::cairn {
struct Layer {
    int8_t *k, *v;
    uint16_t *ks, *vs;
    float *index, *dead;
    int32_t* last;
    int page_mul, index_stride;
};

struct Cache {
    Layer layers[10];
    const float *cos, *sin;
};

#ifdef __CUDACC__
#define CAIRN_HD __host__ __device__
#else
#define CAIRN_HD
#endif

// The two NEOX halves of a key. R(to) * inverse(R(from)), including
// cancellation of any common table amplitude. Both tables are resident.
struct Phase {
    float c, s;
    CAIRN_HD float x(float a, float b) const { return a * c - b * s; }
    CAIRN_HD float y(float a, float b) const { return a * s + b * c; }
};

CAIRN_HD inline Phase phase(const Cache& cache, int from, int to, int lane) {
    const int i = from * 32 + lane, j = to * 32 + lane;
    const float c = cache.cos[i], s = cache.sin[i], u = cache.cos[j], v = cache.sin[j];
    const float norm = c * c + s * s;
    return {(c * u + s * v) / norm, (c * v - s * u) / norm};
}

CAIRN_HD inline int64_t row(const Layer& layer, int page, int warp) {
    return (int64_t) page * layer.page_mul * 8 + warp;
}

#undef CAIRN_HD
// All ranges are in cells. A false result invalidates the process.
bool move(const Cache& cache, int from, int to, int count);
bool finish(const Cache& cache, int cells);
}  // namespace basalt::kernels::cairn

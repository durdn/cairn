#include "basalt/models/qwen4exp/kernels/cairn.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels::cairn {

__device__ int8_t code(float x, q8_group scale) {
    const int q = scale.sf > 0 ? __float2int_rn(x / scale.sf) : 0;
    return (int8_t) max(-scale.qcap, min(q, scale.qcap));
}

// One warp per head and token. Each block owns a whole chain of pages
// spaced by the deletion width. No other block can overwrite its sources.
__global__ void compact(Cache cache, int from, int to, int count) {
    const Layer& l = cache.layers[blockIdx.y];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, token = warp % 4;
    for (int p = blockIdx.x * 4; p < count; p += from - to) {
        const int src = (from + p) / 4, dst = (to + p) / 4;
        if (p + token < count) {
            const Phase r = phase(cache, from + p + token, to + p + token, lane);
            const int64_t i = row(l, src, warp), j = row(l, dst, warp);
            // Only group zero of K is rotary. Preserve every other bit.
            for (int d = lane; d < 256; d += 32) {
                l.v[j * 256 + d] = l.v[i * 256 + d];
                if (d >= 64) l.k[j * 256 + d] = l.k[i * 256 + d];
            }
            if (lane < 4) {
                l.vs[j * 4 + lane] = l.vs[i * 4 + lane];
                if (lane) l.ks[j * 4 + lane] = l.ks[i * 4 + lane];
            }
            const float scale = f32_from_f16(l.ks[i * 4]);
            const float a = scale * l.k[i * 256 + lane], b = scale * l.k[i * 256 + lane + 32];
            const float x = q8_1_finite(r.x(a, b)), y = q8_1_finite(r.y(a, b));
            float peak = fmaxf(fabsf(x), fabsf(y));
            for (int d = 16; d; d >>= 1)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
            const auto group = q8_group_quant(peak);
            if (!lane) l.ks[j * 4] = group.sbits;
            l.k[j * 256 + lane] = code(x, group);
            l.k[j * 256 + lane + 32] = code(y, group);

            // The pooled key rotates at the block's first position.
            if (!warp && p + 4 <= count) {
                const float* old = l.index + src * l.index_stride;
                float* now = l.index + dst * l.index_stride;
                now[lane] = r.x(old[lane], old[lane + 32]);
                now[lane + 32] = r.y(old[lane], old[lane + 32]);
                now[lane + 64] = old[lane + 64];
                now[lane + 96] = old[lane + 96];
            }
        }
        __syncthreads();
    }
}

__global__ void spare(Cache cache, int blocks) {
    const Layer& l = cache.layers[blockIdx.x];
    l.index[blocks * l.index_stride + threadIdx.x] = l.dead[threadIdx.x];
    if (!threadIdx.x) *l.last = (blocks - 1) * 4;
}

bool move(const Cache& cache, int from, int to, int count) {
    const int chains = min((count + 3) / 4, (from - to) / 4);
    compact<<<dim3(chains, 10), 256>>>(cache, from, to, count);
    return cudaGetLastError() == cudaSuccess;
}

bool finish(const Cache& cache, int cells) {
    spare<<<10, 128>>>(cache, cells / 4);
    return cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}
}  // namespace basalt::kernels::cairn

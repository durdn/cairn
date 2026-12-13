// CPU planner and rotary tests. --gpu also checks the actual CUDA movers
// against the original rows at all heads, layers and live positions.
#include "basalt/model/cairn.hpp"
#include "basalt/models/qwen4exp/kernels/cairn.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include <cuda_runtime_api.h>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

using namespace basalt::kernels;
using namespace basalt::kernels::cairn;
using namespace basalt::model::cairn;

void check(bool good) {
    if (!good) throw std::runtime_error("cache parity failed");
}
void gpu(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
template<class T> struct Array {
    std::vector<T> host;
    T* dev{};
    explicit Array(size_t size) : host(size) {}
    void upload() {
        gpu(cudaMalloc((void**) &dev, host.size() * sizeof(T)));
        gpu(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        auto result = host;
        gpu(cudaMemcpy(result.data(), dev, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
    ~Array() { if (dev) cudaFree(dev); }
};

void trial(int n, int stride, const std::string& cuts, bool device) {
    std::vector<int32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    Plan edit;
    for (auto bad : {"", "4", "0 4", "5 8", "-4 4", "4 9", "8 4", "4 8 4 12", "8 12 4 8",
                     "4 1000", "4 8 x", "4 8 12", "4 8 9999999999999999999 12"}) {
        std::istringstream input(bad);
        check(!plan(input, ids, edit) && edit.ids.empty());
    }
    std::istringstream in(cuts), oracle(cuts);
    check(plan(in, ids, edit));
    std::vector<int> kept(n, 1);
    int lo, hi;
    while (oracle >> lo >> hi) std::fill(kept.begin() + lo, kept.begin() + hi, 0);
    std::vector<int> expected;
    for (int i = 0; i < n; ++i) if (kept[i]) expected.push_back(i);
    check(edit.ids == expected);
    auto relocated = ids;
    for (auto m : edit.moves)
        for (int k = 0; k < m.count; ++k) relocated[m.to + k] = relocated[m.from + k];
    check(std::equal(expected.begin(), expected.end(), relocated.begin()));

    const int pages = n / 4 + 2, rows = pages * 8 * 10, blocks = (int) edit.ids.size() / 4;
    Array<float> cosines(n * 32), sines(n * 32);
    auto theta = [](int pos, int d) { return pos * std::pow(1e7, -d / 32.0); };
    for (int i = 0; i < n * 32; ++i) {
        cosines.host[i] = (float) (1.07 * std::cos(theta(i / 32, i % 32)));
        sines.host[i] = (float) (1.07 * std::sin(theta(i / 32, i % 32)));
    }
    Cache cache{};
    cache.cos = cosines.host.data();
    cache.sin = sines.host.data();
    for (int t = 0; t < (int) expected.size(); ++t) {
        for (int d = 0; d < 32; ++d) {
            const Phase r = phase(cache, expected[t], t, d);
            check(std::abs(r.c - std::cos(theta(t - expected[t], d))) < 4e-7);
            check(std::abs(r.s - std::sin(theta(t - expected[t], d))) < 4e-7);
        }
    }
    if (!device) return;

    Array<int8_t> k(rows * 256), v(rows * 256);
    Array<uint16_t> ks(rows * 4), vs(rows * 4);
    Array<float> index(pages * 128 * 10), dead(128 * 10);
    Array<int32_t> last(10);
    std::mt19937 rng(173);
    for (auto& x : k.host) x = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& x : v.host) x = (int8_t) rng();
    for (auto& x : ks.host) x = f16_from_f32((rng() % 64) / 1024.f);
    for (auto& x : vs.host) x = (uint16_t) rng();
    for (auto& x : index.host) x = (float) ((int) (rng() % 255) - 127);
    for (auto& x : dead.host) x = (float) (rng() % 300);
    k.upload(); v.upload(); ks.upload(); vs.upload(); index.upload(); dead.upload(); last.upload();
    cosines.upload(); sines.upload();
    cache.cos = cosines.dev;
    cache.sin = sines.dev;
    auto page = [&](int j, int p) { return (stride == 1 ? j * pages : j) + p * stride; };
    for (int j = 0; j < 10; ++j) {
        int base = page(j, 0);
        cache.layers[j] = {k.dev + base * 2048, v.dev + base * 2048,
                           ks.dev + base * 32, vs.dev + base * 32, index.dev + base * 128,
                           dead.dev + j * 128, last.dev + j, stride, 128 * stride};
    }
    for (auto m : edit.moves) check(move(cache, m.from, m.to, m.count));
    check(finish(cache, (int) edit.ids.size()));
    const auto ak = k.read(), av = v.read();
    const auto aks = ks.read(), avs = vs.read();
    const auto ai = index.read();
    const auto al = last.read();
    double worst = 0, pooled = 0;
    for (int j = 0; j < 10; ++j) {
        check(al[j] == (blocks - 1) * 4);
        for (int d = 0; d < 128; ++d) check(ai[page(j, blocks)*128+d] == dead.host[j*128+d]);
        for (int t = 0; t < (int) expected.size(); ++t) {
            int old = expected[t], a = page(j, old / 4), b = page(j, t / 4);
            auto rotary = [&](double x, double y, int d) {
                double angle = theta(t - old, d % 32);
                return d < 32 ? x * std::cos(angle) - y * std::sin(angle)
                              : x * std::sin(angle) + y * std::cos(angle);
            };
            for (int h = 0; h < 2; ++h) {
                int i = a * 8 + h * 4 + old % 4, u = b * 8 + h * 4 + t % 4;
                for (int g = 0; g < 4; ++g) {
                    check(avs[u*4+g] == vs.host[i*4+g]);
                    if (g || old == t) check(aks[u*4+g] == ks.host[i*4+g]);
                }
                for (int d = 0; d < 256; ++d) {
                    check(av[u*256+d] == v.host[i*256+d]);
                    if (d >= 64 || old == t) check(ak[u*256+d] == k.host[i*256+d]);
                    else {
                        int p = i*256 + d%32;
                        double ref = rotary(k.host[p], k.host[p+32], d) * f32_from_f16(ks.host[i*4]);
                        double scale = f32_from_f16(aks[u*4]);
                        double err = std::abs(ak[u*256+d] * scale - ref);
                        check(err <= 0.501 * scale + 2e-6);
                        worst = std::max(worst, err);
                    }
                }
            }
            if (t % 4 == 0 && t / 4 < blocks)
                for (int d = 0; d < 128; ++d) {
                    int p = a*128 + d%32;
                    if (d >= 64 || t == old) check(ai[b*128+d] == index.host[a*128+d]);
                    else pooled = std::max(pooled, std::abs(ai[b*128+d] - rotary(index.host[p], index.host[p+32], d)));
                }
        }
    }
    check(pooled < 1e-4);
    std::cout << "cells=" << n << " stride=" << stride << " max_abs_k=" << worst << " max_abs_index=" << pooled << '\n';
}

int main(int argc, char** argv) {
    const bool device = argc == 2 && std::string(argv[1]) == "--gpu";
    for (int stride : {1, 10}) for (int tail = 0; tail < 4; ++tail) {
        trial(128 + tail, stride, "4 8 48 52 52 64 72 88", device);
        trial(128 + tail, stride, "8 124", device);
    }
    std::cout << (device ? "GPU" : "CPU") << " parity passed\n";
}

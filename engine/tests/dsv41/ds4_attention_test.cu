// Compare the full-window attention path with the original ordered BF16 sums.
#include "ds4_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ds4;

namespace {
void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
}

template<class T>
T* upload(const std::vector<T>& src) {
    T* p = nullptr;
    check(cudaMalloc(&p, sizeof(T) * src.size()));
    check(cudaMemcpy(p, src.data(), sizeof(T) * src.size(), cudaMemcpyHostToDevice));
    return p;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    unsetenv("DS4_ATTN_SPLIT");
    constexpr int heads = 64, d = 512, cap = 513, rows = kAttnScratchT;
    std::mt19937 rng(1214);
    auto value = [&]() { return ((int) (rng() % 16385) - 8192) / 8192.0f; };
    std::vector<float> q(rows * heads * d), sink(heads);
    std::vector<uint16_t> win((128 + rows) * d);
    std::vector<uint8_t> packed(cap * kv_row_bytes(kKvFp4, d));
    std::vector<int> sel(rows * cap);
    for (auto& v : q) v = value();
    for (auto& v : sink) v = value();
    for (auto& v : win) {
        const float f = value();
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(f));
        v = (uint16_t) (bits >> 16);
    }
    for (auto& v : packed) v = (uint8_t) (rng() % 64);
    for (auto& v : sel) v = (int) (rng() % cap);
    const auto query = upload(q);
    const auto bias = upload(sink);
    const auto ring = upload(win);
    const auto kv = upload(packed);
    const auto indices = upload(sel);
    const auto out = upload(q);
    AttnScratch scr;
    scr.cap = cap;
    scr.max_t = rows;
    check(cudaMalloc(&scr.rows, sizeof(uint16_t) * rows * cap * d));
    for (int n = 1; n <= rows; ++n) {
        for (int selected : {0, 1, 63, 64, 65, 256, cap}) {
            AttnRows ar{};
            for (int t = 0; t < n; ++t) {
                ar.win0[t] = t + 1;
                ar.nwin[t] = selected == 1 && t == 0 ? 127 : 128;
                ar.nsel[t] = selected >= t ? selected - t : 0;
            }
            std::vector<float> ref(n * heads * d), got(ref.size());
            for (bool linear : {false, true}) {
                scr.linear = linear;
                check(cudaMemset(out, 0xff, ref.size() * sizeof(float)));
                sparse_attn(query, ring, kv, indices, cap, ar, bias, heads, d, n, 1.0f / std::sqrt((float) d), out,
                            nullptr, kKvFp4, 0, &scr);
                check(cudaMemcpy(linear ? got.data() : ref.data(), out, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            for (size_t i = 0; i < ref.size(); ++i)
                if (!std::isfinite(ref[i]) || std::memcmp(&got[i], &ref[i], sizeof(float))) {
                    std::fprintf(stderr, "attention: %d rows, %d selected, mismatch at %zu\n", n, selected, i);
                    return 1;
                }
        }
    }
    check(cudaFree(scr.rows));
    check(cudaFree(query));
    check(cudaFree(bias));
    check(cudaFree(ring));
    check(cudaFree(kv));
    check(cudaFree(indices));
    check(cudaFree(out));
    return 0;
}

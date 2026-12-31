// Check the in-place Q4_K and Q5_K permutations on the prompt and window paths.
// Test partial warps, padded output strides, biases and mixed job widths.
#include "ds4_iq.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace iq = strata::ds4::gguf::iq;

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

template<class T>
bool equal(const T* a, const T* b, size_t count) {
    std::vector<T> u(count), v(count);
    check(cudaMemcpy(u.data(), a, count * sizeof(T), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(v.data(), b, count * sizeof(T), cudaMemcpyDeviceToHost));
    return std::memcmp(u.data(), v.data(), count * sizeof(T)) == 0;
}

bool compare(int type, int k) {
    constexpr int n = 67, ld = 73;
    const int bytes = type == iq::kQ4_K ? 144 : 176;
    const int pitch = k / 256 * bytes;
    std::mt19937 rng(1214 + k);
    std::vector<uint8_t> weights(n * pitch);
    for (auto& i : weights) i = (uint8_t) rng();
    for (size_t i = 0; i < weights.size(); i += bytes) {
        weights[i + 1] = (uint8_t) (0x20 + rng() % 24);
        weights[i + 3] = (uint8_t) (0x20 + rng() % 24);
    }
    auto* raw = upload(weights);
    auto* packed = upload(weights);
    if (!iq::pack_k_rows(type, packed, k, n, nullptr)) return false;
    auto* u = upload(std::vector<uint16_t>(n * k));
    auto* v = upload(std::vector<uint16_t>(n * k));
    for (bool bf16 : {false, true}) {
        if (!iq::dequant_rows(type, raw, pitch, k, n, u, bf16, nullptr) ||
            !iq::dequant_rows(-type, packed, pitch, k, n, v, bf16, nullptr) ||
            !equal(u, v, n * k)) {
            std::fprintf(stderr, "type %d rows differ, k=%d bf16=%d\n", type, k, (int) bf16);
            return false;
        }
    }

    std::vector<int8_t> x(16 * k);
    std::vector<float> scales(x.size() / 32), bias(n), initial(2 * 16 * ld, -18.0f);
    for (auto& i : x) i = (int8_t) rng();
    for (auto& i : scales) i = (rng() % 1024 + 1) / 65536.0f;
    for (auto& i : bias) i = (int(rng() % 1024) - 512) / 128.0f;
    auto* xq = upload(x);
    auto* xd = upload(scales);
    auto* offsets = upload(bias);
    auto* y = upload(initial);
    auto* z = upload(initial);
    for (int cols = 1; cols <= 16; ++cols) {
        for (int mixed = 0; mixed <= (cols > 1); ++mixed) {
            iq::MvJob j[2], p[2];
            for (int i = 0; i < 2; ++i) {
                j[i].w = raw;
                j[i].ld = pitch;
                j[i].type = type;
                j[i].k = k;
                j[i].n = n - i;
                j[i].ncol = cols - mixed * i;
                j[i].xq = xq;
                j[i].xd = xd;
                j[i].alpha = i == 1 ? -0.75f : 1.0f;
                j[i].bias = i == 1 ? offsets : nullptr;
                j[i].y = y + i * ld;
                j[i].ycs = 2 * ld;
                p[i] = j[i];
                p[i].w = packed;
                p[i].type = -type;
                p[i].y = z + i * ld;
            }
            if (!iq::mv(j, 2, nullptr) || !iq::mv(p, 2, nullptr) || !equal(y, z, initial.size())) {
                std::fprintf(stderr, "type %d products differ, k=%d cols=%d mixed=%d\n", type, k, cols, mixed);
                return false;
            }
        }
    }
    check(cudaFree(xq));
    check(cudaFree(xd));
    check(cudaFree(offsets));
    check(cudaFree(y));
    check(cudaFree(z));
    check(cudaFree(u));
    check(cudaFree(v));
    check(cudaFree(raw));
    check(cudaFree(packed));
    return true;
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    for (int k : {256, 1280, 2304, 4096, 5120, 8192})
        for (int type : {iq::kQ4_K, iq::kQ5_K})
            if (!compare(type, k)) return 1;
    return 0;
}

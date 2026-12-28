// Compare the packed output head with the GGUF matvec on a small set of synthetic rows.
// Use a partial last block, a padded output stride and every number of columns the head takes.
#include "ds4_q6_head.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace iq = strata::ds4::gguf::iq;
namespace head = strata::ds4::gguf::head6;

namespace {
void check(cudaError_t err) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
}

template<class T>
T* upload(const std::vector<T>& src) {
    T* p = nullptr;
    check(cudaMalloc(&p, sizeof(T) * src.size()));
    check(cudaMemcpy(p, src.data(), sizeof(T) * src.size(), cudaMemcpyHostToDevice));
    return p;
}

bool compare() {
    constexpr int n = 66, k = head::kCols, ld = n + 4;
    std::mt19937 rng(1214);
    std::vector<uint8_t> weights(n * head::kPitch);
    for (auto& v : weights) v = (uint8_t) rng();
    for (size_t i = 0; i < weights.size(); i += 210) {
        const uint16_t scale = (uint16_t) (0x2000 + rng() % 0x1000);
        std::memcpy(&weights[i + 208], &scale, sizeof scale);
    }
    std::vector<int8_t> x(8 * k);
    std::vector<float> scales(x.size() / 32), bias(n), initial(8 * ld, -17.5f);
    for (auto& v : x) v = (int8_t) rng();
    for (auto& v : scales) v = (1 + rng() % 4096) / 65536.0f;
    for (auto& v : bias) v = (int(rng() % 2048) - 1024) / 64.0f;
    auto* raw = upload(weights);
    auto* packed = upload(weights);
    auto* xq = upload(x);
    auto* xd = upload(scales);
    auto* offset = upload(bias);
    auto* y = upload(initial);
    auto* z = upload(initial);
    head::reorder<false><<<n / 2, 256>>>(packed);
    check(cudaGetLastError());
    std::vector<float> expected(initial.size()), got(initial.size());
    for (int cols = 1; cols <= 8; ++cols) {
        iq::MvJob j;
        j.w = raw;
        j.ld = head::kPitch;
        j.type = iq::kQ6_K;
        j.k = k;
        j.n = n;
        j.ncol = cols;
        j.xq = xq;
        j.xd = xd;
        j.y = y;
        j.ycs = ld;
        j.bias = cols % 2 ? nullptr : offset;
        if (!iq::mv(&j, 1, nullptr)) return false;
        j.w = packed;
        j.y = z;
        if (!head::launch<8>(j, nullptr)) return false;
        check(cudaMemcpy(expected.data(), y, sizeof(float) * expected.size(), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(), z, sizeof(float) * got.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i]) || std::memcmp(&got[i], &expected[i], sizeof(float)) != 0 ||
                ((i % ld >= n || i / ld >= (size_t) cols) && got[i] != initial[i])) {
                std::fprintf(stderr, "Q6_K, %d columns, index %zu: %g expected, got %g\n",
                             cols, i, expected[i], got[i]);
                return false;
            }
        }
    }
    head::reorder<true><<<n / 2, 256>>>(packed);
    check(cudaGetLastError());
    std::vector<uint8_t> restored(weights.size());
    check(cudaMemcpy(restored.data(), packed, restored.size(), cudaMemcpyDeviceToHost));
    check(cudaFree(z));
    check(cudaFree(y));
    check(cudaFree(offset));
    check(cudaFree(xd));
    check(cudaFree(xq));
    check(cudaFree(packed));
    check(cudaFree(raw));
    return restored == weights;
}
}  // namespace

int main() {
    int devices = 0;
    const auto err = cudaGetDeviceCount(&devices);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) return 77;
    check(err);
    if (!devices) return 77;
    for (int dev = 0; dev < devices; ++dev) {
        check(cudaSetDevice(dev));
        if (!compare()) return 1;
        std::printf("CUDA%d: Q6_K head matches for 1 to 8 columns and restores all bytes\n", dev);
    }
    return 0;
}

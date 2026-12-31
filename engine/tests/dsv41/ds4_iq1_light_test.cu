// The prompt's small IQ1 experts on the host must give the same FP16
// intermediates and FP32 output rows as CUDA, including the reduction order.
#include "ds4_iq.cuh"
#include "ds4_gguf.cuh"
#include <cuda_fp16.h>
#include "strata/quant/iq1_s_pack.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace iq = strata::ds4::gguf::iq;
namespace cpu = strata::quant::avx2;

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
std::vector<T> download(const T* p, size_t count) {
    std::vector<T> out(count);
    check(cudaMemcpy(out.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

template<int T>
bool compare(int tg, int td, bool packed, bool paired = false) {
    constexpr int E = 5120, F = 2304, N = T == 52 ? 8 : 3;
    const std::vector<int> bounds = T == 52 ? std::vector<int>{0, 1, 2, 7, 11, 16, 24, 36, 52} :
                                    T == 6 ? std::vector<int>{0, 1, 3, 6} :
                                    T == 14 ? std::vector<int>{0, 1, 6, 14} :
                                    T == 16 ? std::vector<int>{0, 2, 7, 16} : std::vector<int>{0, 4, 12, 28};
    std::vector<int> index(T);
    for (int i = 0; i < T; ++i) index[i] = i * 5 % T;
    std::mt19937 rng(1214);
    std::vector<float> x(T * E);
    for (auto& i : x) i = (int(rng() % 4096) - 2048) / 2048.0f;
    std::fill_n(x.data(), 32, 0.0f);
    iq::SetArgs a;
    a.tg = tg;
    a.td = td;
    a.n_embd = a.ldx = E;
    a.n_ff = a.ldo = F;
    a.limit = 7;
    a.n_exp = N;
    a.max_rows = bounds[N] - bounds[N - 1];
    a.xf = upload(x);
    a.idx = upload(index);
    a.paired = paired;
    a.row0 = paired ? 7 : 0;
    auto absolute = bounds;
    for (auto& i : absolute) i += a.row0;
    a.bounds = upload(absolute);
    a.h = upload(std::vector<uint16_t>(T * F));
    a.y = upload(std::vector<float>(T * E));
    auto block = [](int type) { return type == iq::kIQ1_S ? 50 : type == iq::kIQ1_M ? 56 : 66; };
    for (int r = 0; r < 3; ++r) {
        a.tr[r] = a.stride;
        a.stride += E * F / 256 * block(r < 2 ? tg : td);
    }
    std::vector<uint8_t> weights(N * a.stride);
    for (auto& u : weights) u = (uint8_t) rng();
    for (int e = 0; e < N; ++e) for (int r = 0; r < 3; ++r) {
        const int type = r < 2 ? tg : td;
        auto w = weights.data() + e * a.stride + a.tr[r];
        for (int b = 0; b < E * F / 256; ++b, w += block(type)) {
            const uint16_t half = (uint16_t) (0x1600 + rng() % 0x800);
            if (type != iq::kIQ1_M) std::memcpy(w, &half, 2);
            else for (int j = 0; j < 4; ++j)
                w[49 + 2 * j] = (uint8_t) ((w[49 + 2 * j] & 15) | (((half >> (j * 4)) & 15) << 4));
        }
    }
    a.wbase = upload(weights);
    if (!iq::light_gate_up(a, nullptr)) return false;
    a.xh = a.h;
    a.ldx = F;
    a.ldo = E;
    if (!iq::light_down(a, nullptr)) return false;
    auto h = upload(std::vector<uint16_t>(T * F));
    auto q = upload(std::vector<int8_t>(T * E * 9 / 8));
    auto project = [&](int r0, int end, int k, int rows) {
        iq::light_activations(r0 == 0 ? a.xf : nullptr, r0 == 0 ? nullptr : h, a.idx, k, T, q, nullptr);
        auto input = download(q, T * k * 9 / 8);
        const auto scale = reinterpret_cast<const float*>(input.data() + T * k);
        std::vector<cpu::Iq1LightBlock> blocks(T * k / 256);
        std::vector<float> result(T * (end - r0) * rows);
        const cpu::Iq1LightBlock* act[T];
        for (int t = 0; t < T; ++t) {
            auto ptr = blocks.data() + t * k / 256;
            cpu::iq1_s_light_prepare(k, input.data() + t * k, scale + t * k / 32, ptr);
            act[t] = ptr;
        }
        for (int r = r0; r < end; ++r) for (int e = 0; e < N; ++e) {
            const int type = r < 2 ? tg : td;
            const auto* w = weights.data() + e * a.stride + a.tr[r];
            size_t stride = block(type) * (k / 256);
            std::vector<uint8_t> copy;
            if (packed) {
                const auto bytes = type == iq::kIQ2_XXS ? cpu::iq2_xxs_light_pack_bytes :
                                   type == iq::kIQ1_S ? cpu::iq1_s_pack_bytes : cpu::iq1_m_pack_bytes;
                const auto pack = type == iq::kIQ2_XXS ? cpu::iq2_xxs_light_pack :
                                  type == iq::kIQ1_S ? cpu::iq1_s_pack : cpu::iq1_m_pack;
                copy.resize(rows * bytes(k));
                pack(k, rows, w, stride, copy.data());
                w = copy.data();
                stride = bytes(k);
            }
            float* out[T];
            for (int t = bounds[e]; t < bounds[e + 1]; ++t)
                out[t] = result.data() + (t * (end - r0) + r - r0) * rows;
            const auto dot = type == iq::kIQ2_XXS ? cpu::iq2_xxs_light_rows :
                             type == iq::kIQ1_S ? cpu::iq1_s_light_rows : cpu::iq1_m_light_rows;
            dot(k, w, stride, packed, act + bounds[e], bounds[e + 1] - bounds[e], out + bounds[e], 0, rows);
        }
        return result;
    };
    float* gu = upload(project(0, 2, E, F));
    iq::swiglu_f16(gu, 2 * F, T, F, a.limit, h, F, nullptr);
    bool ok = download(h, T * F) == download(a.h, T * F);
    auto got = project(2, 3, F, E), ref = download(a.y, T * E);
    ok = ok && std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
    for (const void* p : std::vector<const void*>{a.wbase, a.bounds, a.idx, a.xf, a.h, a.y, q, gu, h})
        check(cudaFree(const_cast<void*>(p)));
    if (!ok) std::fprintf(stderr, "prompt IQ1 mismatch, gate %d down %d packed %d\n", tg, td, packed);
    return ok;
}

// On the 1214 prompt path, changing the loader must preserve each bit of
// the post-SwiGLU half and of the complete down projection. A padded half
// stride selects the unaligned loader for the reference down projection.
bool compare_tiles(int tg, int td) {
    namespace gg = strata::ds4::gguf;
    constexpr int E = 5120, F = 2304, T = 484, N = 8;
    const std::vector<int> bounds{7, 23, 40, 72, 105, 169, 234, 362, 491};  // 16, 17, 32, 33, 64, 65, 128, 129
    gg::x3::SetArgs s;
    s.row0 = bounds.front();
    s.n_exp = N;
    s.max_rows = 129;
    s.n_embd = E;
    s.n_ff = F;
    s.limit = 7.f;
    s.lay.fmt = gg::kFmtMXFP4;
    for (int r = 0; r < 3; ++r) {
        const int type = r == 2 ? td : tg;
        s.lay.K[r] = type;
        s.lay.trellis[r] = s.stride;
        s.stride += type == gg::kTypeMXFP4 ? gg::mx_bytes(E, F) : E * iq::row_bytes(type, F);
    }
    std::mt19937 rng(1214);
    std::vector<int> indices(T);
    for (int i = 0; i < T; ++i) indices[i] = T - 1 - i;
    std::vector<float> x(T * E);
    std::vector<uint16_t> x16(T * E);
    for (int i = 0; i < T * E; ++i) {
        x[i] = (int(rng() % 65536) - 32768) / 32768.f;
        x16[i] = __half_as_ushort(__float2half_rn(x[i]));
    }
    std::vector<uint8_t> weights(N * s.stride);
    for (size_t i = 0; i < weights.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(&weights[i], &v, 4);
    }
    for (int e = 0; e < N; ++e) for (int r = 0; r < 3; ++r) {
        const int type = s.lay.K[r];
        auto* w = weights.data() + e * s.stride + s.lay.trellis[r];
        if (type == gg::kTypeMXFP4) {
            for (int i = 0; i < E * F / 32; ++i) w[i * 17] = (uint8_t) (112 + rng() % 10);
            continue;
        }
        for (int i = 0; i < E * F / 256; ++i, w += iq::block_bytes(type)) {
            const uint16_t scale = (uint16_t) (0x0c00 + rng() % 0xc00);
            if (type != iq::kIQ1_M) std::memcpy(w, &scale, sizeof(scale));
            else for (int j = 0; j < 4; ++j)
                w[49 + 2 * j] = (uint8_t) ((w[49 + 2 * j] & 15) | (((scale >> (j * 4)) & 15) << 4));
        }
    }
    s.wbase = upload(weights);
    s.bounds = upload(bounds);
    auto* input = upload(x);
    auto* idx = upload(indices);
    auto* href = upload(std::vector<uint16_t>(T * (F + 1)));
    auto* h = upload(std::vector<uint16_t>(T * F, 0xffff));
    auto* yref = upload(std::vector<float>(T * E));
    auto* y = upload(std::vector<float>(T * E, 1.f));
    gg::set_gate_up(s, input, E, idx, href, F + 1, nullptr);
    gg::set_down(s, href, F + 1, yref, E, nullptr);
    s.paired = true;
    s.x16 = upload(x16);
    gg::set_gate_up(s, input, E, idx, h, F, nullptr);
    gg::set_down(s, h, F, y, E, nullptr);
    const auto hr = download(href, T * (F + 1)), hv = download(h, T * F);
    const auto yr = download(yref, T * E), yv = download(y, T * E);
    bool ok = !gg::launch_errors() && std::memcmp(yr.data(), yv.data(), yr.size() * sizeof(float)) == 0;
    for (int r = 0; r < T; ++r)
        ok = ok && std::memcmp(hr.data() + r * (F + 1), hv.data() + r * F, F * sizeof(uint16_t)) == 0;
    for (const void* p : std::vector<const void*>{s.wbase, s.bounds, s.x16, input, idx, href, h, yref, y})
        check(cudaFree(const_cast<void*>(p)));
    if (!ok) std::fprintf(stderr, "prompt tile mismatch, gate %d down %d\n", tg, td);
    return ok;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
#if defined(__GNUC__) && defined(__x86_64__)
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c") || !__builtin_cpu_supports("fma")) return 77;
#else
    return 77;
#endif
    for (int tg : {iq::kIQ1_S, iq::kIQ1_M}) for (int td : {iq::kIQ1_S, iq::kIQ1_M, iq::kIQ2_XXS})
        for (bool packed : {false, true}) if (!compare<6>(tg, td, packed) || !compare<28>(tg, td, packed)) return 1;
    for (int tg : {iq::kIQ1_S, iq::kIQ1_M}) for (int td : {iq::kIQ1_S, iq::kIQ1_M, iq::kIQ2_XXS})
        if (!compare<14>(tg, td, true, true) || !compare<16>(tg, td, true, true) ||
            !compare<52>(tg, td, true, true)) return 1;
    {
        constexpr int mx = strata::ds4::gguf::kTypeMXFP4;
        if (!compare_tiles(iq::kIQ1_S, iq::kIQ1_M) || !compare_tiles(iq::kIQ1_M, iq::kIQ1_S) ||
            !compare_tiles(iq::kIQ3_XXS, iq::kIQ2_S) || !compare_tiles(iq::kIQ2_S, iq::kIQ3_XXS) ||
            !compare_tiles(iq::kIQ3_S, mx) || !compare_tiles(mx, iq::kIQ3_S) ||
            !compare_tiles(mx, mx) || !compare_tiles(iq::kIQ3_XXS, mx)) return 1;
    }
    return 0;
}

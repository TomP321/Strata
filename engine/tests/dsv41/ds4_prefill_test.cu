// The local prefill kernels must give the same FP32 bits as the original kernels.
#include "ds4_kernels.cuh"
#include "ds4_iq.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <numeric>
#include <random>
#include <vector>

namespace {
void check(cudaError_t err) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
}

template <class T>
T* upload(const std::vector<T>& src) {
    T* p = nullptr;
    check(cudaMalloc(&p, sizeof(T) * src.size()));
    check(cudaMemcpy(p, src.data(), sizeof(T) * src.size(), cudaMemcpyHostToDevice));
    return p;
}

bool router() {
    constexpr int n = 384, k = 5120, T = 681, ld = 1024;
    std::mt19937 rng(1214);
    std::vector<float> x(T * k), w(n * k), a(T * ld, -1), b(a);
    for (auto v : {&x, &w})
        for (auto& f : *v) f = (int(rng() % 65536) - 32768) / 32769.0f;
    float *d = upload(x), *p = upload(w), *u = upload(a), *v = upload(b);
    strata::ds4::gemv_f32(p, d, n, k, T, u, ld, nullptr);
    strata::ds4::gemv_f32(p, d, n, k, T, v, ld, nullptr, true);
    check(cudaMemcpy(a.data(), u, a.size() * 4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), v, b.size() * 4, cudaMemcpyDeviceToHost));
    for (auto ptr : {d, p, u, v}) check(cudaFree(ptr));
    return !std::memcmp(a.data(), b.data(), a.size() * 4);
}

bool indexer() {
    using namespace strata::ds4;
    constexpr int T = 11, H = 32, D = 128, K = 303117, S = 2048;
    const int stride = (int) kv_row_bytes(kKvFp4p, D);
    std::mt19937 rng(1214);
    std::vector<float> q(T * H * D), w(T * 64);
    std::vector<uint8_t> keys(K * stride);
    std::vector<int> cand(T * S);
    for (auto v : {&q, &w})
        for (auto& f : *v) f = (int(rng() % 65536) - 32768) / 32769.0f;
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = (uint8_t) (i % stride < D / 2 ? rng() : 120 + rng() % 12);
    for (auto& i : cand) i = (int) (rng() % (K / 8));
    cand.back() = K / 8;   // the last candidate block is only partly valid
    float *x = upload(q), *weights = upload(w);
    auto* k = upload(keys);
    auto* ids = upload(cand);
    for (int n : {513, 4097, 8 * S, K}) {
        const int* cd = n == 8 * S ? ids : nullptr;
        Rows r{};
        r.gen = cd ? 2 : 1, r.p0 = (cd ? K : n) - T, r.blk = 8, r.kcap = 512, r.ccap = S;
        const int pitch = n + 19;
        std::vector<float> a(T * pitch, -1), b(a);
        float *u = upload(a), *v = upload(b);
        index_score(x, weights, k, H, D, T, n, cd, S, 8, r, u, pitch, nullptr);
        index_score(x, weights, k, H, D, T, n, cd, S, 8, r, v, pitch, nullptr, kKvFp4p, true);
        check(cudaMemcpy(a.data(), u, a.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), v, b.size() * 4, cudaMemcpyDeviceToHost));
        check(cudaFree(u));
        check(cudaFree(v));
        if (std::memcmp(a.data(), b.data(), a.size() * 4)) return false;
    }
    check(cudaFree(x));
    check(cudaFree(weights));
    check(cudaFree(k));
    check(cudaFree(ids));
    return true;
}

bool attention() {
    using namespace strata::ds4;
    constexpr int T = 257, D = 512, H = 8, W = 128, K = 512;
    const int stride = (int) kv_row_bytes(kKvFp4, D);
    std::mt19937 rng(1214);
    std::vector<float> q(T * H * D), sink(H), a(q.size()), b(q.size());
    std::vector<uint16_t> win((T + W) * D);
    std::vector<uint8_t> kv(K * stride);
    std::vector<int> sel(T * K);
    for (auto& f : q) f = (int(rng() % 65536) - 32768) / 32769.0f;
    for (auto& f : win) f = (uint16_t) (0x3e00 | (rng() & 0x81ff));
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = (uint8_t) (i % stride < D / 2 ? rng() : 32 + rng() % 36);
    for (auto& i : sel) i = (int) (rng() % K);
    float *x = upload(q), *z = upload(sink), *y = upload(a);
    auto* w = upload(win);
    auto* c = upload(kv);
    auto* ids = upload(sel);
    for (int p0 : {0, 511, 65536}) {
        AttnRows r{};
        r.gen = 1, r.p0 = p0, r.win = W, r.R = 4, r.kcap = K;
        for (bool local : {false, true}) {
            check(cudaMemset(y, local ? 0x7f : 0, a.size() * 4));
            sparse_attn(x, w, c, ids, K, r, z, H, D, T, 0.04419417f, y, nullptr, kKvFp4, H, nullptr, local);
            check(cudaMemcpy((local ? b : a).data(), y, a.size() * 4, cudaMemcpyDeviceToHost));
        }
        if (std::memcmp(a.data(), b.data(), a.size() * 4)) return false;
    }
    for (auto ptr : {x, z, y}) check(cudaFree(ptr));
    check(cudaFree(w));
    check(cudaFree(c));
    check(cudaFree(ids));
    return true;
}

// Pre-expand all available keys, including indices outside the top-k
// prefix. Exercise odd tails, a partial slab and the scratch-size fallback.
bool prompt_attention() {
    using namespace strata::ds4;
    constexpr int W = 128, D = 512, T = 131, K = 257, C = 1536, offset = 37;
    std::mt19937 rng(1214);
    std::vector<float> q(T * 64 * D), sink(64), a(q.size()), b(a);
    std::vector<uint16_t> win((offset + T + W) * D);
    std::vector<int> sel(T * K);
    constexpr int stride = (int) kv_row_bytes(kKvFp4, D);
    std::vector<uint8_t> kv(C * stride);
    for (auto v : {&q, &sink})
        for (auto& f : *v) f = (int(rng() % 65536) - 32768) / 32769.0f;
    for (auto& f : win) f = (uint16_t) (0x3e00 | (rng() & 0x81ff));
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = (uint8_t) (i % stride < D / 2 ? rng() : 1 + rng() % 72);
    auto *x = upload(q), *z = upload(sink), *y = upload(a);
    auto* w = upload(win);
    auto* c = upload(kv);
    auto* ids = upload(sel);
    AttnScratch scr;
    check(cudaMalloc(&scr.slab, (size_t) C * D * sizeof(uint16_t)));
    std::vector<float> freq(32);
    for (int j = 0; j < 32; ++j) freq[j] = std::pow(10000.0f, -j / 32.0f);
    auto *rot = upload(q), *fr = upload(freq);
    std::vector<uint16_t> ref(q.size()), got(q.size());
    auto* out = upload(got);
    for (int h : {16, 32, 48, 64}) {
        for (int ratio : {0, 1, 2}) {
            AttnRows r{};
            r.gen = 1, r.win = W, r.R = ratio, r.kcap = K;
            r.p0 = h == 16 || h == 32 ? 0 : 1280;
            r.t0 = h == 16 ? 0 : offset;
            const size_t bytes = (size_t) T * h * D * sizeof(float);
            const int count = ratio ? (int) ((r.p0 + r.t0 + T) / ratio) : 0;
            for (int t = 0; t < T; ++t) {
                const int n = ratio ? (int) ((r.p0 + r.t0 + t + 1) / ratio) : 0;
                for (int i = 0; i < std::min(n, K); ++i) sel[t * K + i] = n > K ? (int) (rng() % n) : i;
            }
            check(cudaMemcpy(ids, sel.data(), sizeof(int) * sel.size(), cudaMemcpyHostToDevice));
            for (int mode = 0; mode < 3; ++mode) {
                scr.slab_rows = mode == 2 ? count - 1 : count;
                check(cudaMemset(y, mode ? 0x7f : 0, bytes));
                sparse_attn(x, w, ratio ? c : nullptr, ids, K, r, z, h, D, T, 0.04419417f, y, nullptr, kKvFp4,
                            0, mode ? &scr : nullptr, true);
                check(cudaMemcpy(mode ? b.data() : a.data(), y, bytes, cudaMemcpyDeviceToHost));
                if (mode && std::memcmp(a.data(), b.data(), bytes)) return false;
            }
            Finish f;
            f.vpp = h;
            f.freqs = fr;
            f.rd = 64;
            f.pos = (int) (r.p0 + r.t0);
            scr.slab_rows = count;
            check(cudaMemcpy(rot, x, bytes, cudaMemcpyDeviceToDevice));
            finish(rot + D - 64, T * h, 64, D, f, nullptr);
            sparse_attn(rot, w, ratio ? c : nullptr, ids, K, r, z, h, D, T, 0.04419417f, y, nullptr,
                        kKvFp4, 0, &scr, true);
            f.inverse = 1;
            f.quant = 1;
            finish_prompt_f16(y, T * h, f, out, nullptr);
            check(cudaMemcpy(ref.data(), out, bytes / 2, cudaMemcpyDeviceToHost));
            check(cudaMemset(out, 0xa5, bytes / 2));
            auto integrated = [&](int heads, int n) {
                return sparse_prompt_f16(x, w, ratio ? c : nullptr, ids, K, r, z, heads, n, 0.04419417f,
                                         fr, out, scr, nullptr);
            };
            scr.slab_rows = count - 1;
            if (integrated(h, T)) return false;
            scr.slab_rows = count;
            if (integrated(24, T) || integrated(h, kAttnScratchT) || !integrated(h, T)) return false;
            check(cudaMemcpy(got.data(), out, bytes / 2, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(), got.data(), bytes / 2)) {
                std::fprintf(stderr, "Fused attention differs at h=%d ratio=%d\n", h, ratio);
                return false;
            }
        }
    }
    for (auto ptr : {x, z, y, rot, fr}) check(cudaFree(ptr));
    check(cudaFree(out));
    check(cudaFree(w));
    check(cudaFree(c));
    check(cudaFree(ids));
    check(cudaFree(scr.slab));
    return true;
}

// Preserve every Q bit, including the unrotated prefix. Compare the fused output
// against the same inverse rotation, FP8 round trip and FP16 conversion.
bool prompt_finish() {
    using namespace strata::ds4;
    constexpr int heads = 24, dim = 512, rows = 59 * heads, count = rows * dim;
    std::mt19937 rng(914);
    std::vector<float> x(count), a(count), b(count), freq(dim / 2);
    std::vector<uint16_t> out(count);
    for (int i = 0; i < count; ++i) {
        x[i] = (int(rng() % 65536) - 32768) / 32769.0f;
        if (i % 59 == 0) x[i] = -0.0f;
        if (i % 127 == 0) x[i] *= 0x1p-19f;
    }
    for (int j = 0; j < dim / 2; ++j) freq[j] = std::pow(10000.0f, -(j % 32) / 32.0f);
    float *p = upload(x), *q = upload(x), *fr = upload(freq);
    uint16_t* h = upload(out);
    bool match = true;
    for (int rd : {32, 64, 128, 256, 512}) {
        for (int pos : {0, 511, 65536}) {
            Finish f;
            f.vpp = heads;
            f.freqs = fr;
            f.rd = rd;
            f.pos = pos;
            check(cudaMemcpy(p, x.data(), count * 4, cudaMemcpyHostToDevice));
            check(cudaMemcpy(q, x.data(), count * 4, cudaMemcpyHostToDevice));
            finish(p, rows, dim, dim, f, nullptr);
            finish(q + dim - rd, rows, rd, dim, f, nullptr);
            check(cudaMemcpy(a.data(), p, count * 4, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b.data(), q, count * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(a.data(), b.data(), count * 4)) match = false;
            f.inverse = 1;
            f.quant = 1;
            finish(p, rows, dim, dim, f, nullptr);
            finish_prompt_f16(q, rows, f, h, nullptr);
            check(cudaMemcpy(a.data(), p, count * 4, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(out.data(), h, count * 2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < count; ++i)
                if (out[i] != __half_as_ushort(__float2half_rn(a[i]))) match = false;
            if (!match) {
                std::fprintf(stderr, "RoPE differs for rd=%d at pos=%d\n", rd, pos);
                break;
            }
        }
        if (!match) break;
    }
    for (auto ptr : {p, q, fr}) check(cudaFree(ptr));
    check(cudaFree(h));
    return match;
}

// One light expert, two partial tiles and two full tiles. Compare the intermediate F16 rows as well.
bool experts(int type, int bytes) {
    using namespace strata::ds4::gguf::iq;
    constexpr int D = 1024, F = 512, N = 4, T = 220;
    const size_t size = (size_t) D * F / 256 * bytes;
    std::mt19937 rng(1214);
    std::vector<uint8_t> blob(N * 3 * size);
    for (auto& i : blob) i = (uint8_t) (2 + rng() % 53);   // finite block scales
    std::vector<int> bounds{9, 17, 34, 101, 229}, ids(T);
    for (auto& i : ids) i = (int) (rng() % T);
    std::vector<float> x(T * D), ref(x.size()), got(ref);
    std::vector<uint16_t> x16(x.size()), h(T * F), h2(h);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (int(rng() % 65536) - 32768) / 32769.0f;
        const __half_raw v = __float2half_rn(x[i]);
        x16[i] = v.x;
    }
    SetArgs a;
    a.wbase = upload(blob), a.stride = 3 * size, a.tr[1] = size, a.tr[2] = 2 * size;
    a.bounds = upload(bounds), a.row0 = bounds[0], a.max_rows = 128, a.n_exp = N;
    a.n_embd = D, a.n_ff = F, a.limit = 7.0f, a.tg = a.td = type;
    a.xf = upload(x), a.idx = upload(ids), a.h = upload(h), a.y = upload(ref);
    for (bool local : {false, true}) {
        if (local) a.xf16 = upload(x16);
        check(cudaMemset(a.h, local ? 0x7f : 0, h.size() * 2));
        check(cudaMemset(a.y, local ? 0x7f : 0, got.size() * 4));
        a.ldx = D, a.ldo = F;
        if (!set_gate_up(a, nullptr)) return false;
        a.ldx = F, a.ldo = D, a.xh = a.h;
        if (!set_down(a, nullptr)) return false;
        check(cudaMemcpy((local ? h2 : h).data(), a.h, h.size() * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy((local ? got : ref).data(), a.y, ref.size() * 4, cudaMemcpyDeviceToHost));
    }
    for (auto ptr : {(void*) a.wbase, (void*) a.bounds, (void*) a.idx, (void*) a.xf, (void*) a.xf16, (void*) a.h, (void*) a.y})
        check(cudaFree(ptr));
    return h == h2 && !std::memcmp(ref.data(), got.data(), ref.size() * 4) &&
           std::all_of(ref.begin(), ref.end(), [](float f) { return std::isfinite(f); });
}

// Several picks of the same token can be in one batch, in a different order from their picks.
bool combine(int T, int D, int k) {
    using namespace strata::ds4;
    std::mt19937 rng(1214);
    std::vector<int> order(T * k), pos(T * kPicks, -1), rows(T * k);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    for (int r = 0; r < T * k; ++r) {
        rows[r] = order[r] / k;
        pos[rows[r] * kPicks + order[r] % k] = r;
    }
    std::vector<float> acc(T * D), w(T * kPicks), y(T * k * D);
    for (auto v : {&acc, &w, &y})
        for (auto& f : *v) f = (int(rng() % 65536) - 32768) / 32769.0f;
    int *p = upload(pos), *rt = upload(rows);
    float *a = upload(acc), *b = upload(acc), *rw = upload(w), *out = upload(y);
    const size_t bytes = acc.size() * sizeof(float);
    std::vector<float> got(acc.size());
    int first = 0;
    for (int n : {0, 1, 7, T / 3, T - 1, T, T + 1, T * k}) {
        const int end = std::min(T * k, first + n);
        moe_combine(a, out + first * D, p, rw, T, k, first, end, D, nullptr);
        moe_combine(b, out + first * D, p, rw, T, k, first, end, D, nullptr, rt);
        check(cudaMemcpy(acc.data(), a, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(), b, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(acc.data(), got.data(), bytes)) {
            std::fprintf(stderr, "%d tokens, %d picks, rows %d to %d differ\n", T, k, first, end);
            return false;
        }
        first = end;
        if (first == T * k) break;
    }
    for (auto ptr : {a, b, rw, out}) check(cudaFree(ptr));
    check(cudaFree(p));
    check(cudaFree(rt));
    return true;
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    for (int d = 0; d < count; ++d) {
        check(cudaSetDevice(d));
        if (!router() || !indexer() || !attention() || !prompt_attention() || !prompt_finish()) {
            std::fprintf(stderr, "CUDA%d: router, indexer or packed attention differs\n", d);
            return 1;
        }
        using namespace strata::ds4::gguf::iq;
        if (!experts(kIQ1_S, 50) || !experts(kIQ1_M, 56) || !experts(kIQ2_XXS, 66) || !experts(kIQ2_S, 82) ||
            !experts(kIQ3_XXS, 98) || !experts(kIQ3_S, 110)) {
            std::fprintf(stderr, "CUDA%d: expert tiles differ\n", d);
            return 1;
        }
        for (int k : {1, 6, 8})
            if (!combine(193, 513, k) || !combine(681, 5120, k) || !combine(8192, 127, k)) return 1;
        std::printf("CUDA%d: router, indexer, packed attention, expert tiles and per-batch sums match\n", d);
    }
    return 0;
}

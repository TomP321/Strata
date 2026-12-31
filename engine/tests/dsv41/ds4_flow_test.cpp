// Check the copies into RAM and staging and the two GPUs' batch boundaries.
#include "ds4_ring_link.hpp"
#include "ds4_pool.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

#if defined(__linux__)
bool matrix_copy() {
    namespace os = strata::ds4::os;
    std::vector<uint8_t> src(2359296 + 33), dst(src.size() + 2, 0xab);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 131 + i / 256);
    FILE* f = std::tmpfile();
    if (!f) return false;
    bool ok = std::fwrite(src.data(), 1, src.size(), f) == src.size() && std::fflush(f) == 0;
    const int fd = fileno(f);
    // Exercise the same alignment and short reads on filesystems without O_DIRECT.
    const auto direct = os::open_direct("/proc/self/fd/" + std::to_string(fd));
    const auto reader = direct == os::kBadFd ? fd : direct;
    for (size_t off : {0, 3, 4095, 4096, 2359296}) {
        const size_t n = src.size() - off;
        std::fill(dst.begin(), dst.end(), 0xab);
        ok = ok && os::try_direct_copy(reader, dst.data() + 1, n, off) &&
             !std::memcmp(dst.data() + 1, src.data() + off, n) && dst[0] == 0xab && dst[n + 1] == 0xab;
    }
    // A cached matrix, a missing descriptor and a short file all leave the destination for the buffered reader.
    std::fill(dst.begin(), dst.end(), 0xab);
    ok = ok && !os::try_direct_copy(reader, dst.data(), 4096, 3, src.data() + 3) &&
         !os::try_direct_copy(os::kBadFd, dst.data(), 4096, 3) &&
         !os::try_direct_copy(reader, dst.data(), 4096, src.size() - 3) &&
         std::all_of(dst.begin(), dst.end(), [](uint8_t b) { return b == 0xab; });
    // The prompt queue uses this same helper when a slot has no alignment padding.
    strata::ds4::IoQueue io(1);
    for (bool cached : {false, true}) {
        std::atomic<int> left{1};
        std::atomic<bool> bad{false};
        strata::ds4::IoQueue::Job j;
        j.fd = fd;
        j.dfd = reader;
        j.off = 4095;
        j.len = 131074;
        j.dst = dst.data() + 1;
        j.map = cached ? src.data() + j.off : nullptr;
        j.exact = true;
        j.left = &left;
        j.bad = &bad;
        std::fill(dst.begin(), dst.end(), 0xab);
        io.push(&j, 1);
        while (left.load(std::memory_order_acquire)) io.wait_any(500);
        ok = ok && !bad && !std::memcmp(j.dst, src.data() + j.off, j.len) && dst[0] == 0xab && dst[j.len + 1] == 0xab &&
             io.direct_bytes() == j.len && io.buffered_bytes() == (cached ? j.len : 0);
    }
    os::close_fd(direct);
    std::fclose(f);
    return ok;
}
#endif

bool staged(bool stream, size_t offset, size_t n) {
    using strata::ds4::IoQueue;
    std::vector<uint8_t> src(n + 3), dst(n + 256, 0xab);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 131 + i / 256);
    uint8_t* d = dst.data() + 64 + offset + ((-(uintptr_t) dst.data()) & 63);
    std::atomic<int> left{2};
    IoQueue io(2, stream);
    IoQueue::Job jobs[2];
    for (size_t i = 0; i < 2; ++i) {
        jobs[i].dst = d + i * (n / 2);
        jobs[i].mem = src.data() + 3 + i * (n / 2);
        jobs[i].len = n / 2;
        jobs[i].left = &left;
    }
    io.push(jobs, 2);
    while (left.load(std::memory_order_acquire)) io.wait_any(500);
    return !std::memcmp(d, src.data() + 3, n) && d[-1] == 0xab && d[n] == 0xab;
}

bool check(size_t ring, size_t begin, size_t count, size_t early) {
    const size_t end = begin + count;
    const size_t split = strata::ds4::flow_peer_begin(begin, end, early, ring);
    if (split < begin + early || split > end || (split < end && end - split < ring / 2)) return false;
    if (count >= 6 * ring && split == end) return false;
    const size_t goal = begin + (count + std::min(early, ring / 2)) / 2;
    auto distance = [goal](size_t i) { return i >= goal ? i - goal : goal - i; };
    for (size_t i = begin; i < end;) {
        const size_t limit = std::min({end, i + ring / 2, i + ring - i % ring});
        if (strata::ds4::flow_batch_end(i, end, ring) != limit || (i < split && split < limit)) return false;
        if (split != end && i > begin && i >= begin + early && distance(i) < distance(split)) return false;
        i = limit;
    }
    return true;
}

}  // namespace

int main() {
#if defined(__linux__)
    if (!matrix_copy()) {
        std::fprintf(stderr, "direct matrix copy or buffered fallback failed\n");
        return 1;
    }
#endif
    for (bool stream : {false, true})
        for (size_t off : {0, 3})
            for (size_t n : {126, 131072, 131074, 2359296})
                if (!staged(stream, off, n)) {
                    std::fprintf(stderr, "staging %zu bytes at offset %zu, streaming %d\n", n, off, stream);
                    return 1;
                }
    size_t cases = 0;
    for (size_t ring : {4, 12, 16, 24, 32, 48})
        for (size_t start = 0; start < ring; ++start)
            for (size_t n = 0; n <= 384; ++n)
                for (size_t early = 0; early <= std::min(n, 2 * ring); ++early) {
                    if (!check(ring, 3 * ring + start, n, early)) {
                        std::fprintf(stderr, "ring %zu, start %zu, %zu experts, %zu early\n", ring, start, n, early);
                        return 1;
                    }
                    ++cases;
                }
    std::printf("%zu prompt splits keep the original batches and early reads\n", cases);
    return 0;
}

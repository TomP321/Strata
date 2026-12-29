// Check the copies into staging and the two GPUs' batch boundaries.
#include "ds4_ring_link.hpp"
#include "ds4_pool.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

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

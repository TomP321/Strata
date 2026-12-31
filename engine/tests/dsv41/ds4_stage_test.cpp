// The single-session hand-off. Exercise the wire format without SSH or a GPU.
#include "ds4_stage.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace strata::ds4;

bool placement() {
    // Layer 0 ties up two fixed slots and lends its last seven to the prompt.
    // Layer 1's next permanent hit is worth more per byte.
    StageSlots cold{11, 2, 7, 2, {100, 100, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3}};
    StageSlots hot{11, 0, 0, 1, std::vector<uint32_t>(16, 1)};
    StageSlots empty{11, 0, 0, 1, std::vector<uint32_t>(16, 0)};
    StageSlots full{16, 0, 0, 1, hot.hits};
    std::vector<StageSlots> v{cold, hot, empty, full};
    StageLink::rebalance(v, 0, 2, 2);
    if (v[0].count != 11 || v[1].count != 11) return false;
    StageLink::rebalance(v, 4, 2, 2);
    if (v[0].count != 9 || v[1].count != 15 || v[2].count != 11 || v[3].count != 16) return false;

    // Preserve the quarter-recent boundary and the spare even when the tail is short.
    cold.tail = 0;
    v = {cold, hot};
    StageLink::rebalance(v, 4, 2, 4);
    if (v[0].count != 9 || v[1].count != 15) return false;
    cold.fixed = 7;
    v = {cold, hot};
    StageLink::rebalance(v, 4, 2, 2);
    if (v[0].count != 10 || v[1].count != 13) return false;

    // At 32 slots the spare and 17 overlays leave only 14 recent slots.
    if (RecentSlots::capacity(32, 17, 28, 2) != 14 || RecentSlots::capacity(32, 0, 28, 2) != 15 ||
        RecentSlots::capacity(18, 17, 28, 2) != 0) return false;
    v = {{32, 17, 5, 1, std::vector<uint32_t>(64, 1)}, {40, 2, 5, 1, std::vector<uint32_t>(64, 1)},
         {40, 2, 5, 1, std::vector<uint32_t>(64, 1)}};
    v[0].hits[0] = 2000;
    v[1].hits[0] = 1000;
    StageLink::rebalance(v, 4, 15, 2);
    if (v[0].count != 32 || v[1].count != 36 || v[2].count != 44) return false;

    // Fill and landing in flight. The third slot was adopted in this tick.
    if (RecentSlots::victim({-1, 1, 2}, {3, -1, -1}, {-1, 4, -1}, {0, 1, 7}, 7) != -1 ||
        RecentSlots::victim({-1, 1, 2}, {3, -1, -1}, {-1, 4, -1}, {0, 1, 7}, 8) != 2 ||
        RecentSlots::victim({2, -1}, {-1, -1}, {-1, -1}, {1, 3}, 7) != 1 ||
        RecentSlots::victim({2, 3}, {-1, -1}, {-1, -1}, {3, 1}, 7) != 1) return false;

    // A greedy choice can waste a byte. Never trade away total profile coverage.
    v = {{9, 0, 0, 3, std::vector<uint32_t>(16, 1)}, {8, 0, 0, 2, std::vector<uint32_t>(20, 1)}};
    StageLink::rebalance(v, 4, 2, 2);
    return v[0].count == 9 && v[1].count == 8;
}

struct Pair {
    StageLink server, worker;
    Pair() {
        int f[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, f)) std::abort();
        server.last = worker.first = true;
        server.in = server.out = f[0];
        worker.in = worker.out = f[1];
    }
    ~Pair() {
        ::close(server.in);
        ::close(worker.in);
    }
};

bool round_trip(int rows) {
    Pair p;
    std::vector<float> sent(rows * StageLink::row_floats), got(sent.size());
    for (size_t i = 0; i < sent.size(); ++i) sent[i] = (float) i - 0.125f;
    if (rows >= 32) {
        uint32_t v = 13;
        for (size_t i = 0; i < sent.size(); ++i) {
            v = v * 1664525u + 1013904223u;
            // Mix compressible and raw packets, including NaNs and signed zero.
            if (i % 23 == 0 || (i / 16384) % 3 == 2) std::memcpy(&sent[i], &v, 4);
        }
        std::memset(&sent[0], 0, 4);
        sent[1] = -0.0f;
    }
    bool ok = false;
    std::thread first([&] {
        StageFrame f;
        int a = 0, b = 0;
        ok = p.worker.ready(1 << 20, 8192, 5012, 5012, a, b) && p.worker.next(f) &&
             f.op == StageOp::reset && p.worker.next(f) && f.op == StageOp::wave && f.arg == 191 &&
             f.pos == 181 && p.worker.next(f) && f.op == StageOp::window &&
             f.pos == 181 && f.n == rows && f.seq == 5 && p.worker.result(f.pos, f.n, sent.data());
        shutdown(p.worker.in, SHUT_RDWR);
    });
    int experts = 0, ram = 0;
    const bool received = p.server.ready(1 << 20, 8192, 0, 0, experts, ram) &&
                          experts == 5012 && ram == 5012 && p.server.command(StageOp::reset, 0) &&
                          p.server.command(StageOp::keepalive, 0) && p.server.command(StageOp::keepalive, 0) &&
                          p.server.command(StageOp::wave, 181, 1, 191) &&
                          p.server.command(StageOp::window, 181, rows) && p.server.result(181, rows, got.data());
    shutdown(p.server.in, SHUT_RDWR);
    first.join();
    return ok && received && !std::memcmp(sent.data(), got.data(), got.size() * sizeof(float));
}

// Requests made inside a chunk reuse its sequence number. Once its
// result arrives, requests from the server advance the command stream.
bool engram() {
    Pair p;
    std::vector<float> state(2 * StageLink::row_floats, 0.125f);
    bool ok = false;
    std::thread first([&] {
        StageFrame f;
        int answer = 0;
        StageChunk plan;
        ok = p.worker.next(f) && f.op == StageOp::chunk && f.seq == 1 && p.worker.receive(&plan, sizeof(plan)) &&
             plan.pipeline == 1 && plan.ahead == 7;
        const uint32_t ids[] = {7, 123456789u};
        ok = ok && p.worker.engram(12, 1, ids, 2) && p.worker.receive(&answer, sizeof(answer)) && answer == 17;
        ok = ok && !p.worker.engram(12, 1, ids, 2, -2) && !p.worker.engram(12, 1, nullptr, 2, 2) &&
             p.worker.engram(12, 1, ids, 2, 2);
        ok = ok && p.worker.engram(12, 1, nullptr, 2, -2) && p.worker.receive(&answer, sizeof(answer)) && answer == 17;
        ok = ok && p.worker.result(12, 2, state.data());
        shutdown(p.worker.in, SHUT_RDWR);
    });
    std::vector<float> out(state.size());
    int calls = 0;
    auto help = [&](const StageFrame& f) {
        if (f.op == StageOp::engram) {
            ++calls;
            uint32_t ids[2];
            const int value = 17;
            if (f.seq != 1 || f.pos != 12 || f.arg != 1 || f.n != 2) return false;
            if (f.count == -2) return calls == 3 && p.server.send(&value, sizeof(value));
            return (f.count == 0 || f.count == 2) && p.server.receive(ids, sizeof(ids)) && ids[0] == 7 &&
                   ids[1] == 123456789u && (f.count || p.server.send(&value, sizeof(value)));
        }
        return false;
    };
    const StageChunk plan{7, 1};
    const bool received = p.server.command(StageOp::chunk, 12, 2) && p.server.send(&plan, sizeof(plan)) &&
                          p.server.result(12, 2, out.data(), help);
    shutdown(p.server.in, SHUT_WR);
    first.join();
    return ok && received && calls == 3 && out == state;
}

// A payload is larger than the socket buffers. The next request can
// already execute, but its frame must follow the end of the first tensor.
bool overlap() {
    Pair p;
    constexpr int n = 48;
    std::vector<float> a(n * StageLink::row_floats, -1.5f), b(a.size(), 0.125f);
    std::vector<float> got(a.size());
    bool ok = false;
    std::thread first([&] {
        StageFrame f;
        ok = true;
        for (int i = 0; i < 4 && ok; ++i) {
            p.worker.stats.elapsed_ms = i;
            ok = p.worker.next(f) && f.op == StageOp::chunk && f.pos == i * n &&
                 p.worker.result(f.pos, f.n, (i % 2 ? b : a).data(), {}, i < 3);
        }
        p.worker.finish();
        shutdown(p.worker.in, SHUT_RDWR);
    });
    bool received = p.server.command(StageOp::chunk, 0, n);
    for (int i = 0; i < 4 && received; ++i) {
        auto advance = [&] { return i == 3 || p.server.command(StageOp::chunk, (i + 1) * n, n); };
        received = p.server.result(i * n, n, got.data(), {}, false, advance) &&
                   p.server.stats.elapsed_ms == i && got == (i % 2 ? b : a);
    }
    shutdown(p.server.in, SHUT_RDWR);
    first.join();
    return ok && received && p.server.seq == 4;
}

bool interrupted() {
    constexpr int n = 32;
    std::vector<float> data(n * StageLink::row_floats, 0.125f);
    {
        Pair p;
        if (!p.worker.result(0, n, data.data(), {}, true)) return false;
        shutdown(p.server.in, SHUT_RDWR);
        p.worker.finish();
        if (!p.worker.broken || p.worker.send(data.data(), 4)) return false;
    }
    // A block header followed by only part of its first packet must
    // invalidate this session before the next request can use the buffer.
    Pair p;
    StageFrame f;
    f.op = StageOp::result;
    f.n = n;
    f.count = 1;
    StageStats stats{};
    const uint16_t length = 1024;
    if (!p.worker.send(&f, sizeof(f)) || !p.worker.send(&stats, sizeof(stats)) ||
        !p.worker.send(&length, sizeof(length)) || !p.worker.send(data.data(), 100)) return false;
    shutdown(p.worker.out, SHUT_WR);
    return !p.server.result(0, n, data.data()) && p.server.broken && !p.server.command(StageOp::reset, 0);
}

bool invalid() {
    for (int i = 0; i < 6; ++i) {
        Pair p;
        StageFrame f;
        f.op = StageOp::result;
        f.pos = 7;
        f.n = 1;
        switch (i) {
        case 0: ++f.version; break;
        case 1: ++f.seq; break;
        case 2: ++f.n; break;
        case 3: ++f.pos; break;
        case 4: f.op = StageOp::reset; break;
        case 5: break;   // truncated tensor
        }
        float data[StageLink::row_floats];
        if (!p.worker.send(&f, 3) || !p.worker.send((char*) &f + 3, sizeof(f) - 3)) return false;
        shutdown(p.worker.out, SHUT_WR);
        if (p.server.result(7, 1, data) || !p.server.broken || p.server.command(StageOp::reset, 0)) return false;
    }
    Pair p;
    int a, b;
    if (!p.worker.ready(1024, 512, 10, 9, a, b) || p.server.ready(1024, 256, 10, 9, a, b)) return false;
    StageFrame f;
    Pair idle;
    if (!idle.server.command(StageOp::keepalive, 3) || !idle.server.command(StageOp::reset, 0) ||
        idle.worker.next(f) || !idle.worker.broken) return false;
    Pair other;
    f = {};
    f.seq = 2;
    return other.server.send(&f, sizeof(f)) && !other.worker.next(f) && other.worker.broken;
}

bool memory() {
    constexpr uint64_t gb = 1ull << 30;
    StageMemory m;
    if (m.available(UINT64_MAX) || m.available(16 * gb) || m.available(24 * gb)) return false;
    m.charge(120 * gb, 50 * gb, true);
    if (m.available(120 * gb, 6 * gb) != 40 * gb || m.available(70 * gb)) return false;
    m.charge(120 * gb, 39 * gb);
    // Neither a transient increase in MemAvailable nor the fact that
    // anonymous pages already count as used can enlarge the first budget.
    if (m.available(125 * gb) != 7 * gb || m.available(81 * gb) != 7 * gb) return false;
    m.charge(81 * gb, 3 * gb);
    return m.available(78 * gb) == 4 * gb && m.available(76 * gb) == 2 * gb &&
           m.available(76 * gb, 3 * gb) == 0;
}

bool prompts() {
    auto sizes = [](int n, int cap = 4096) {
        return StageLink::prompt_sizes(n, StageLink::prompt_limit(n, cap));
    };
    if (sizes(512) != std::vector<int>{512} || sizes(513) != std::vector<int>{257, 256} ||
        sizes(1000) != std::vector<int>{500, 500} || sizes(1019) != std::vector<int>{510, 509} ||
        sizes(1537) != std::vector<int>{769, 768} || sizes(2048) != std::vector<int>{1024, 1024} ||
        sizes(4096) != std::vector<int>(4, 1024) || sizes(4097) != std::vector<int>{1025, 1024, 1024, 1024} ||
        sizes(8192) != std::vector<int>(4, 2048)) return false;
    for (int cap : {256, 512, 2048, 4096, 8192})
        for (int n = 257; n < 18000; n += 13) {
            int total = 0;
            for (int count : sizes(n, cap)) {
                if (count < 128 || count > cap) return false;
                total += count;
            }
            if (total != n) return false;
        }
    return true;
}

bool roles() {
    Pair p;
    StageLink local;
    for (int il = 0; il < 43; ++il)
        if (!local.owns(il) || p.worker.owns(il) != (il < 20) || p.server.owns(il) != (il >= 20)) return false;
    for (const char* key : {"DS4_STAGE_HOST", "DS4_STAGE_ROOT", "DS4_STAGE_WORKER", "DS4_STAGE_SLOTS", "DS4_STAGE_LEASE"})
        unsetenv(key);
    std::string err;
    if (!local.open(8192, true, err) || local.paired()) return false;
    setenv("DS4_STAGE_ROOT", "/home/user/Strata", 1);
    setenv("DS4_STAGE_HOST", "-v", 1);
    if (local.open(8192, true, err)) return false;
    setenv("DS4_STAGE_HOST", "user@machine", 1);
    setenv("DS4_STAGE_LEASE", "invalid lease", 1);
    if (local.open(4096, true, err)) return false;
    unsetenv("DS4_STAGE_LEASE");
    setenv("DS4_STAGE_ROOT", "/tmp/bad\npath", 1);
    if (local.open(8192, true, err)) return false;
    setenv("DS4_STAGE_WORKER", "1", 1);
    return !local.open(8192, true, err);
}
}  // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    if (!round_trip(32) || !round_trip(49)) return 1;
    if (!memory() || !placement() || !prompts() || !roles() || !round_trip(1) || !round_trip(16) || !engram() ||
        !overlap() || !interrupted() || !invalid()) {
        std::fprintf(stderr, "stage test failed\n");
        return 1;
    }
    return 0;
}

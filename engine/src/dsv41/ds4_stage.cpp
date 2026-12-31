// The first stage speaks on stdin/stdout of one SSH process. No network listener.
// stderr stays separate so a progress line can never be read as a tensor.
#include "ds4_stage.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace strata::ds4 {

// Keep the spare and all fixed overlay experts outside the recent slots.
int RecentSlots::capacity(int slots, int fixed, int requested, int divisor) {
    if (slots < 8 || requested <= 0 || divisor < 1) return 0;
    return std::max(0, std::min({requested, (slots - 1) / divisor, slots - 1 - fixed}));
}

int RecentSlots::victim(const std::vector<int>& resident, const std::vector<int>& fill, const std::vector<int>& land,
                        const std::vector<unsigned>& stamp, unsigned now) {
    int v = -1;
    for (size_t i = 0; i < resident.size(); ++i) {
        if (fill[i] >= 0 || land[i] >= 0) continue;
        if (resident[i] < 0) return (int) i;
        // A just-adopted slot already has a write in this unordered table batch.
        if (stamp[i] != now && (v < 0 || stamp[i] < stamp[v])) v = (int) i;
    }
    return v;
}

// Pool only movable permanent slots. Each extra one earns the marginal
// fraction of layer hits per byte. Keep the spare, recent and tail sizes.
void StageLink::rebalance(std::vector<StageSlots>& layers, int radius, int recent, int divisor) {
    if (radius <= 0 || recent < 0 || divisor < 1) return;
    struct Bid { double value; int slot, layer; };
    std::vector<Bid> bids;
    std::vector<int> next;
    size_t budget = 0;
    double gain = 0;
    for (int i = 0; i < (int) layers.size(); ++i) {
        const auto& l = layers[i];
        const int n = (int) l.hits.size();
        next.push_back(l.count);
        if (!l.bytes || l.count < 8 || l.count >= n || recent > (l.count - 1) / divisor) continue;
        const int low = std::max({8, l.count - radius, 1 + recent * divisor, l.tail + std::max(1, l.fixed),
                                  l.fixed + 1 + recent});
        if (low > l.count) continue;
        double total = 0;
        for (auto h : l.hits) total += h;
        if (!total) continue;
        next[i] = low;
        budget += (l.count - low) * l.bytes;
        for (int k = low; k < std::min(n - 1, l.count + radius); ++k) {
            const double share = l.hits[k - 1 - recent] / total;
            bids.push_back({share / l.bytes, k, i});
            if (k < l.count) gain -= share;
        }
    }
    std::sort(bids.begin(), bids.end(), [](const Bid& a, const Bid& b) {
        if (a.value != b.value) return a.value > b.value;
        return a.slot != b.slot ? a.slot < b.slot : a.layer < b.layer;
    });
    for (const auto& b : bids) {
        const size_t bytes = layers[b.layer].bytes;
        if (bytes > budget) continue;
        ++next[b.layer];
        budget -= bytes;
        gain += b.value * bytes;
    }
    // With unequal slot sizes the last indivisible bid can cost more than it saves.
    if (gain > 1e-12)
        for (size_t i = 0; i < layers.size(); ++i) layers[i].count = next[i];
}

StagePrompt StagePrompt::for_rows(int n, int threads) {
    StagePrompt p;
    if (n <= 384) p = {6, 200, 76, 6, 7};
    else if (n <= 640) p = {7, 272, 72, 8, 10};
    else if (n <= 1536) p = {8, 304, 70, 14, 20};
    else p = {8, 304, 72, 28, 34};
    if (threads > 0 && threads < 12) p.cap = p.cap * threads / 12;
    return p;
}

uint64_t StageMemory::available(uint64_t free, uint64_t pending) const {
    // Leave room for the rest of the model, the OS and Engram's page cache.
    constexpr uint64_t reserve = 24ull << 30;
    if (free == UINT64_MAX || free <= pinned || free - pinned <= reserve) return 0;
    const uint64_t room = std::min(remaining, free - pinned - reserve);
    return room > pending ? room - pending : 0;
}

void StageMemory::charge(uint64_t free, uint64_t bytes, bool file_pages) {
    remaining = available(free, bytes);
    if (file_pages) pinned += bytes;
}

// One small prompt fits in a single pass. Let the server start halfway
// through medium prompts. Longer prompts overlap both stages and the
// transfer of a third chunk. Respect the scratch space on either host.
int StageLink::prompt_limit(int n, int capacity) {
    const int limit = n <= 2048 ? std::max(512, (n + 1) / 2) : std::clamp((n + 3) / 4, 1024, 2048);
    return std::min(capacity, limit);
}

std::vector<int> StageLink::prompt_sizes(int n, int limit) {
    // Equal chunks avoid a short final pass. The drafter needs its
    // last 128 rows together even when n is one row over the limit.
    const int parts = 1 + (n - 1) / limit;
    std::vector<int> sizes(parts, n / parts);
    for (int i = 0; i < n % parts; ++i) ++sizes[i];
    return sizes;
}

StageLink::~StageLink() { close(); }

void StageLink::finish() {
    if (writer.valid() && !writer.get()) broken = true;
    if (child < 0 || in < 0) return;
    if (!broken) command(StageOp::quit, 0);
    ::close(in);
    in = out = -1;
}

void StageLink::close() {
    if (child < 0) return;
    finish();
    const int grace = broken ? 150 : 1500;
    for (int i = 0; i < grace + 50; ++i) {
        const int r = waitpid(child, nullptr, WNOHANG);
        if (r == child || (r < 0 && errno == ECHILD)) {
            child = -1;
            return;
        }
        if (i == grace) kill(child, SIGTERM);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    kill(child, SIGKILL);
    while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
    child = -1;
}

bool StageLink::open(int chunk, bool cache, std::string& err) {
    const char* host = std::getenv("DS4_STAGE_HOST");
    const char* root = std::getenv("DS4_STAGE_ROOT");
    first = std::getenv("DS4_STAGE_WORKER") != nullptr;
    last = host != nullptr;
    if (const char* n = std::getenv("DS4_STAGE_SLOTS")) {
        char* rest = nullptr;
        const long s = std::strtol(n, &rest, 10);
        if (*rest || s < 20 || s > 384 || cache) {
            err = "DS4_STAGE_SLOTS needs 20..384 slots and --no-expert-cache";
            return false;
        }
        slots = (int) s;
    }
    if (!paired() && !root) return true;
    if ((first && last) || (!last && root)) {
        err = "choose either the first stage or the server";
        return false;
    }
    std::signal(SIGPIPE, SIG_IGN);
    if (first) {
        in = STDIN_FILENO;
        out = STDOUT_FILENO;
        return true;
    }
    // A remote shell parses the last SSH argument. Quote the checkout
    // path as one word, including any spaces or apostrophes in it.
    const char* safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.";
    if (!host || !*host || host[0] == '-' || host[std::strspn(host, (std::string(safe) + "@").c_str())] ||
        !root || root[0] != '/' || std::strpbrk(root, "\r\n")) {
        err = "combined mode needs an SSH host and an absolute Strata directory";
        return false;
    }
    std::string cmd = "exec ";
    if (std::getenv("DS4_STAGE_SYSTEMD") && std::getenv("DS4_STAGE_LEASE")) {
        // Pass SSH's file descriptors directly to the worker. Never print a unit name on stdout.
        cmd += "systemd-run --user --pipe --collect --wait --quiet --service-type=exec "
               "--unit=strata-stage.service --property=MemorySwapMax=0 --property=TimeoutStopSec=60 -- ";
    }
    cmd += "'";
    for (const char* p = root; *p; ++p) {
        if (*p == '\'') cmd += "'\\''";
        else cmd += *p;
    }
    cmd += "/terminal/strata' stage --stage-chunk " + std::to_string(chunk);
    if (const char* lease = std::getenv("DS4_STAGE_LEASE")) {
        if (std::strlen(lease) != 32 || std::strspn(lease, "0123456789abcdef") != 32) {
            err = "invalid first-stage service lease";
            return false;
        }
        cmd += std::string(" --lease ") + lease;
    }
    if (!cache) cmd += " --fixed";
    if (slots) cmd += " --stage-slots " + std::to_string(slots);
    const char* argv[] = {"ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oConnectTimeout=10",
                          "-oForwardAgent=no", "-oClearAllForwardings=yes", "-oForwardX11=no",
                          "-oServerAliveInterval=10", "-oServerAliveCountMax=3", "--", host, cmd.c_str(), nullptr};
    int fd[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fd) < 0) {
        err = "cannot create the first stage's pipes";
        return false;
    }
    posix_spawn_file_actions_t actions;
    int rc = posix_spawn_file_actions_init(&actions);
    if (rc == 0) {
        rc = posix_spawn_file_actions_adddup2(&actions, fd[1], STDIN_FILENO);
        if (!rc) rc = posix_spawn_file_actions_adddup2(&actions, fd[1], STDOUT_FILENO);
        if (!rc) rc = posix_spawnp(&child, "ssh", &actions, nullptr, const_cast<char**>(argv), environ);
        posix_spawn_file_actions_destroy(&actions);
    }
    ::close(fd[1]);
    if (rc) {
        ::close(fd[0]);
        child = -1;
        err = "starting the first stage: " + std::string(std::strerror(rc));
        return false;
    }
    in = out = fd[0];
    return true;
}

static bool transfer(int fd, void* buf, size_t bytes, bool writing) {
    auto* p = static_cast<unsigned char*>(buf);
    while (bytes) {
        pollfd f{fd, (short) (writing ? POLLOUT : POLLIN), 0};
        // The server also writes while idle. Bound the wait even then:
        // a host that loses power may never close its end of SSH.
        const int r = poll(&f, 1, 900000);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0 || !(f.revents & f.events)) return false;
        const size_t take = bytes > 65536 ? 65536 : bytes;
        const ssize_t n = writing ? ::write(fd, p, take) : ::read(fd, p, take);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0) return false;
        p += n;
        bytes -= (size_t) n;
    }
    return true;
}

// The sign and mantissa travel unchanged. In a prompt most exponents
// are in a narrow interval. Three bits index seven consecutive exponents,
// with an escape carrying the original byte. Process a packet at a time
// so the link carries it while the next packet is packed or unpacked.
static constexpr size_t packet = 16384;
static size_t pack_rows(const float* src, size_t n, unsigned char* buf) {
    auto bits = [src](size_t i) {
        uint32_t v;
        std::memcpy(&v, src + i, sizeof(v));
        return v;
    };
    int hist[256]{};
    for (size_t i = 0; i < n; i += 17) ++hist[(bits(i) >> 23) & 255];
    int best = 0, base = 0, hits = 0;
    for (int i = 0; i < 256; ++i) {
        hits += hist[i];
        if (i >= 7) hits -= hist[i - 7];
        if (i >= 6 && hits > best) {
            best = hits;
            base = i - 6;
        }
    }
    unsigned char* extra = buf + 1 + n / 8 * 27;
    buf[0] = (unsigned char) base;
    for (size_t i = 0; i < n; i += 8) {
        if (extra > buf + n * 4 - 8) return 0;
        unsigned char* p = buf + 1 + i / 8 * 27;
        uint32_t codes = 0;
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = bits(i + j);
            const uint32_t m = (u & 0x7fffff) | ((u >> 8) & 0x800000);
            std::memcpy(p + 3 * j, &m, 4);   // the next value overwrites byte 3
            const unsigned e = (u >> 23) & 255;
            const unsigned idx = std::min(e - (unsigned) base, 7u);
            codes |= idx << (3 * j);
            *extra = (unsigned char) e;
            extra += idx == 7;
        }
        std::memcpy(p + 24, &codes, 3);
    }
    return extra < buf + n * 4 ? (size_t) (extra - buf) : 0;
}

static bool unpack_rows(const unsigned char* buf, size_t len, float* dst, size_t n) {
    const unsigned char* extra = buf + 1 + n / 8 * 27;
    if (extra > buf + len || buf[0] > 249) return false;
    for (size_t i = 0; i < n; i += 8) {
        const unsigned char* p = buf + 1 + i / 8 * 27;
        uint32_t codes = 0;
        std::memcpy(&codes, p + 24, 3);
        for (int j = 0; j < 8; ++j) {
            uint32_t m;
            std::memcpy(&m, p + 3 * j, 4);
            const unsigned idx = (codes >> (3 * j)) & 7;
            if (idx == 7 && extra == buf + len) return false;
            const uint32_t e = idx == 7 ? *extra++ : buf[0] + idx;
            const uint32_t u = (m & 0x7fffff) | ((m & 0x800000) << 8) | (e << 23);
            std::memcpy(dst + i + j, &u, sizeof(u));
        }
    }
    return extra == buf + len;
}

static bool tensor(int fd, float* data, size_t bytes, bool writing, bool packed) {
    if (!packed) return transfer(fd, data, bytes, writing);
    if (bytes % (8 * sizeof(float))) return false;
    unsigned char buf[packet * sizeof(float) + 2];
    while (bytes) {
        const size_t n = std::min(bytes / sizeof(float), packet);
        uint16_t len = 0;
        if (writing) {
            len = (uint16_t) pack_rows(data, n, buf + 2);
            std::memcpy(buf, &len, 2);
            if (!transfer(fd, buf, len + 2, true)) return false;
        } else {
            if (!transfer(fd, &len, sizeof(len), false) || len >= n * sizeof(float)) return false;
            if (len && (!transfer(fd, buf, len, false) || !unpack_rows(buf, len, data, n))) return false;
        }
        if (!len && !transfer(fd, data, n * sizeof(float), writing)) return false;
        data += n;
        bytes -= n * sizeof(float);
    }
    return true;
}

bool StageLink::send(const void* buf, size_t bytes) {
    if (writer.valid() && !writer.get()) broken = true;
    if (!broken && transfer(out, const_cast<void*>(buf), bytes, true)) return true;
    broken = true;
    return false;
}

bool StageLink::receive(void* buf, size_t bytes) {
    if (!broken && transfer(in, buf, bytes, false)) return true;
    broken = true;
    return false;
}

bool StageLink::command(StageOp op, int64_t pos, int n, int arg, int count) {
    StageFrame f;
    f.op = op;
    f.pos = pos;
    f.n = n;
    f.arg = arg;
    f.count = count;
    f.seq = ++seq;
    return send(&f, sizeof(f));
}

bool StageLink::next(StageFrame& f) {
    while (receive(&f, sizeof(f)) && f.version == StageFrame{}.version && f.seq == ++seq) {
        if (f.op != StageOp::keepalive) return true;
        if (f.pos || f.n || f.arg || f.count) break;
    }
    broken = true;
    return false;
}

// copy of the same model and resolves the rows in that copy.
bool StageLink::engram(int64_t pos, int layer, const uint32_t* ids, int count, int ticket) {
    if (!first || count < 1 || layer < 0 || ticket < -4 || ticket > 4 || (ticket < 0) != !ids) return false;
    StageFrame f;
    f.op = StageOp::engram;
    f.seq = seq;
    f.pos = pos;
    f.n = count;
    f.arg = layer;
    f.count = ticket;
    return send(&f, sizeof(f)) && (ticket < 0 || send(ids, (size_t) count * sizeof(*ids)));
}

bool StageLink::result(int64_t pos, int rows, float* data, const std::function<bool(const StageFrame&)>& help,
                       bool pipeline, const std::function<bool()>& advance) {
    if (rows < 1) return false;
    const size_t bytes = rows * row_floats * sizeof(float);
    StageFrame f;
    if (first) {
        f.op = StageOp::result;
        f.pos = pos;
        f.n = rows;
        const bool pack = rows >= 32;
        f.count = pack;
        f.seq = seq;
        if (!send(&f, sizeof(f)) || !send(&stats, sizeof(stats))) return false;
        auto write_rows = [fd = out, data, bytes, pack] {
            return tensor(fd, data, bytes, true, pack);
        };
        if (!pipeline) {
            if (!write_rows()) broken = true;
            return !broken;
        }
        // Only the payload travels on the writer. It has exclusive use of
        // this buffer and the output until the next send joins it.
        writer = std::async(std::launch::async, write_rows);
        return true;
    }
    while (receive(&f, sizeof(f)) && f.version == StageFrame{}.version && f.seq == seq && f.pos == pos) {
        if (f.op == StageOp::result && f.n == rows && !f.arg &&
            (f.count == 0 || (f.count == 1 && rows >= 32)) && receive(&stats, sizeof(stats))) {
            if (advance && !advance()) break;
            const bool pack = f.count != 0;
            if (tensor(in, data, bytes, false, pack)) return true;
            break;
        }
        if (f.op != StageOp::engram || !help || !help(f)) break;
    }
    broken = true;
    return false;
}

bool StageLink::ready(int64_t context, int chunk, int experts, int ram, int& peer_experts, int& peer_ram) {
    StageFrame f;
    if (first) {
        f.pos = context;
        f.n = chunk;
        f.arg = experts;
        f.count = ram;
        return send(&f, sizeof(f));
    }
    if (!receive(&f, sizeof(f)) || f.version != StageFrame{}.version || f.op != StageOp::ready || f.seq != 0 ||
        f.pos != context || f.n != chunk || f.arg < 0 || f.arg > cut * 384 || f.count < 0 || f.count > f.arg) {
        broken = true;
        return false;
    }
    peer_experts = f.arg;
    peer_ram = f.count;
    return true;
}

}  // namespace strata::ds4

// One 1214 conversation, two hosts. The first runs layers 0..19. Layer 20 starts
// its own KV, index and candidate set. Only h and the lagged pre cross the cut.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <string>
#include <vector>

namespace strata::ds4 {

enum class StageOp : int32_t {
    ready, window, chunk, result, reset, checkpoint, mark, pin, restore, rollback, images, wave,
    engram, quit, keepalive
};

// Both engines target little-endian Linux x86-64. Values and tensors have their
// native representation. The zeroed spare fields are part of the wire format.
struct StageFrame {
    uint32_t version = 0x44533411;
    StageOp op = StageOp::ready;
    int64_t pos = 0;
    int32_t n = 0, arg = 0, count = 0;
    uint32_t seq = 0;
};
static_assert(sizeof(StageFrame) == 32);

struct StageChunk {
    int32_t ahead = 0;    // token ids for the next Engram request
    int32_t pipeline = 0; // the next command can arrive while these rows are in flight
};
static_assert(sizeof(StageChunk) == 8);

// Cumulative first-stage counters for STAT, and compute time for this result.
// Both halves process the same positions. Count the tokens only at the server.
struct StageStats {
    int64_t experts = 0, cpu = 0, streamed = 0, ram = 0, swaps = 0;
    double engram_ms = 0, elapsed_ms = 0;
};
static_assert(sizeof(StageStats) == 56);

// One device's trunk layers, with profile counts in placement order (fixed first).
struct StageSlots {
    int count, fixed, tail;
    size_t bytes;
    std::vector<uint32_t> hits;
};

struct RecentSlots {
    static int capacity(int slots, int fixed, int requested, int divisor);
    static int victim(const std::vector<int>& resident, const std::vector<int>& fill, const std::vector<int>& land,
                      const std::vector<unsigned>& stamp, unsigned now);
};

// Small, infrequent expert groups can run on the CPU while the cards
// fetch the other weights. Cap both rows per group and total CPU work.
struct StagePrompt {
    int rows, cap, share;     // rows per expert, total rows, percent of misses
    int ahead, helper;        // speculative weight reads on the two cards
    static StagePrompt for_rows(int n, int threads);
};

// Each stage has its own budget. Linux counts pinned file pages in
// MemAvailable, even though the kernel can no longer reclaim them.
struct StageMemory {
    uint64_t pinned = 0;
    uint64_t remaining = UINT64_MAX;

    uint64_t available(uint64_t free, uint64_t pending = 0) const;
    void charge(uint64_t free, uint64_t bytes, bool file_pages = false);
};

struct StageLink {
    static constexpr int cut = 20;
    static constexpr size_t row_floats = 4 * 5120 + 8;
    bool first = false, last = false;
    int slots = 0;    // fixed placement for parity tests, 0 to use the available memory
    int in = -1, out = -1, child = -1;
    uint32_t seq = 0;
    std::atomic<bool> broken{false};
    std::future<bool> writer;
    StageStats stats;

    StageLink() = default;
    StageLink(const StageLink&) = delete;
    StageLink& operator=(const StageLink&) = delete;
    ~StageLink();

    bool paired() const { return first || last; }
    bool owns(int il) const { return first ? il < cut : !last || il >= cut; }
    int begin() const { return last ? cut : 0; }
    int end(int nl) const { return first ? cut : nl; }

    static void rebalance(std::vector<StageSlots>& layers, int radius, int recent, int divisor);
    static int prompt_limit(int n, int capacity);
    static std::vector<int> prompt_sizes(int n, int limit);

    bool open(int chunk, bool cache, std::string& err);
    bool send(const void* buf, size_t size);
    bool receive(void* buf, size_t size);
    bool command(StageOp op, int64_t pos, int n = 0, int arg = 0, int count = 0);
    bool next(StageFrame& frame);
    bool result(int64_t pos, int rows, float* data, const std::function<bool(const StageFrame&)>& help = {},
                bool pipeline = false, const std::function<bool()>& advance = {});
    bool engram(int64_t pos, int layer, const uint32_t* ids, int count, int ticket = 0);
    bool ready(int64_t context, int chunk, int expert_count, int ram_count, int& peer_experts, int& peer_ram);
    void finish();
    void close();
};

}  // namespace strata::ds4

// engine/tests/dsv41/ds4_marks_test.cpp - a tool result interrupted twice, no model or GPU required.
#include "ds4_marks.hpp"

#include <cstdio>

namespace {

using strata::ds4::latest_point;
using strata::ds4::mark_plan;
using strata::ds4::picture_prefix;
using strata::ds4::picture_tail;
using strata::ds4::save_prompt_start;

// Only the positions matter here. The prompt's last token replaces checkpoint 1, then its end replaces 0.
struct Points {
    int64_t pos;
    std::vector<int64_t> at = {-1, -1, -1, 9002, 9028};

    void mark(bool shared) {
        if (!shared) at.push_back(pos);
    }
    void checkpoint(int slot) { at.at(slot) = pos; }
    void finish(int64_t total) {
        pos = total - 1;
        checkpoint(1);
        pos = total;
        checkpoint(0);
    }
    int64_t restore(int64_t common) const {
        const int i = latest_point(at, common, pos);
        return i < 0 ? 0 : at[i];
    }
};

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Picture {
    int64_t start;
    uint64_t hash;
    size_t len;
};

void picture_turn() {
    std::vector<Picture> pics;
    for (int i = 0; i < 59; ++i) pics.push_back({1000 + i * 4000, (uint64_t) i + 1, 960});
    const auto held = pics;
    const int64_t start = 240000, end = start + 1014, common = end - 3;
    Points m{start, {-1, -1, -1}};
    Points plain = m;
    save_prompt_start(plain, start, end, {}, false);
    plain.finish(end);
    check(plain.restore(common) == 0, "the last two checkpoints both fall after the edit");
    const int64_t tail = picture_tail(m.pos, end, 4, pics);
    check(tail == end - 16, "keep a point near the end of a tool result with pictures");
    const auto cuts = mark_plan({tail}, -1, m.pos, end, 4, 16);
    save_prompt_start(m, m.pos, end, cuts, true, true);
    check(m.restore(m.pos) == m.pos, "STOP before the picture turn finishes");
    m.pos = tail;
    m.mark(false);
    m.finish(end);
    for (auto& pic : pics) pic.len = 0;  // the new request has not run the vision tower
    check(m.restore(picture_prefix(common, held, pics)) == tail, "three tokens edited after 59 identical pictures");
    check(m.restore(picture_prefix(tail - 1, held, pics)) == start, "a change before the tail keeps the start");
    const auto last = pics.back();
    ++pics.back().hash;
    check(picture_prefix(common, held, pics) == (size_t) last.start, "same image IDs, different pixels");
    check(m.restore(picture_prefix(common, held, pics)) < last.start, "do not reuse past a changed picture");
    pics.back() = last;
    pics.back().start -= 10;
    check(picture_prefix(common, held, pics) == (size_t) last.start - 10, "same pixels at a different position");
    pics.pop_back();
    check(picture_prefix(common, held, pics) == (size_t) last.start, "removed picture");
    check(picture_prefix(common, pics, held) == (size_t) last.start, "inserted picture");
    check(picture_prefix(last.start + 1, held, held) == (size_t) last.start, "partial picture");
    check(picture_tail(100, 1200, 4, std::vector<Picture>{{300, 1, 890}}) == 1190, "tail moves past the picture");
    check(picture_tail(100, 1200, 4, std::vector<Picture>{{300, 1, 899}}) < 0, "only the final checkpoint fits");
    check(picture_tail(100, 1200, 4, std::vector<Picture>{{300, 1, 901}}) < 0, "picture past the end");
    check(picture_tail(start, end, 1, held) < 0, "a single mark keeps the start");
    check(picture_tail(0, end, 1, held) == tail, "a first read can use its only mark for the tail");
    check(picture_tail(start, end, 0, held) < 0, "no automatic tail when marks are off");
    check(picture_tail(start, end, 4, pics) < 0, "no tail until every span is known");
    check(picture_tail(end - 100, end, 4, held) < 0, "no extra read for a short prompt");
}

}  // namespace

int main() {
    picture_turn();
    // A 1,023-token tool result has no automatic tail point. STOP may arrive before or after its last token.
    Points m{178327};
    save_prompt_start(m, m.pos, 179350, {}, true);
    check(m.restore(178327) == 178327, "STOP during prefill");
    m.finish(179350);
    check(m.restore(179349) == 179349, "the last token still has its checkpoint");
    check(m.restore(179348) == 178327, "edited tool result after STOP during decode");
    check(m.restore(178326) == 9028, "a change before the saved point rules it out");
    check(m.restore(0) == 0, "no common prefix");

    // OpenCode tried to resume and stopped again. Its next prompt agreed through token 179781.
    save_prompt_start(m, m.pos, 179784, {}, true);
    m.finish(179784);
    check(m.restore(179781) == 179350, "second STOP keeps the previous turn");
    check(m.restore(179349) == 178327, "the earlier mark remains available");

    Points other{2000};
    save_prompt_start(other, 0, 100, {}, true);
    save_prompt_start(other, other.pos, other.pos, {}, true);
    check(other.at[1] == -1 && other.at.size() == 5, "no snapshot without a prefix and new tokens");
    save_prompt_start(other, other.pos, 2010, {}, false);
    check(other.at[1] == 2000 && other.at.size() == 5, "ordinary checkpoint when automatic marks are off");
    other.pos = 2010;
    const auto cuts = mark_plan({3018}, -1, other.pos, 3034, 4, 16);
    save_prompt_start(other, other.pos, 3034, cuts, true);
    check(other.at[1] == 2010 && other.at.size() == 5, "a planned tail consumes no extra mark");
    return failures ? 1 : 0;
}

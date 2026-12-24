// engine/tests/dsv41/ds4_marks_test.cpp - a tool result interrupted twice, no model or GPU required.
#include "ds4_marks.hpp"

#include <cstdio>

namespace {

using strata::ds4::latest_point;
using strata::ds4::mark_plan;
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

}  // namespace

int main() {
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

#pragma once

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <vector>

namespace basalt::model::cairn {

// A page also holds exactly one complete sparse-index block. Move runs from
// left to right, once each, so even scattered edits round each key only once.
struct Move {
    int from, to, count;  // cells, half-open
};

struct Plan {
    std::vector<Move> moves;
    std::vector<int32_t> ids;
};

// The raw index tail and the recurrent/convolution states belong to the
// *current end*. Never rewind it. Retain at least one full page at each end.
inline bool plan(std::istream& in, const std::vector<int32_t>& live, Plan& out) {
    const int n = (int) live.size();
    Plan next;
    int pos = 0;
    auto keep = [&](int end) {
        const int to = (int) next.ids.size();
        if (to != pos && end > pos) next.moves.push_back({pos, to, end - pos});
        next.ids.insert(next.ids.end(), live.begin() + pos, live.begin() + end);
    };
    for (;;) {
        int lo, hi;
        if (!(in >> lo >> hi) || lo < 4 || lo < pos || lo >= hi || hi > n - 4 || lo % 4 || hi % 4)
            return false;
        keep(lo);
        pos = hi;
        in >> std::ws;
        if (in.eof()) break;
    }
    keep(n);
    out = std::move(next);
    return true;
}
}  // namespace basalt::model::cairn

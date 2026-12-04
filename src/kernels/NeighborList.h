#pragma once
#include "NonbondedData.h"

namespace cann {
constexpr int PairBlocks = 48;
constexpr float NeighborSkin = 0.20f; // nm

__aicore__ inline void pairImage(float delta[3], __gm__ PairSettings* settings) {
    for (int axis = 2; axis >= 0; --axis) {
        float scaled = delta[axis] / settings->box[axis][axis];
        int image = static_cast<int>(scaled + (scaled >= 0 ? 0.5f : -0.5f));
        for (int j = 0; j <= axis; ++j)
            delta[j] -= image * settings->box[axis][j];
    }
}

// Each row is a sorted set of candidate particle IDs (one bit per particle).
// The full-scan path requires no list storage.
class PairIterator {
public:
    __aicore__ PairIterator(__gm__ unsigned* row, int count)
        : row(row), count(count), nextIndex(0), bits(0) {}

    __aicore__ int next() {
        if (!row) return nextIndex++;
        while (!bits) {
            if (nextIndex >= count) return count;
            bits = row[nextIndex/32];
            nextIndex += 32;
        }
        int index = nextIndex-32+__builtin_ctz(bits);
        bits &= bits-1;
        return index;
    }
private:
    __gm__ unsigned* row;
    int count, nextIndex;
    unsigned bits;
};
}

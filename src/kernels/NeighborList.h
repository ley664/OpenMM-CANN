#pragma once
#include "NonbondedData.h"

namespace cann {
constexpr int PairBlocks = 48;


__aicore__ inline void pairImage(float delta[3], __gm__ PairSettings* settings) {
    for (int axis = 2; axis >= 0; --axis) {
        float scaled = delta[axis] / settings->box[axis][axis];
        int image = static_cast<int>(scaled + (scaled >= 0 ? 0.5f : -0.5f));
        for (int j = 0; j <= axis; ++j)
            delta[j] -= image * settings->box[axis][j];
    }
}

// Hash collisions share a bucket. The exact cell coordinates distinguish them.
__aicore__ inline unsigned cellBucket(const int cell[3], int count) {
    unsigned h = unsigned(cell[0])*73856093u ^ unsigned(cell[1])*19349663u
               ^ unsigned(cell[2])*83492791u;
    return h%unsigned(count);
}

__aicore__ inline int wrapCell(int index, int size) {
    if (!size) return index;
    int wrapped = index%size;
    return wrapped < 0 ? wrapped+size : wrapped;
}

// This encoding is exact for wrapped periodic indices in [0, 255].
__aicore__ inline unsigned packCell(const int cell[3]) {
    return unsigned(cell[0]) | (unsigned(cell[1]) << 8) | (unsigned(cell[2]) << 16);
}

__aicore__ inline void readCell(const NonbondedBuffers& grid, int atom, int cell[3]) {
    if (grid.packedCells) {
        unsigned key = grid.packedCells[atom];
        for (int a=0; a<3; ++a) cell[a] = (key >> (8*a)) & 255u;
    } else {
        for (int a=0; a<3; ++a) cell[a] = grid.atomCells[3ul*atom+a];
    }
}

class PairIterator {
public:
    __aicore__ PairIterator(NonbondedBuffers grid, int atom, int count)
        : grid(grid), atom(atom), count(count) {
        if (grid.packedIds) return; // explicit exceptions are the only scalar traversal
        if (grid.candidateOffsets) {
            cursor=grid.candidateOffsets[atom];
            end=grid.candidateOffsets[atom+1];
            return;
        }
        if (!grid.bucketCount) return;
        readCell(grid,atom,center);
        for (int a=0; a<3; ++a) {
            int cells = grid.settings->periodicCells[a];
            sizes[a] = cells && cells<3 ? cells : 3;
        }
        cellCount = sizes[0]*sizes[1]*sizes[2];
    }

    __aicore__ int next() {
        if (grid.candidateOffsets)
            return cursor<end ? grid.candidateAtoms[cursor++] : count;
        if (!grid.bucketCount) return cursor++;
        for (;;) {
            while (cursor < end) {
                int j = grid.sortedAtoms[cursor++];
                if (grid.packedCells) {
                    if (grid.packedCells[j] == targetKey) return j;
                    continue;
                }
                auto* cell = grid.atomCells+3ul*j;
                if (cell[0]==target[0] && cell[1]==target[1] && cell[2]==target[2])
                    return j;
            }
            if (ordinal == cellCount) return count;
            int code = ordinal++;
            for (int a=0; a<3; ++a) {
                int offset = code%sizes[a]-1;
                code /= sizes[a];
                target[a] = wrapCell(center[a]+offset, grid.settings->periodicCells[a]);
            }
            if (grid.packedCells) targetKey = packCell(target);
            unsigned bucket = cellBucket(target,grid.bucketCount);
            cursor = grid.bucketStart[bucket];
            end = grid.bucketStart[bucket+1];
        }
    }
private:
    NonbondedBuffers grid;
    int atom, count, sizes[3], target[3], center[3];
    unsigned targetKey=0;
    int cursor=0, end=0, ordinal=0, cellCount=0;
};
}

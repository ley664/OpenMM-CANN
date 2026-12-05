#pragma once

#ifndef CANN_GLOBAL
#define CANN_GLOBAL
#endif

namespace cann {
constexpr float NeighborSkin = 0.20f;
struct ParticleParameters { float charge, sigma, epsilon; };
struct PairException { int partner; float chargeProduct, sigma, epsilon; };
struct PairSettings {
    int method; // 0 = no cutoff, 1/2 = reaction field, 4 = PME
    int periodicExceptions;
    float cutoff, switchDistance, reactionK, reactionC, alpha;
    float box[3][3];
    float cellTransform[3][3]; // rows map Cartesian positions to cell coordinates
    int periodicCells[3];      // zero for a nonperiodic axis
};

struct NeighborTile { int index; unsigned mask; };
struct GroupNeighborTile {
    int index;
    unsigned mask[4]; // four consecutive packed centers sharing one target packet
};
struct SkinFrame {
    float scale[3];
    float limit;
};
struct NonbondedBuffers {
    CANN_GLOBAL ParticleParameters* particles;
    CANN_GLOBAL int* row;
    CANN_GLOBAL PairException* exceptions;
    CANN_GLOBAL PairSettings* settings;
    CANN_GLOBAL float* partialEnergy;
    CANN_GLOBAL int* bucketStart; // prefix sums, length bucketCount+1
    CANN_GLOBAL int* bucketCursor;
    CANN_GLOBAL int* sortedAtoms;
    CANN_GLOBAL int* atomCells; // three full-width indices for unrestricted grids
    CANN_GLOBAL unsigned* packedCells; // three exact uint8 coordinates per word
    CANN_GLOBAL int* candidateOffsets;
    CANN_GLOBAL int* candidateAtoms;
    CANN_GLOBAL NeighborTile* tileList;
    CANN_GLOBAL int* groupOffsets;
    CANN_GLOBAL GroupNeighborTile* groupTiles;
    CANN_GLOBAL GroupNeighborTile* outerGroupTiles;
    CANN_GLOBAL int* innerCounts;
    bool refreshInner;
    float innerRadius;
    CANN_GLOBAL int* packedSlot;
    CANN_GLOBAL int* packedIds;
    CANN_GLOBAL float* tileData;
    CANN_GLOBAL float* screenedTable;
    CANN_GLOBAL float* directCoulombTable;
    int directCoulombFirstBin;
    float directCoulombMinSquared;
    int packedCount;
    int bucketCount;
    CANN_GLOBAL unsigned* rebuild;
    CANN_GLOBAL float* reference;
    bool invalidate;
};
}

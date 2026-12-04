#pragma once

namespace cann {
struct ParticleParameters { float charge, sigma, epsilon; };
struct PairException { int partner; float chargeProduct, sigma, epsilon; };
struct PairSettings {
    int method; // 0 = no cutoff, 1/2 = reaction field, 4 = PME
    int periodicExceptions;
    float cutoff, switchDistance, reactionK, reactionC, alpha;
    float box[3][3];
};

struct NonbondedBuffers {
    ParticleParameters* particles;
    int* row;
    PairException* exceptions;
    PairSettings* settings;
    float* partialEnergy;
    unsigned* masks;
    unsigned* rebuild;
    float* reference;
    int maskPitch;
    bool useList, invalidate;
};
}

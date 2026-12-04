#pragma once
namespace cann {
// Complex quantities use two FP32 lanes. Particle and mode dimensions are
// padded so separate vector cores never update the same cache line.
struct EwaldBuffers {
    int paddedParticles, nx, ny, nz, xyPitch;
    float *positionCharge, *box, *phases, *zPhase, *xyPhase;
    float *structure, *coefficients, *weighted, *projected, *partialEnergy;
    void *forward, *backward;
};
}

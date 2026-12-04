#pragma once
#include <cstdint>
#include "../cann/Device.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferencePlatform.h"

namespace cann {
// The reference kernels read positions, velocities, forces and time from this base.
struct Data : OpenMM::ReferencePlatform::PlatformData {
    Device device;
    RigidBuffers geometry;
    void initializeGeometry(const OpenMM::System& system);
    // Langevin's Philox stream is independent of the user-visible simulation step.
    bool usesLangevin = false;
    std::uint32_t randomSeed = 0;
    std::uint64_t randomStep = 0;
    const std::string deviceIndex;

    Data(const OpenMM::System& system, int id)
        : PlatformData(system, 1), device(id, system.getNumParticles()), deviceIndex(std::to_string(id)) {
        initializeGeometry(system);
    }
};

inline Data& data(OpenMM::ContextImpl& context) {
    return *static_cast<Data*>(context.getPlatformData());
}
}

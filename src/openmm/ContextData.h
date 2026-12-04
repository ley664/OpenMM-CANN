#pragma once
#include "../cann/Device.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/reference/ReferencePlatform.h"

namespace cann {
// The reference kernels read positions, velocities, forces and time from this base.
struct Data : OpenMM::ReferencePlatform::PlatformData {
    Device device;
    const std::string deviceIndex;

    Data(const OpenMM::System& system, int id)
        : PlatformData(system, 1), device(id, system.getNumParticles()), deviceIndex(std::to_string(id)) {}
};

inline Data& data(OpenMM::ContextImpl& context) {
    return *static_cast<Data*>(context.getPlatformData());
}
}

#pragma once
#include "ReciprocalPlan.h"
#include <openmm/Vec3.h>

namespace cann {
class EwaldPlan final : public ReciprocalPlan {
public:
    EwaldPlan(Device& device, double alpha, int kx, int ky, int kz);
    void setBox(const OpenMM::Vec3 box[3]) override;
    void execute(ParticleParameters* particles, bool forces, bool energy, bool overlap) override;
    EwaldBuffers buffers{};
private:
    Device& device;
    double alpha;
};
}

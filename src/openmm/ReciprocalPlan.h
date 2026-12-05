#pragma once
#include "../cann/Device.h"
#include <openmm/Vec3.h>

namespace cann {
// OpenMM selects the method once, when it creates the Context.
class ReciprocalPlan {
public:
    virtual ~ReciprocalPlan() = default;
    virtual void setBox(const OpenMM::Vec3 box[3]) = 0;
    virtual void execute(ParticleParameters* particles, bool forces, bool energy, bool overlap) = 0;
};
}

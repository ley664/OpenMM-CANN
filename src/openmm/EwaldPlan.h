#pragma once
#include "../cann/Device.h"
#include <openmm/Vec3.h>

namespace cann {
class EwaldPlan {
public:
    EwaldPlan(Device& device, double alpha, int kx, int ky, int kz);
    void setBox(const OpenMM::Vec3 box[3]);
    EwaldBuffers buffers{};
private:
    Device& device;
    double alpha;
};
}

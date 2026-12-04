#pragma once
#include "../cann/Device.h"
#include "../kernels/PmeData.h"
#include <openmm/Vec3.h>

namespace cann {
class PmePlan {
public:
    PmePlan(Device& device, double alpha, int nx, int ny, int nz);
    void setBox(const OpenMM::Vec3 box[3]);
    MeshBuffers buffers{};
private:
    Device& device;
    const double alpha;
};
}

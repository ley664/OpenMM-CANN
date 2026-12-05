#pragma once
#include "ReciprocalPlan.h"
#include "PmeCompression.h"
#include "../kernels/PmeData.h"
#include <openmm/Vec3.h>

namespace cann {
class PmePlan final : public ReciprocalPlan {
public:
    PmePlan(Device& device, double alpha, int nx, int ny, int nz);
    void setBox(const OpenMM::Vec3 box[3]) override;
    void execute(ParticleParameters* particles, bool forces, bool energy, bool overlap) override;
    void setChargeNorms(double sumAbs,double norm2);
    MeshBuffers buffers{};
private:
    Device& device;
    const double alpha;
    bool useCube=false;
    pme::Pruning pruning=pme::Pruning::Exact;
    pme::Moduli inverseModulus;
    pme::Shape compressedModes{};
    pme::ChargeNorms charges;
    bool chargeBoundsChanged=false;
    bool haveBox=false;
    OpenMM::Vec3 currentBox[3];
    void* savedPlans[3][2][3]{};
};
}

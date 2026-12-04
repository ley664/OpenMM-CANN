#include "ContextData.h"
#include "Kernels.h"
#include <array>

using namespace OpenMM;
namespace cann {
namespace {
class Bond final : public CalcHarmonicBondForceKernel {
    int first, second;
    double length, stiffness;
public:
    using CalcHarmonicBondForceKernel::CalcHarmonicBondForceKernel;
    void initialize(const System&, const HarmonicBondForce& force) override {
        if (force.getNumBonds()!=1 || force.usesPeriodicBoundaryConditions())
            throw OpenMMException("CANN 0.1 requires one nonperiodic bond per force");
        force.getBondParameters(0, first, second, length, stiffness);
    }
    void copyParametersToContext(ContextImpl&, const HarmonicBondForce& force, int, int) override {
        int a, b;
        double r, k;
        force.getBondParameters(0, a, b, r, k);
        if (a!=first || b!=second || force.getNumBonds()!=1)
            throw OpenMMException("CANN: bond topology changed");
        length=r; stiffness=k;
    }
    double execute(ContextImpl& context, bool forces, bool energy) override {
        data(context).device.bond(first, second, length, stiffness, forces, energy);
        return 0;  // The group total stays on device until finishComputation().

    }
};

} // namespace
KernelImpl* makeHarmonicBond(const std::string& name, const Platform& platform) {
    return new Bond(name, platform);
}
} // namespace cann

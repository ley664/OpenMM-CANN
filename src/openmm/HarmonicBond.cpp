#include "ContextData.h"
#include "Kernels.h"
#include <vector>

using namespace OpenMM;

namespace cann {
namespace {
class Bond final : public CalcHarmonicBondForceKernel {
    struct Parameters {
        int first;
        int second;
        double length;
        double stiffness;
    };
    std::vector<Parameters> bonds;

    static Parameters parameters(const HarmonicBondForce& force, int index) {
        Parameters bond;
        force.getBondParameters(index, bond.first, bond.second, bond.length, bond.stiffness);
        return bond;
    }

public:
    using CalcHarmonicBondForceKernel::CalcHarmonicBondForceKernel;

    void initialize(const System&, const HarmonicBondForce& force) override {
        if (force.usesPeriodicBoundaryConditions())
            throw OpenMMException("CANN requires nonperiodic harmonic bonds");
        bonds.resize(force.getNumBonds());
        for (int i = 0; i < force.getNumBonds(); ++i)
            bonds[i] = parameters(force, i);
    }

    void copyParametersToContext(ContextImpl&, const HarmonicBondForce& force,
                                 int firstBond, int lastBond) override {
        if (force.getNumBonds() != static_cast<int>(bonds.size()))
            throw OpenMMException("CANN: bond count changed");
        // Validate the whole update before changing any bond.
        for (int i = firstBond; i <= lastBond; ++i) {
            const auto updated = parameters(force, i);
            if (updated.first != bonds.at(i).first || updated.second != bonds[i].second)
                throw OpenMMException("CANN: bond topology changed");
        }
        for (int i = firstBond; i <= lastBond; ++i)
            bonds[i] = parameters(force, i);
    }

    double execute(ContextImpl& context, bool forces, bool energy) override {
        auto& device = data(context).device;
        for (const auto& bond : bonds)
            device.bond(bond.first, bond.second, bond.length, bond.stiffness, forces, energy);
        return 0; // The group total stays on device until finishComputation().
    }
};

} // namespace

KernelImpl* makeHarmonicBond(const std::string& name, const Platform& platform) {
    return new Bond(name, platform);
}
} // namespace cann

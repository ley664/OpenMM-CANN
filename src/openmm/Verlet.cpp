#include "ContextData.h"
#include "Kernels.h"
#include "../kernels/packets.h"

using namespace OpenMM;
namespace cann {
namespace {
class Verlet final : public IntegrateVerletStepKernel {

public:
    using IntegrateVerletStepKernel::IntegrateVerletStepKernel;
    void initialize(const System&, const VerletIntegrator&) override {}
    void execute(ContextImpl& context, const VerletIntegrator& integrator) override {
        auto& d = data(context);
        d.device.integrate(integrator.getStepSize());
        d.time += integrator.getStepSize();
        ++d.stepCount;
    }
    double computeKineticEnergy(ContextImpl& context, const VerletIntegrator& integrator) override {
        auto& device = data(context).device;
        device.measure(0.5*integrator.getStepSize());
        float energy;
        device.read(offsetof(DimerState, kinetic), &energy, sizeof(energy));
        return energy;
    }
};

} // namespace
KernelImpl* makeVerlet(const std::string& name, const Platform& platform) {
    return new Verlet(name, platform);
}
} // namespace cann

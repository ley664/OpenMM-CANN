#include "ContextData.h"
#include "Kernels.h"
#include <cmath>
#include <random>

using namespace OpenMM;

namespace cann {
namespace {
class LangevinMiddle final : public IntegrateLangevinMiddleStepKernel {
public:
    LangevinMiddle(const std::string& name, const Platform& platform, Data& state)
        : IntegrateLangevinMiddleStepKernel(name, platform), state(state) {}

    void initialize(const System&, const LangevinMiddleIntegrator& integrator) override {
        state.usesLangevin = true;
        state.randomSeed = integrator.getRandomNumberSeed();
        if (state.randomSeed == 0) state.randomSeed = std::random_device{}();
    }

    void execute(ContextImpl& context, const LangevinMiddleIntegrator& integrator) override {
        const double dt = integrator.getStepSize();
        const double frictionStep = integrator.getFriction() * dt;
        const double damping = std::exp(-frictionStep);
        constexpr double gasConstant = 0.00831446261815324; // kJ/mol/K
        const double variance = -std::expm1(-2 * frictionStep) * gasConstant * integrator.getTemperature();
        const bool constrained = state.geometry.clusterCount > 0;
        if (constrained) {
            state.device.motion(state.geometry, Motion::Snapshot);
            state.device.motion(state.geometry, Motion::Kick, 0, dt);
            state.device.motion(state.geometry, Motion::ProjectVelocities, integrator.getConstraintTolerance());
        }
        state.device.langevin(dt, damping, std::sqrt(variance), state.randomSeed, state.randomStep, constrained);
        if (constrained)
            state.device.motion(state.geometry, Motion::ProjectPositions, integrator.getConstraintTolerance(), dt);
        if (state.geometry.siteCount)
            state.device.motion(state.geometry, Motion::Sites);
        ++state.randomStep;
        state.time += dt;
        ++state.stepCount;
    }

    double computeKineticEnergy(ContextImpl& context, const LangevinMiddleIntegrator&) override {
        auto& device = data(context).device;
        device.measure(0);
        float energy;
        device.read(StateLayout::Kinetic, &energy, sizeof(energy));
        return energy;
    }
private:
    Data& state;
};
}

KernelImpl* makeLangevinMiddle(const std::string& name, const Platform& platform, ContextImpl& context) {
    return new LangevinMiddle(name, platform, data(context));
}
}

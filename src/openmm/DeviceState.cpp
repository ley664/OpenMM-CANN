#include "ContextData.h"
#include "Kernels.h"
#include "../kernels/packets.h"
#include "openmm/reference/ReferenceKernelFactory.h"

using namespace OpenMM;

namespace cann {
namespace {
void readVectors(Device& device, StateLayout::Field field, std::vector<Vec3>& result) {
    const auto count = device.layout.particles;
    std::vector<float> values(3 * count);
    device.read(field, values.data(), values.size() * sizeof(float));
    result.resize(count);
    for (std::size_t i = 0; i < count; ++i)
        result[i] = Vec3(values[3*i], values[3*i+1], values[3*i+2]);
}

void writeVectors(Device& device, StateLayout::Field field, const std::vector<Vec3>& input) {
    if (input.size() != device.layout.particles)
        throw OpenMMException("CANN: unexpected number of particle vectors");
    std::vector<float> values(3 * input.size());
    for (std::size_t i = 0; i < input.size(); ++i)
        for (int j = 0; j < 3; ++j)
            values[3*i+j] = input[i][j];
    device.write(field, values.data(), values.size() * sizeof(float));
}

// Reuse OpenMM's clock, step number, box metadata and checkpoint format.
// The authoritative coordinates and velocities live exclusively on device.
class StateIO final : public UpdateStateDataKernel {
public:
    StateIO(const std::string& name, const Platform& platform, ContextImpl& context)
        : UpdateStateDataKernel(name, platform), state(data(context)),
          metadata(static_cast<UpdateStateDataKernel*>(
              ReferenceKernelFactory().createKernelImpl(name, platform, context))) {}

    double getTime(const ContextImpl& c) const override {
        return metadata->getTime(c);
    }

    void setTime(ContextImpl& c, double t) override {
        metadata->setTime(c, t);
    }

    long long getStepCount(const ContextImpl& c) const override {
        return metadata->getStepCount(c);
    }

    void setStepCount(const ContextImpl& c, long long n) override {
        metadata->setStepCount(c, n);
    }

    void getPeriodicBoxVectors(ContextImpl& c, Vec3& a, Vec3& b, Vec3& d) const override {
        metadata->getPeriodicBoxVectors(c, a, b, d);
    }

    void setPeriodicBoxVectors(ContextImpl& c, const Vec3& a, const Vec3& b,
                               const Vec3& d) override {
        metadata->setPeriodicBoxVectors(c, a, b, d);
    }

    void getEnergyParameterDerivatives(ContextImpl& c,
                                       std::map<std::string, double>& out) override {
        metadata->getEnergyParameterDerivatives(c, out);
    }

    void initialize(const System& system) override {
        metadata->initialize(system);
        const auto& layout = state.device.layout;
        std::vector<float> initial(layout.size(), 0.0f);
        for (int i = 0; i < system.getNumParticles(); ++i)
            initial[layout.offset(StateLayout::Mass) + i] = system.getParticleMass(i);
        state.device.write(StateLayout::Potential, initial.data(), initial.size() * sizeof(float));
    }

    void getPositions(ContextImpl&, std::vector<Vec3>& v, bool) override {
        readVectors(state.device, StateLayout::Position, v);
    }

    void setPositions(ContextImpl&, const std::vector<Vec3>& v) override {
        writeVectors(state.device, StateLayout::Position, v);
    }

    void getVelocities(ContextImpl&, std::vector<Vec3>& v) override {
        readVectors(state.device, StateLayout::Velocity, v);
    }

    void setVelocities(ContextImpl&, const std::vector<Vec3>& v) override {
        writeVectors(state.device, StateLayout::Velocity, v);
    }

    void computeShiftedVelocities(ContextImpl&, double shift, std::vector<Vec3>& v) override {
        state.device.measure(shift);
        readVectors(state.device, StateLayout::Shifted, v);
    }

    void getForces(ContextImpl&, std::vector<Vec3>& v) override {
        readVectors(state.device, StateLayout::Force, v);
    }

    void createCheckpoint(ContextImpl& context, std::ostream& stream) override {
        getPositions(context, *state.positions, false);
        getVelocities(context, *state.velocities);
        metadata->createCheckpoint(context, stream);
        if (state.usesLangevin) {
            stream.write(reinterpret_cast<const char*>(&state.randomSeed), sizeof(state.randomSeed));
            stream.write(reinterpret_cast<const char*>(&state.randomStep), sizeof(state.randomStep));
        }
    }

    void loadCheckpoint(ContextImpl& context, std::istream& stream) override {
        metadata->loadCheckpoint(context, stream);
        if (state.usesLangevin) {
            stream.read(reinterpret_cast<char*>(&state.randomSeed), sizeof(state.randomSeed));
            stream.read(reinterpret_cast<char*>(&state.randomStep), sizeof(state.randomStep));
            if (!stream) throw OpenMMException("CANN: incomplete Langevin RNG checkpoint");
        }
        setPositions(context, *state.positions);
        setVelocities(context, *state.velocities);
    }

private:
    Data& state;
    std::unique_ptr<UpdateStateDataKernel> metadata;
};

class Totals final : public CalcForcesAndEnergyKernel {
public:
    using CalcForcesAndEnergyKernel::CalcForcesAndEnergyKernel;

    void initialize(const System&) override {}

    void beginComputation(ContextImpl& c, bool forces, bool energy, int) override {
        data(c).device.clear(forces, energy);
    }

    double finishComputation(ContextImpl& c, bool forces, bool energy, int, bool&) override {
        if (forces && data(c).geometry.siteCount) data(c).device.motion(data(c).geometry, Motion::Spread);
        if (!energy)
            return 0;
        float potential;
        data(c).device.read(StateLayout::Potential, &potential, sizeof(potential));
        return potential;
    }
};
}

KernelImpl* makeDeviceState(const std::string& name, const Platform& platform,
                            ContextImpl& context) {
    if (name == UpdateStateDataKernel::Name())
        return new StateIO(name, platform, context);
    return new Totals(name, platform);
}
}

#include "ContextData.h"
#include "Kernels.h"
#include "../kernels/packets.h"
#include "openmm/reference/ReferenceKernelFactory.h"

using namespace OpenMM;
namespace cann {
namespace {
void readVectors(Device& device, size_t field, std::vector<Vec3>& result) {
    float values[2][3];
    device.read(field, values, sizeof(values));
    result.resize(2);
    for (int i=0; i<2; ++i)
        result[i] = Vec3(values[i][0], values[i][1], values[i][2]);
}
void writeVectors(Device& device, size_t field, const std::vector<Vec3>& input) {
    float values[2][3];
    for (int i=0; i<2; ++i)
        for (int j=0; j<3; ++j)
            values[i][j] = input.at(i)[j];
    device.write(field, values, sizeof(values));
}

// Reuse OpenMM's clock, step number, box metadata and checkpoint format.
// The authoritative coordinates and velocities live exclusively on device.
class StateIO final : public UpdateStateDataKernel {
public:
    StateIO(const std::string& name,const Platform& platform,ContextImpl& context)
        : UpdateStateDataKernel(name,platform), state(data(context)),
          metadata(static_cast<UpdateStateDataKernel*>(ReferenceKernelFactory().createKernelImpl(name,platform,context))) {}
    double getTime(const ContextImpl& c) const override { return metadata->getTime(c); }
    void setTime(ContextImpl& c,double t) override { metadata->setTime(c,t); }
    long long getStepCount(const ContextImpl& c) const override { return metadata->getStepCount(c); }
    void setStepCount(const ContextImpl& c,long long n) override { metadata->setStepCount(c,n); }
    void getPeriodicBoxVectors(ContextImpl& c,Vec3& a,Vec3& b,Vec3& d) const override {
        metadata->getPeriodicBoxVectors(c,a,b,d);
    }
    void setPeriodicBoxVectors(ContextImpl& c,const Vec3& a,const Vec3& b,const Vec3& d) override {
        metadata->setPeriodicBoxVectors(c,a,b,d);
    }
    void getEnergyParameterDerivatives(ContextImpl& c,std::map<std::string,double>& out) override {
        metadata->getEnergyParameterDerivatives(c,out);
    }
    void initialize(const System& system) override {
        metadata->initialize(system);
        DimerState initial{};
        for (int i=0; i<2; ++i) initial.mass[i]=system.getParticleMass(i);
        state.device.write(0,&initial,sizeof(initial));
    }
    void getPositions(ContextImpl&,std::vector<Vec3>& v,bool) override {
        readVectors(state.device,offsetof(DimerState,position),v);
    }
    void setPositions(ContextImpl&,const std::vector<Vec3>& v) override {
        writeVectors(state.device,offsetof(DimerState,position),v);
    }
    void getVelocities(ContextImpl&,std::vector<Vec3>& v) override {
        readVectors(state.device,offsetof(DimerState,velocity),v);
    }
    void setVelocities(ContextImpl&,const std::vector<Vec3>& v) override {
        writeVectors(state.device,offsetof(DimerState,velocity),v);
    }
    void computeShiftedVelocities(ContextImpl&,double shift,std::vector<Vec3>& v) override {
        state.device.measure(shift);
        readVectors(state.device,offsetof(DimerState,shifted),v);
    }
    void getForces(ContextImpl&,std::vector<Vec3>& v) override {
        readVectors(state.device,offsetof(DimerState,force),v);
    }
    void createCheckpoint(ContextImpl& context,std::ostream& stream) override {
        getPositions(context,*state.positions,false);
        getVelocities(context,*state.velocities);
        metadata->createCheckpoint(context,stream);
    }
    void loadCheckpoint(ContextImpl& context,std::istream& stream) override {
        metadata->loadCheckpoint(context,stream);
        setPositions(context,*state.positions);
        setVelocities(context,*state.velocities);
    }
private:
    Data& state;
    std::unique_ptr<UpdateStateDataKernel> metadata;
};

class Totals final : public CalcForcesAndEnergyKernel {
public:
    using CalcForcesAndEnergyKernel::CalcForcesAndEnergyKernel;
    void initialize(const System&) override {}
    void beginComputation(ContextImpl& c,bool forces,bool energy,int) override {
        data(c).device.clear(forces,energy);
    }
    double finishComputation(ContextImpl& c,bool,bool energy,int,bool&) override {
        if (!energy) return 0;
        float potential;
        data(c).device.read(offsetof(DimerState,potential),&potential,sizeof(potential));
        return potential;
    }
};
}
KernelImpl* makeDeviceState(const std::string& name,const Platform& platform,ContextImpl& context) {
    if (name==UpdateStateDataKernel::Name()) return new StateIO(name,platform,context);
    return new Totals(name,platform);
}
}

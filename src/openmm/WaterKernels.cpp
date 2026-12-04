#include "ContextData.h"
#include "Kernels.h"

using namespace OpenMM;
namespace cann {
namespace {
class Constraints final : public ApplyConstraintsKernel {
public:
    using ApplyConstraintsKernel::ApplyConstraintsKernel;
    void initialize(const System&) override {}
    void apply(ContextImpl& c, double tol) override {
        auto& s = data(c);
        if (s.geometry.clusterCount) {
            s.device.motion(s.geometry, Motion::Snapshot);
            s.device.motion(s.geometry, Motion::ProjectPositions,tol);
        }
        if (s.geometry.siteCount) s.device.motion(s.geometry, Motion::Sites);
    }
    void applyToVelocities(ContextImpl& c, double tol) override {
        auto& s = data(c);
        if (s.geometry.clusterCount) s.device.motion(s.geometry, Motion::ProjectVelocities,tol);
    }
};

class Sites final : public VirtualSitesKernel {
public:
    using VirtualSitesKernel::VirtualSitesKernel;
    void initialize(const System&) override {}
    void computePositions(ContextImpl& c) override {
        auto& s = data(c);
        if (s.geometry.siteCount) s.device.motion(s.geometry,Motion::Sites);
    }
};

class CenterOfMass final : public RemoveCMMotionKernel {
public:
    using RemoveCMMotionKernel::RemoveCMMotionKernel;
    void initialize(const System&, const CMMotionRemover& force) override { frequency = force.getFrequency(); }
    void execute(ContextImpl& c) override {
        auto& s = data(c);
        if (s.stepCount % frequency == 0) s.device.motion(s.geometry,Motion::Center);
    }
private:
    int frequency = 1;
};

// OpenMM's rigid-water builder installs an empty angle force: all angles are constrained.
class ConstrainedAngles final : public CalcHarmonicAngleForceKernel {
public:
    using CalcHarmonicAngleForceKernel::CalcHarmonicAngleForceKernel;
    void initialize(const System&,const HarmonicAngleForce& f) override {
        if (f.getNumAngles()) throw OpenMMException("CANN: flexible harmonic angles are unsupported");
    }
    void copyParametersToContext(ContextImpl&,const HarmonicAngleForce& f,int,int) override {
        if (f.getNumAngles()) throw OpenMMException("CANN: angle topology changed");
    }
    double execute(ContextImpl&,bool,bool) override { return 0; }
};
}

KernelImpl* makeWaterKernel(const std::string& name,const Platform& platform,ContextImpl& c) {
    if (name == ApplyConstraintsKernel::Name()) return new Constraints(name,platform);
    if (name == VirtualSitesKernel::Name()) return new Sites(name,platform);
    if (name == RemoveCMMotionKernel::Name()) return new CenterOfMass(name,platform);
    if (name == ApplyMonteCarloBarostatKernel::Name()) return makeBarostat(name,platform);
    if (name == CalcHarmonicAngleForceKernel::Name()) return new ConstrainedAngles(name,platform);
    throw OpenMMException("Unsupported CANN kernel: "+name);
}
}

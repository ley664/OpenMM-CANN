#include "ContextData.h"
#include "Kernels.h"
#include "openmm/reference/ReferenceKernelFactory.h"
#include <charconv>

using namespace OpenMM;
using namespace cann;

namespace {
class Factory final : public KernelFactory {
    KernelImpl* createKernelImpl(std::string name, const Platform& p,
                                 ContextImpl& context) const override {
        if (name == UpdateStateDataKernel::Name() || name == CalcForcesAndEnergyKernel::Name())
            return makeDeviceState(name, p, context);
        if (name == CalcHarmonicBondForceKernel::Name())
            return makeHarmonicBond(name, p);
        if (name == IntegrateVerletStepKernel::Name())
            return makeVerlet(name, p);
        if (name == CalcNonbondedForceKernel::Name())
            return makeNonbonded(name, p, context);
        if (name == IntegrateLangevinMiddleStepKernel::Name())
            return makeLangevinMiddle(name, p, context);
        return makeWaterKernel(name,p,context);
    }
};

class Cann final : public Platform {
public:
    Cann() {
        auto* reference = new ReferenceKernelFactory();
        registerKernelFactory(MinimizeKernel::Name(), reference);
        auto* factory = new Factory();
        for (const auto& name : {ApplyConstraintsKernel::Name(), VirtualSitesKernel::Name(),
                 RemoveCMMotionKernel::Name(), ApplyMonteCarloBarostatKernel::Name(), CalcHarmonicAngleForceKernel::Name()})
            registerKernelFactory(name, factory);
        registerKernelFactory(UpdateStateDataKernel::Name(), factory);
        registerKernelFactory(CalcForcesAndEnergyKernel::Name(), factory);
        registerKernelFactory(CalcHarmonicBondForceKernel::Name(), factory);
        registerKernelFactory(IntegrateVerletStepKernel::Name(), factory);
        registerKernelFactory(CalcNonbondedForceKernel::Name(), factory);
        registerKernelFactory(IntegrateLangevinMiddleStepKernel::Name(), factory);
        platformProperties.push_back("DeviceIndex");
        setPropertyDefaultValue("DeviceIndex", "0");
    }

    const std::string& getName() const override {
        static const std::string name = "CANN";
        return name;
    }

    double getSpeed() const override {
        return 0.0;
    }

    bool supportsDoublePrecision() const override {
        return false;
    }

    void contextCreated(ContextImpl& c,
                        const std::map<std::string, std::string>& properties) const override {
        const auto& s = c.getSystem();
        auto it = properties.find("DeviceIndex");
        auto value = it == properties.end() ? getPropertyDefaultValue("DeviceIndex") : it->second;
        int id = 0;
        auto parsed = std::from_chars(value.data(), value.data() + value.size(), id);
        if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size() || id < 0)
            throw OpenMMException("Invalid CANN DeviceIndex: " + value);
        c.setPlatformData(new Data(s, id));
    }

    void contextDestroyed(ContextImpl& c) const override {
        delete static_cast<Data*>(c.getPlatformData());
    }

    const std::string& getPropertyValue(const Context& c, const std::string& name) const override {
        if (name == "DeviceIndex")
            return static_cast<const Data*>(getContextImpl(c).getPlatformData())->deviceIndex;
        return Platform::getPropertyValue(c, name);
    }
};
}

extern "C" void registerPlatforms() {
    Platform::registerPlatform(new Cann());
}

#pragma once
#include "openmm/kernels.h"

namespace cann {
OpenMM::KernelImpl* makeDeviceState(const std::string&, const OpenMM::Platform&,
                                    OpenMM::ContextImpl&);
OpenMM::KernelImpl* makeHarmonicBond(const std::string& name, const OpenMM::Platform& platform);
OpenMM::KernelImpl* makeVerlet(const std::string& name, const OpenMM::Platform& platform);
OpenMM::KernelImpl* makeNonbonded(const std::string&, const OpenMM::Platform&, OpenMM::ContextImpl&);
OpenMM::KernelImpl* makeLangevinMiddle(const std::string&, const OpenMM::Platform&, OpenMM::ContextImpl&);
OpenMM::KernelImpl* makeBarostat(const std::string&, const OpenMM::Platform&);
OpenMM::KernelImpl* makeWaterKernel(const std::string&, const OpenMM::Platform&, OpenMM::ContextImpl&);
}

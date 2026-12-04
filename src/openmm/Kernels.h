#pragma once
#include "openmm/kernels.h"

namespace cann {
OpenMM::KernelImpl* makeDeviceState(const std::string&, const OpenMM::Platform&,
                                    OpenMM::ContextImpl&);
OpenMM::KernelImpl* makeHarmonicBond(const std::string& name, const OpenMM::Platform& platform);
OpenMM::KernelImpl* makeVerlet(const std::string& name, const OpenMM::Platform& platform);
}

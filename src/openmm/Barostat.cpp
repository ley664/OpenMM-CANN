#include "ContextData.h"
#include "Kernels.h"

using namespace OpenMM;
namespace cann {
namespace {
class Barostat final : public ApplyMonteCarloBarostatKernel {
public:
    using ApplyMonteCarloBarostatKernel::ApplyMonteCarloBarostatKernel;

    void initialize(const System&, const Force&, int n, bool rigid) override {
        components = n;
        rigidMolecules = rigid;
    }

    void saveCoordinates(ContextImpl& c) override {
        prepare(c);
        data(c).device.copyPositions(buffers.saved, true);
    }

    void scaleCoordinates(ContextImpl& c,double x,double y,double z,
                          double xy,double xz,double yz) override {
        data(c).device.scaleCenters(buffers,{float(x),float(y),float(z),float(xy),float(xz),float(yz)});
    }

    void restoreCoordinates(ContextImpl& c) override {
        data(c).device.copyPositions(buffers.saved, false);
    }

    void computeKineticEnergy(ContextImpl& c,std::vector<double>& energy) override {
        prepare(c);
        float result[6];
        data(c).device.molecularKinetic(buffers,components,result);
        energy.assign(result,result+components);
    }

private:
    void prepare(ContextImpl& c) {
        if (buffers.saved) return;
        auto& device = data(c).device;
        const int count = c.getSystem().getNumParticles();
        std::vector<int> row{0}, atoms;
        if (rigidMolecules) {
            for (const auto& molecule : c.getMolecules()) {
                atoms.insert(atoms.end(),molecule.begin(),molecule.end());
                row.push_back(atoms.size());
            }
        } else {
            for (int i = 0; i < count; ++i) {
                atoms.push_back(i);
                row.push_back(i+1);
            }
        }
        buffers.molecules = row.size()-1;
        buffers.row = device.allocate<int>(row.size());
        buffers.atoms = device.allocate<int>(atoms.size());
        device.upload(buffers.row,row.data(),row.size()*sizeof(int));
        device.upload(buffers.atoms,atoms.data(),atoms.size()*sizeof(int));
        buffers.kinetic = device.allocate<float>(6);
        buffers.saved = device.allocate<float>(3ul*count);
    }

    BarostatBuffers buffers{};
    int components = 0;
    bool rigidMolecules = true;
};
}
KernelImpl* makeBarostat(const std::string& name,const Platform& platform) {
    return new Barostat(name, platform);
}
}

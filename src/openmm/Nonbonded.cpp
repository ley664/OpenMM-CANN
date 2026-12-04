#include "ContextData.h"
#include "Kernels.h"
#include "PmePlan.h"
#include "EwaldPlan.h"
#include <openmm/internal/NonbondedForceImpl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace OpenMM;
namespace cann {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double coulomb = 138.935456;

class Nonbonded final : public CalcNonbondedForceKernel {
public:
    Nonbonded(const std::string& name, const Platform& platform, Device& device)
        : CalcNonbondedForceKernel(name, platform), device(device) {}

    void initialize(const System& system, const NonbondedForce& force) override {
        auto method = force.getNonbondedMethod();
        if (method == NonbondedForce::LJPME)
            throw OpenMMException("CANN: LJPME is not supported");
        if (force.getNumParticleParameterOffsets() || force.getNumExceptionParameterOffsets())
            throw OpenMMException("CANN: nonbonded parameter offsets are not implemented");
        // Direct Ewald and PME share the real-space erfc kernel.
        settings.method = method == NonbondedForce::Ewald ? NonbondedForce::PME : method;
        settings.cutoff = force.getCutoffDistance();
        settings.switchDistance = method != NonbondedForce::NoCutoff && force.getUseSwitchingFunction()
                ? force.getSwitchingDistance() : -1;
        settings.periodicExceptions = force.getExceptionsUsePeriodicBoundaryConditions();
        double dielectric = force.getReactionFieldDielectric();
        settings.reactionK = (dielectric-1)/((2*dielectric+1)*std::pow(settings.cutoff,3));
        settings.reactionC = 3*dielectric/((2*dielectric+1)*settings.cutoff);
        particleCount = force.getNumParticles();
        buffers.particles = device.allocate<ParticleParameters>(particleCount);
        buffers.row = device.allocate<int>(particleCount+1);
        buffers.exceptions = device.allocate<PairException>(std::max(1,2*force.getNumExceptions()));
        buffers.partialEnergy = device.allocate<float>(48*16);
        // Keep list storage bounded. The streaming full scan also handles very
        // large systems and NoCutoff without a quadratic allocation.
        if (method != NonbondedForce::NoCutoff && particleCount >= 64 && particleCount <= 16384) {
            buffers.maskPitch = ((particleCount+511)/512)*16;
            buffers.masks = device.allocate<unsigned>(std::size_t(particleCount)*buffers.maskPitch);
            buffers.rebuild = device.allocate<unsigned>(48*16);
            buffers.reference = device.allocate<float>(3ul*particleCount);
        }
        buffers.settings = device.allocate<PairSettings>(1);
        if (method == NonbondedForce::PME) {
            int nx,ny,nz;
            NonbondedForceImpl::calcPMEParameters(system, force, alpha, nx, ny, nz, false);
            settings.alpha = alpha;
            mesh = std::make_unique<PmePlan>(device, alpha, nx, ny, nz);
        }
        if (method == NonbondedForce::Ewald) {
            int kx,ky,kz;
            NonbondedForceImpl::calcEwaldParameters(system,force,alpha,kx,ky,kz);
            settings.alpha=alpha;
            ewald=std::make_unique<EwaldPlan>(device,alpha,kx,ky,kz);
        }
        readParameters(system, force, true);
    }

    double execute(ContextImpl& context, bool forces, bool energy, bool direct, bool reciprocal) override {
        if (!forces && !energy) return 0;
        Vec3 box[3];
        context.getPeriodicBoxVectors(box[0],box[1],box[2]);
        if (!boxInitialized || !std::equal(box, box+3, lastBox.begin())) {
            if (settings.method >= 2) {
                for (int i = 0; i < 3; ++i)
                    if (box[i][i] < 2*settings.cutoff-1e-6)
                        throw OpenMMException("CANN: periodic box shorter than twice the cutoff");
            }
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) settings.box[i][j] = box[i][j];
            buffers.invalidate = true;
            buffers.useList = buffers.masks && (settings.method < 2 ||
                    (box[1][0] == 0 && box[2][0] == 0 && box[2][1] == 0));
            device.upload(buffers.settings, &settings, sizeof(settings));
            if (mesh) mesh->setBox(box);
            if (ewald) ewald->setBox(box);
            std::copy(box,box+3,lastBox.begin());
            boxInitialized = true;
        }
        const double volume = box[0][0]*box[1][1]*box[2][2];
        double correction = 0;
        if (direct) {
            device.directPairs(buffers, forces, energy);
            buffers.invalidate = false;
            if (energy && dispersion != 0) correction += dispersion/volume;
        }
        if (reciprocal && mesh) {
            device.mesh(mesh->buffers, buffers.particles, forces, energy);
            mesh->buffers.refreshInfluence = false;
        }
        if (reciprocal && ewald) device.ewald(ewald->buffers,buffers.particles,forces,energy);
        if (reciprocal && (mesh || ewald)) {
            if (energy) correction -= coulomb*(alpha*chargeSquares/std::sqrt(pi)
                                      + pi*chargeSum*chargeSum/(2*volume*alpha*alpha));
        }
        return correction;
    }

    void copyParametersToContext(ContextImpl& context, const NonbondedForce& force,
                                 int, int, int, int) override {
        readParameters(context.getSystem(),force,false);
    }
    void getPMEParameters(double& a, int& nx, int& ny, int& nz) const override {
        if (!mesh) throw OpenMMException("CANN: PME is not enabled");
        a = alpha; nx = mesh->buffers.dim[0]; ny = mesh->buffers.dim[1]; nz = mesh->buffers.dim[2];
    }
    void getLJPMEParameters(double&, int&, int&, int&) const override {
        throw OpenMMException("CANN: LJPME is not implemented");
    }

private:
    // Store only exceptions in sorted per-particle rows; ordinary pairs use mixing rules on device.
    void readParameters(const System& system, const NonbondedForce& force, bool initial) {
        if (force.getNumParticles() != particleCount ||
            (!initial && force.getNumExceptions() != static_cast<int>(topology.size())))
            throw OpenMMException("CANN: nonbonded topology size changed");
        std::vector<ParticleParameters> particles(particleCount);
        double sum = 0, squares = 0;
        for (int i = 0; i < particleCount; ++i) {
            double q,s,e;
            force.getParticleParameters(i,q,s,e);
            particles[i] = {float(q),float(s),float(e)};
            sum += q;
            squares += q*q;
        }
        std::vector<std::vector<PairException>> rows(particleCount);
        for (int k = 0; k < force.getNumExceptions(); ++k) {
            int i,j;
            double q,s,e;
            force.getExceptionParameters(k,i,j,q,s,e);
            if (i > j) std::swap(i,j);
            auto pair = std::make_pair(i,j);
            if (initial) topology.push_back(pair);
            else if (pair != topology[k]) throw OpenMMException("CANN: exception topology changed");
            rows.at(i).push_back({j,float(q),float(s),float(e)});
            rows.at(j).push_back({i,float(q),float(s),float(e)});
        }
        std::vector<int> row(particleCount+1);
        std::vector<PairException> exceptions;
        for (int i = 0; i < particleCount; ++i) {
            std::sort(rows[i].begin(),rows[i].end(),[](auto a, auto b){return a.partner < b.partner;});
            exceptions.insert(exceptions.end(),rows[i].begin(),rows[i].end());
            row[i+1] = exceptions.size();
        }
        device.upload(buffers.particles, particles.data(), particles.size()*sizeof(ParticleParameters));
        device.upload(buffers.row, row.data(), row.size()*sizeof(int));
        if (!exceptions.empty())
            device.upload(buffers.exceptions, exceptions.data(), exceptions.size()*sizeof(PairException));
        chargeSum = sum;
        chargeSquares = squares;
        dispersion = settings.method >= 2 && force.getUseDispersionCorrection()
                ? NonbondedForceImpl::calcDispersionCorrection(system,force) : 0;
    }

    Device& device;
    NonbondedBuffers buffers{};
    PairSettings settings{};
    std::unique_ptr<PmePlan> mesh;
    std::unique_ptr<EwaldPlan> ewald;
    std::vector<std::pair<int,int>> topology;
    std::array<Vec3,3> lastBox;
    bool boxInitialized = false;
    int particleCount = 0;
    double alpha = 0, chargeSum = 0, chargeSquares = 0, dispersion = 0;
};
}

KernelImpl* makeNonbonded(const std::string& name, const Platform& platform, ContextImpl& context) {
    return new Nonbonded(name,platform,data(context).device);
}
}

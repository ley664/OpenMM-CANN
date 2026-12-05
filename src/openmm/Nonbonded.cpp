#include "ContextData.h"
#include "../cann/CubeNeighbors.h"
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
        if (method != NonbondedForce::NoCutoff) {
            // Each particle occupies exactly one entry, even when many occupy the same cell.
            buffers.bucketCount = std::max(particleCount, 1);
            buffers.bucketStart = device.allocate<int>(size_t(buffers.bucketCount)+1);
            buffers.bucketCursor = device.allocate<int>(buffers.bucketCount);
            buffers.sortedAtoms = device.allocate<int>(particleCount);
            buffers.rebuild = device.allocate<unsigned>(48*16);
            buffers.reference = device.allocate<float>(3ul*particleCount);
        }
        buffers.settings = device.allocate<PairSettings>(1);
        if (method == NonbondedForce::PME) {
            int nx,ny,nz;
            NonbondedForceImpl::calcPMEParameters(system, force, alpha, nx, ny, nz, false);
            settings.alpha = alpha;
            plan = std::make_unique<PmePlan>(device, alpha, nx, ny, nz);
        }
        if (method == NonbondedForce::Ewald) {
            int kx,ky,kz;
            NonbondedForceImpl::calcEwaldParameters(system,force,alpha,kx,ky,kz);
            settings.alpha=alpha;
            plan=std::make_unique<EwaldPlan>(device,alpha,kx,ky,kz);
        }
        if (plan && settings.switchDistance<0) {
            constexpr int bins=2048;
            std::vector<float> table(4*bins);
            auto sample=[&](int j) -> std::array<double,2> {
                if (!j) return {2*alpha/std::sqrt(pi),4*alpha*alpha*alpha/(3*std::sqrt(pi))};
                double r2=double(settings.cutoff)*settings.cutoff*j/bins;
                double r=std::sqrt(r2), g=std::erf(alpha*r)/r;
                return {g,(g-2*alpha/std::sqrt(pi)*std::exp(-alpha*alpha*r2))/r2};
            };
            for(int j=0;j<bins;++j) {
                auto lo=sample(j),hi=sample(j+1);
                for(int k=0;k<2;++k) {
                    table[2*k*bins+j]=lo[k];
                    table[(2*k+1)*bins+j]=hi[k]-lo[k];
                }
            }
            // A charge-only packet can directly interpolate the physical screened
            // potential. Binary exponent bands keep resolution relative to distance.
            makeDirectCoulombTable();
            buffers.screenedTable=device.allocate<float>(table.size());
            device.upload(buffers.screenedTable,table.data(),table.size()*sizeof(float));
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
            configureCells(box);
            device.upload(buffers.settings, &settings, sizeof(settings));
            if (plan) plan->setBox(box);
            std::copy(box,box+3,lastBox.begin());
            boxInitialized = true;
        }
        const double volume = box[0][0]*box[1][1]*box[2][2];
        double correction = 0;
        const bool overlap=direct && reciprocal && plan && particleCount>=8192;
        if(overlap) plan->execute(buffers.particles,forces,energy,true);
        if (direct) {
            device.directPairs(buffers, settings, activity, forces, energy);
            buffers.invalidate = false;
            if (energy && dispersion != 0) correction += dispersion/volume;
        }
        if (reciprocal && plan) {
            if(overlap) device.joinReciprocal(forces,energy);
            else plan->execute(buffers.particles, forces, energy,false);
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
        auto* mesh = dynamic_cast<const PmePlan*>(plan.get());
        if (!mesh) throw OpenMMException("CANN: PME is not enabled");
        a = alpha; nx = mesh->buffers.dim[0]; ny = mesh->buffers.dim[1]; nz = mesh->buffers.dim[2];
    }
    void getLJPMEParameters(double&, int&, int&, int&) const override {
        throw OpenMMException("CANN: LJPME is not implemented");
    }

private:
    void makeDirectCoulombTable() {
        constexpr int bands=16, intervals=128, bins=bands*intervals;
        float cutoffSquared=settings.cutoff*settings.cutoff;
        if (!(cutoffSquared>0) || !std::isfinite(cutoffSquared)) return;
        const int firstExponent=std::ilogb(cutoffSquared)-(bands-1);
        if(firstExponent < -75 || firstExponent > 60) return;
        const float minimum=std::ldexp(1.f,firstExponent);
        std::vector<float> coefficients(7*bins);
        auto valueAndRadialForce=[&](double squared) {
            const double r=std::sqrt(squared);
            const double v=std::erfc(alpha*r)/r;
            const double radial=(v+2*alpha/std::sqrt(pi)*std::exp(-alpha*alpha*squared))/squared;
            return std::array<double,2>{v,radial};
        };
        for (int b=0;b<bins;++b) {
            double width=std::ldexp(1.0,firstExponent+b/intervals)/intervals;
            double left=width*(intervals+b%intervals);
            auto lo=valueAndRadialForce(left),hi=valueAndRadialForce(left+width);
            // Cubic Hermite in squared distance, with t=(r^2-left)/width.
            // F_i = q_i*q_j*(x_i-x_j)*(-2*dV/d(r^2)).
            double d0=-0.5*width*lo[1],d1=-0.5*width*hi[1],dv=hi[0]-lo[0];
            double a2=3*dv-2*d0-d1,a3=d0+d1-2*dv;
            coefficients[b]=lo[1];
            coefficients[bins+b]=-4*a2/width;
            coefficients[2*bins+b]=-6*a3/width;
            coefficients[3*bins+b]=lo[0];
            coefficients[4*bins+b]=d0;
            coefficients[5*bins+b]=a2;
            coefficients[6*bins+b]=a3;
        }
        buffers.directCoulombMinSquared=minimum;
        buffers.directCoulombFirstBin=(firstExponent+127)*intervals;
        buffers.directCoulombTable=device.allocate<float>(coefficients.size());
        device.upload(buffers.directCoulombTable,coefficients.data(),sizeof(float)*coefficients.size());
    }

    // Store only exceptions in sorted per-particle rows; ordinary pairs use mixing rules on device.
    void readParameters(const System& system, const NonbondedForce& force, bool initial) {
        if (force.getNumParticles() != particleCount ||
            (!initial && force.getNumExceptions() != static_cast<int>(topology.size())))
            throw OpenMMException("CANN: nonbonded topology size changed");
        std::vector<ParticleParameters> particles(particleCount);
        std::vector<unsigned char> terms(particleCount);
        double sum = 0, squares = 0, deviceSumAbs=0,deviceSquares=0;
        for (int i = 0; i < particleCount; ++i) {
            double q,s,e;
            force.getParticleParameters(i,q,s,e);
            particles[i] = {float(q),float(s),float(e)};
            terms[i]=(particles[i].charge!=0 ? 1 : 0)|(particles[i].epsilon!=0 ? 2 : 0);
            const double deviceCharge=particles[i].charge;
            deviceSumAbs+=std::abs(deviceCharge);
            deviceSquares+=deviceCharge*deviceCharge;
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

        if(initial) {
            activity.excluded.resize(particleCount);
            for(auto [i,j]:topology) {
                activity.excluded[i].push_back(j);
                activity.excluded[j].push_back(i);
            }
        }
        device.upload(buffers.particles, particles.data(), particles.size()*sizeof(ParticleParameters));
        device.upload(buffers.row, row.data(), row.size()*sizeof(int));
        if (!exceptions.empty())
            device.upload(buffers.exceptions, exceptions.data(), exceptions.size()*sizeof(PairException));
        activity.terms=std::move(terms);
        ++activity.revision;
        if(auto* mesh=dynamic_cast<PmePlan*>(plan.get()))
            mesh->setChargeNorms(deviceSumAbs,std::sqrt(deviceSquares));
        chargeSum = sum;
        chargeSquares = squares;
        dispersion = settings.method >= 2 && force.getUseDispersionCorrection()
                ? NonbondedForceImpl::calcDispersionCorrection(system,force) : 0;
    }

    void configureCells(const Vec3 box[3]) {
        if (!buffers.bucketCount) return;
        const double radius = settings.cutoff + NeighborSkin;
        if (settings.method < 2) {
            selectCellStorage(false);
            for (int a = 0; a < 3; ++a) settings.cellTransform[a][a] = 1/radius;
            return;
        }
        // Face spacing, rather than edge length, keeps the 27-cell search
        // conservative for tilted boxes as well as orthorhombic boxes.
        const double volume = box[0].dot(box[1].cross(box[2]));
        for (int a = 0; a < 3; ++a) {
            Vec3 reciprocal = box[(a+1)%3].cross(box[(a+2)%3])/volume;
            int nb = std::max(1, int(1/(radius*std::sqrt(reciprocal.dot(reciprocal)))));
            settings.periodicCells[a] = nb;
            for (int j = 0; j < 3; ++j)
                settings.cellTransform[a][j] = nb*reciprocal[j];
        }
        selectCellStorage(*std::max_element(settings.periodicCells,settings.periodicCells+3) <= 256);
    }

    // A pressure trial may change the representation. Each allocation is reused
    // for the lifetime of the Context, including when a trial is rolled back.
    void selectCellStorage(bool compact) {
        if (compact && !compactStorage) compactStorage = device.allocate<unsigned>(particleCount);
        if (!compact && !wideStorage) wideStorage = device.allocate<int>(3ul*particleCount);
        buffers.packedCells = compact ? compactStorage : nullptr;
        buffers.atomCells = compact ? nullptr : wideStorage;
    }

    unsigned* compactStorage = nullptr;
    int* wideStorage = nullptr;
    Device& device;
    PairActivity activity;
    NonbondedBuffers buffers{};
    PairSettings settings{};
    std::unique_ptr<ReciprocalPlan> plan;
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

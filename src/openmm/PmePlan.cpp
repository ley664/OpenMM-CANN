#include "PmePlan.h"
#include <openmm/OpenMMException.h>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <string>
#include <limits>
#include <vector>

using OpenMM::Vec3;
namespace cann {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double coulomb = 138.935456;
}

PmePlan::PmePlan(Device& device, double alpha, int nx, int ny, int nz) : device(device), alpha(alpha) {
    int dims[] = {nx, ny, nz};
    std::size_t cells = 1;
    for (int axis = 0; axis < 3; ++axis) {
        int n = dims[axis];
        if (n < 5 || cells > std::numeric_limits<int>::max()/static_cast<std::size_t>(n))
            throw OpenMM::OpenMMException("CANN: invalid fifth-order PME grid dimensions");
        cells *= n;
        buffers.dim[axis] = n;
        std::vector<ComplexValue> roots(n);
        std::vector<double> modulus(n);
        const double weights[] = {1.0/24, 11.0/24, 11.0/24, 1.0/24};
        for (int k = 0; k < n; ++k) {
            double angle = -2*pi*k/n;
            roots[k] = {float(std::cos(angle)), float(std::sin(angle))};
            double real = 0, imag = 0;
            for (int j = 0; j < 4; ++j) {
                real += weights[j]*std::cos(j*angle);
                imag += weights[j]*std::sin(j*angle);
            }
            modulus[k] = real*real + imag*imag;
        }
        std::vector<Frequency> frequencies(n);
        for (int k = 0; k < n; ++k) {
            double value = modulus[k];
            if (value < 1e-7)
                value = (modulus[(k+n-1)%n]+modulus[(k+1)%n])*0.5;
            frequencies[k] = {k >= (n+1)/2 ? k-n : k, static_cast<float>(1/value)};
        }
        for (const auto& f : frequencies) inverseModulus[axis].push_back(f.inverseModulus);
        buffers.frequencies[axis] = device.allocate<Frequency>(n);
        device.upload(buffers.frequencies[axis], frequencies.data(), n*sizeof(Frequency));
        buffers.roots[axis] = device.allocate<ComplexValue>(n);
        device.upload(buffers.roots[axis], roots.data(), n*sizeof(ComplexValue));
    }
    // Bound both the dense transform cost and the per-core unified-buffer use.
    // Larger grids retain the general mixed-radix path.
    const char* requested=std::getenv("OPENMM_CANN_PME_MODE");
    const std::string mode=requested ? requested : "cube-fp32";
    if (mode!="cube-fp32" && mode!="cube-fp16" && mode!="cube-fp16x3" && mode!="vector")
        throw OpenMM::OpenMMException("CANN: unknown OPENMM_CANN_PME_MODE: "+mode);
    // The FP32 path streams its transpose and has no per-axis UB panel limit.
    // On the large water box the Cube transform beats the high-radix fallback.
    const int maxAxis = mode=="cube-fp32" ? 512 : 256;
    const bool boundedGrid=std::max({nx,ny,nz})<=maxAxis;
    if (boundedGrid && mode=="vector") {
        constexpr int width = FourierPanelWidth;
        for (int axis = 0; axis < 3; ++axis) {
            int n = dims[axis];
            int panelSize = n*2*width;
            std::vector<float> panels(((n+width-1)/width)*2*panelSize);
            for (int k = 0; k < n; ++k)
                for (int j = 0; j < n; ++j) {
                    double angle = -2*pi*((k*j)%n)/n;
                    float c = std::cos(angle), s = std::sin(angle);
                    int at = (k/width)*2*panelSize + (j*width+k%width)*2;
                    panels[at] = c;
                    panels[at+1] = s;
                    panels[at+panelSize] = -s;
                    panels[at+panelSize+1] = c;
                }
            buffers.fourierPanels[axis] = device.allocate<float>(panels.size());
            device.upload(buffers.fourierPanels[axis], panels.data(), panels.size()*sizeof(float));
        }
    }
    buffers.grid = device.allocate<ComplexValue>(cells);
    buffers.scratch = device.allocate<ComplexValue>(cells);
    if (boundedGrid && mode!="vector") {
        buffers.cubeTerms=mode=="cube-fp32" ? 0 : (mode=="cube-fp16" ? 1 : 3);
        if (buffers.cubeTerms) {
            buffers.packedRows=device.allocate<unsigned short>(2*cells*buffers.cubeTerms);
            buffers.rowScales=device.allocate<float>(cells/std::min({nx,ny,nz}));
        }
        useCube=true;
    }
    if(const char* setting=std::getenv("OPENMM_CANN_PME_PRUNING")) {
        std::string value(setting);
        if(value=="off") pruning=pme::Pruning::Off;
        else if(value=="bounded") pruning=pme::Pruning::Bounded;
        else if(value!="exact") throw OpenMM::OpenMMException("CANN: unknown PME pruning mode "+value);
    }
    buffers.influence = device.allocate<float>(cells);
    buffers.stencils = device.allocate<ChargeStencil>(device.layout.particles);
    // A strip holds a complete row in z. Bound its unified-buffer footprint
    // and the number of mostly empty particle-list heads on sparse meshes.
    const int strips=(ny+ChargeStripRows-1)/ChargeStripRows;
    if (nz<=1024 && device.layout.particles>=1024 &&
            48ull*nx*strips<=8ull*device.layout.particles)
        buffers.chargeStrips=strips;
    int bins=nx*std::max(1,buffers.chargeStrips);
    // The regular brick plus its positive spline halo fits in one vector core's UB.
    // Bound its HBM allocation for sparse and highly anisotropic meshes.
    const size_t bricks=size_t((nx+15)/16)*((ny+15)/16)*((nz+31)/32);
    const size_t brickValues=bricks*20*20*40;
    if (device.layout.particles>=1024 && std::max({nx,ny,nz})<32768 && brickValues<=4*cells &&
            brickValues<=256ull*1024*1024 && bricks*48<=8*device.layout.particles) {
        buffers.chargeBricks=device.allocate<float>(std::max(brickValues,16*device.layout.particles));
        buffers.chargeStrips=-1;
        bins=static_cast<int>(bricks);
    }
    const size_t headStride=(size_t(bins)+15)/16*16;
    buffers.firstParticle=device.allocate<int>(48*headStride);
    buffers.nextParticle = device.allocate<int>(device.layout.particles);
    buffers.partialEnergy = device.allocate<float>(48*16);
    buffers.geometry = device.allocate<MeshGeometry>(1);
}

void PmePlan::setChargeNorms(double sumAbs,double norm2) {
    charges={sumAbs,norm2};
    chargeBoundsChanged=true;
}

void PmePlan::execute(ParticleParameters* particles, bool forces, bool energy, bool overlap) {
    // updateParametersInContext can change charge norms between box updates.
    if(pruning==pme::Pruning::Bounded && chargeBoundsChanged && haveBox) setBox(currentBox);
    device.mesh(buffers, particles, forces, energy, overlap);
    buffers.refreshInfluence = false;
}

void PmePlan::setBox(const Vec3 box[3]) {
    for(int a=0;a<3;++a) currentBox[a]=box[a];
    haveBox=true;
    chargeBoundsChanged=false;
    if(useCube) {
        // For an orthorhombic box the influence is even in each frequency,
        // including the Nyquist planes. Store only independent Z frequencies.
        buffers.halfSpectrum=buffers.cubeTerms==0 && box[1][0]==0 && box[2][0]==0 && box[2][1]==0;
        pme::Shape n{buffers.dim[0],buffers.dim[1],buffers.dim[2]};
        auto shape=n;
        int storage=0;
        if(buffers.halfSpectrum) {
            auto max=pme::maximumModes(n);
            auto needed=pme::keepModes(n,{box[0][0],box[1][1],box[2][2]},inverseModulus,alpha,charges,pruning);
            // Reserve two bins at the first box to avoid rebuilding matrices on
            // ordinary pressure trials. Cache at most three shapes per Context.
            if(!savedPlans[2][0][0])
                for(int a=0;a<3;++a) compressedModes[a]=std::min(max[a],needed[a]+2);
            bool fits=true;
            for(int a=0;a<3;++a) fits &= needed[a]<=compressedModes[a];
            bool useCompressed=fits && compressedModes!=max;
            shape=pme::spectralShape(n,useCompressed ? compressedModes : max);
            storage=useCompressed ? 2 : 1;
        }
        std::copy(shape.begin(),shape.end(),buffers.spectral);
        auto& saved=savedPlans[storage];
        if(!saved[0][0]) {
            device.prepareCube(buffers,buffers.dim[0]*buffers.dim[1]*buffers.dim[2]);
            for(int i=0;i<2;++i) std::copy_n(buffers.cubePlans[i],3,saved[i]);
        } else {
            for(int i=0;i<2;++i) std::copy_n(saved[i],3,buffers.cubePlans[i]);
        }
    }
    const double volume = box[0].dot(box[1].cross(box[2]));
    Vec3 reciprocal[] = {box[1].cross(box[2])/volume, box[2].cross(box[0])/volume,
                         box[0].cross(box[1])/volume};
    MeshGeometry geometry{};
    for (int axis = 0; axis < 3; ++axis) {
        geometry.dim[axis] = buffers.dim[axis];
        for (int j = 0; j < 3; ++j) geometry.inverse[axis][j] = reciprocal[axis][j];
    }
    geometry.exponentScale = pi*pi/(alpha*alpha);
    geometry.energyScale = coulomb/(pi*volume);
    device.upload(buffers.geometry, &geometry, sizeof(geometry));
    buffers.refreshInfluence = true;
}
}

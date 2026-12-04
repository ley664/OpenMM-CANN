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
    const bool boundedGrid=std::max({nx,ny,nz})<=256;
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
        device.prepareCube(buffers,static_cast<int>(cells));
    }
    buffers.influence = device.allocate<float>(cells);
    buffers.stencils = device.allocate<ChargeStencil>(device.layout.particles);
    buffers.firstParticle = device.allocate<int>(nx);
    buffers.nextParticle = device.allocate<int>(device.layout.particles);
    buffers.partialEnergy = device.allocate<float>(48*16);
    buffers.geometry = device.allocate<MeshGeometry>(1);
}

void PmePlan::setBox(const Vec3 box[3]) {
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

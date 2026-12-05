#include "EwaldPlan.h"
#include <openmm/OpenMMException.h>
#include <cmath>
#include <limits>
#include <vector>

namespace cann {
EwaldPlan::EwaldPlan(Device& device, double alpha, int kx, int ky, int kz)
    : device(device), alpha(alpha) {
    // OpenMM Reference sums -kmax+1 ... kmax-1. Use conjugate symmetry in Z.
    auto& b = buffers;
    const int limit = std::numeric_limits<int>::max();
    if (kx<1 || ky<1 || kz<1 || kx>limit/2 || ky>limit/2 || device.layout.particles>limit-15)
        throw OpenMM::OpenMMException("CANN: unsupported direct Ewald dimensions");
    b.nx = 2*kx-1;
    b.ny = 2*ky-1;
    b.nz = kz;
    size_t xy = size_t(b.nx)*b.ny;
    if (xy > limit-15) throw OpenMM::OpenMMException("CANN: direct Ewald mode plane is too large");
    b.xyPitch = ((xy+1)/2+15)/16*16;
    b.paddedParticles = (device.layout.particles+15)/16*16;
    size_t n=b.paddedParticles, pitch=b.xyPitch, z=b.nz;
    if (12*z*pitch>limit || 4*n*pitch>limit || 6*n*z>limit || n*(size_t(b.nx)+b.ny+z)>limit/2)
        throw OpenMM::OpenMMException("CANN: direct Ewald matrices exceed the device index range");

    b.positionCharge=device.allocate<float>(4*n);
    b.box=device.allocate<float>(3);
    b.phases=device.allocate<float>(2*n*(b.nx+b.ny+z));
    b.zPhase=device.allocate<float>(2*z*n);
    b.xyPhase=device.allocate<float>(2*n*pitch);
    b.structure=device.allocate<float>(4*z*pitch);
    b.coefficients=device.allocate<float>(4*z*pitch);
    b.weighted=device.allocate<float>(12*z*pitch);
    b.projected=device.allocate<float>(6*z*n);
    b.partialEnergy=device.allocate<float>(48*16);
    device.prepareEwald(b);
}

void EwaldPlan::execute(ParticleParameters* particles, bool forces, bool energy, bool overlap) {
    device.ewald(buffers, particles, forces, energy, overlap);
}

void EwaldPlan::setBox(const OpenMM::Vec3 box[3]) {
    if (box[1][0]!=0 || box[2][0]!=0 || box[2][1]!=0)
        throw OpenMM::OpenMMException("CANN: direct Ewald requires an orthorhombic periodic box");
    const double pi=3.14159265358979323846;
    const double volume=box[0][0]*box[1][1]*box[2][2];
    float lengths[]={float(box[0][0]),float(box[1][1]),float(box[2][2])};
    auto& b=buffers;
    std::vector<float> coefficients(4ul*b.nz*b.xyPitch,0);
    for (int z=0;z<b.nz;++z)
        for (int x=0;x<b.nx;++x)
            for (int y=0;y<b.ny;++y) {
                double kx=2*pi*(x-b.nx/2)/box[0][0], ky=2*pi*(y-b.ny/2)/box[1][1], kz=2*pi*z/box[2][2];
                double k2=kx*kx+ky*ky+kz*kz;
                if (k2==0) continue;
                int mode=x*b.ny+y-b.nx*b.ny/2;
                if (mode<0) continue;
                float* row=&coefficients[4ul*(z*b.xyPitch+mode)];
                row[0]=(mode==0 ? 1 : 2)*(z==0 ? 1 : 2)*4*pi*138.935456/volume*std::exp(-k2/(4*alpha*alpha))/k2;
                row[1]=kx; row[2]=ky; row[3]=kz;
            }
    device.upload(b.box,lengths,sizeof(lengths));
    device.upload(b.coefficients,coefficients.data(),coefficients.size()*sizeof(float));
}
}

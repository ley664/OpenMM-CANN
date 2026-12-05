#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace cann::pme {
using Shape=std::array<int,3>;
using Lengths=std::array<double,3>;
using Moduli=std::array<std::vector<float>,3>;
enum class Pruning { Off, Exact, Bounded };

struct ChargeNorms {
    double sumAbs=0;
    double norm2=0;
};

// These are absolute bounds on the *extra truncation* of the existing
// fifth-order mesh Hamiltonian, over all particles simultaneously.
constexpr double energyBudget=1e-3; // kJ/mol
constexpr double forceBudget=1e-3;  // Frobenius norm, kJ/(mol nm)

inline Shape maximumModes(Shape n) {return {n[0]/2,n[1]/2,n[2]/2};}
inline Shape spectralShape(Shape n,Shape k) {
    return {std::min(n[0],2*k[0]+1),std::min(n[1],2*k[1]+1),k[2]+1};
}

inline Shape exactModes(Shape n,Lengths length,double alpha) {
    // Reproduce the FP32 device geometry conservatively. Even one axis above
    // the old exp(-87) cutoff suffices for the old influence to be exactly zero.
    constexpr double pi=3.14159265358979323846;
    const float scale=float(pi*pi/(alpha*alpha));
    Shape excludedAfter=maximumModes(n);
    for(int a=0;a<3;++a) {
        const float reciprocal=float(1./length[a]);
        for(int k=1;k<=n[a]/2;++k) {
            float w=k*reciprocal;
            if(w*w*scale>=87.001f) {excludedAfter[a]=k-1;break;}
        }
    }
    return excludedAfter;
}

struct TailEstimate {
    std::array<std::vector<double>,3> axis;
    double energyFactor,forceFactor;
    std::array<double,2> bound(Shape k) const {
        double omitted=0;
        for(int a=0;a<3;++a) omitted+=axis[a][k[a]];
        return {energyFactor*omitted,forceFactor*omitted};
    }
};

inline TailEstimate estimate(Shape n, Lengths length, const Moduli& inverseModulus,
                             double alpha, ChargeNorms charges) {
    constexpr double pi=3.14159265358979323846;
    constexpr double coulomb=138.935456;
    std::array<double,3> sums{};
    double derivativeNorm2=0;
    TailEstimate result;
    for(int a=0;a<3;++a) {
        auto& tail=result.axis[a];tail.resize(n[a]/2+1);
        const double inverse=static_cast<float>(1./length[a]);
        const double scale=static_cast<float>(pi*pi/(alpha*alpha));
        derivativeNorm2+=std::pow(n[a]*inverse,2);
        for(int i=0;i<n[a];++i) {
            int m=i>=(n[a]+1)/2 ? i-n[a] : i;
            double s=std::pow(m*inverse,2);
            // Relax the exponent by 2 ppm and enlarge each coefficient. The
            // single-precision influence uses a polynomial and rounded products.
            double weight=1.001*inverseModulus[a][i]*std::exp(-scale*s*(1.-2e-6));
            sums[a]+=weight;
            if(m!=0) tail[std::abs(m)]+=weight/s;
        }
        double suffix=0;
        for(int k=n[a]/2;k>=0;--k) {
            double value=tail[k];
            tail[k]=suffix;
            suffix+=value;
        }
    }
    double g=coulomb/(pi*length[0]*length[1]*length[2]);
    for(int a=0;a<3;++a)
        for(double& v:result.axis[a]) v*=1.01*g*sums[(a+1)%3]*sums[(a+2)%3];
    result.energyFactor=.5*charges.sumAbs*charges.sumAbs;
    result.forceFactor=2*charges.sumAbs*charges.norm2*std::sqrt(derivativeNorm2);
    return result;
}

inline Shape keepModes(Shape n, Lengths length, const Moduli& inverseModulus,
                       double alpha, ChargeNorms charges, Pruning mode) {
    if(mode==Pruning::Off) return maximumModes(n);
    Shape k=exactModes(n,length,alpha);
    if(mode!=Pruning::Bounded || !std::isfinite(charges.sumAbs) || !std::isfinite(charges.norm2)) return k;
    const auto error=estimate(n,length,inverseModulus,alpha,charges);
    for(int a=0;a<3;++a) {
        // Equal absolute error budgets per omitted-axis slab. Their sum also
        // bounds the union. A mathematically zeroed FP32 tail needs no budget.
        while(k[a]>0) {
            double slab=error.axis[a][k[a]-1];
            if(error.energyFactor*slab>energyBudget/3 || error.forceFactor*slab>forceBudget/3) break;
            --k[a];
        }
    }
    return k;
}
}

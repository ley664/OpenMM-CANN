#pragma once
namespace cann {
struct ComplexValue { float real, imag; };
struct ChargeStencil {
    int cell[3];
    float w[3][5], dw[3][5];
};
struct Frequency { int index; float inverseModulus; };
struct MeshGeometry {
    float exponentScale, energyScale;
    int dim[3];
    float inverse[3][3]; // Rows transform Cartesian positions to fractional coordinates.
};
constexpr int FourierPanelWidth = 16;
struct MeshBuffers {
    void* cubePlans[2][3];
    int cubeTerms;
    void* packedRows;
    float* rowScales;
    float* fourierPanels[3];
    MeshGeometry* geometry;
    ComplexValue* grid;
    ComplexValue* scratch;
    ComplexValue* roots[3];
    float* influence;
    Frequency* frequencies[3];
    bool refreshInfluence;
    ChargeStencil* stencils;
    int* firstParticle;
    int* nextParticle;
    float* partialEnergy;
    int dim[3];
};
}

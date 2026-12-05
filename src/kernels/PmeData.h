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
constexpr int ChargeStripRows = 16;
struct MeshBuffers {
    void* cubePlans[2][3];
    int cubeTerms;
    bool halfSpectrum;
    int spectral[3]; // packed frequency counts for each spatial axis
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
    float* chargeBricks; // source-owned 16x16x32 tiles plus spline halo
    int chargeStrips; // y strips per x plane, zero selects the unrestricted grid path
    int* firstParticle;
    int* nextParticle;
    float* partialEnergy;
    int dim[3];
};
}

#pragma once
namespace cann {
struct BarostatBuffers {
    int* row;
    int* atoms;
    float* saved;
    float* kinetic;
    int molecules;
};
struct Deformation { float x, y, z, xy, xz, yz; };
}

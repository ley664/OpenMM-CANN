#pragma once
// One allocation per OpenMM Context. All values use OpenMM native units.
struct DimerState {
    float position[2][3], velocity[2][3], force[2][3], shifted[2][3];
    float mass[2], potential, kinetic;
};

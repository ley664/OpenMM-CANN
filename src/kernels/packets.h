#pragma once
#include <cstddef>

// One contiguous NPU allocation. Offsets are measured in floats.
struct StateLayout {
    enum Field { Potential, Kinetic, Mass, Position, Velocity, Force, Shifted };
    std::size_t particles;

    std::size_t offset(Field field) const {
        const std::size_t vectorStride = (3*particles + 15)/16*16;
        const std::size_t position = 16 + (particles + 15)/16*16;
        switch (field) {
            case Potential: return 0;
            case Kinetic:   return 1;
            case Mass:      return 16;
            case Position:  return position;
            case Velocity:  return position + vectorStride;
            case Force:     return position + 2*vectorStride;
            case Shifted:   return position + 3*vectorStride;
        }
        return 0;
    }

    std::size_t size() const { return offset(Shifted) + 3*particles; }
};

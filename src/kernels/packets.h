#pragma once
#include <cstddef>

// One contiguous NPU allocation. Offsets are measured in floats.
struct StateLayout {
    enum Field { Potential, Kinetic, Mass, Position, Velocity, Force, Shifted };
    std::size_t particles;

    std::size_t offset(Field field) const {
        switch (field) {
            case Potential: return 0;
            case Kinetic:   return 1;
            case Mass:      return 2;
            case Position:  return 2 + particles;
            case Velocity:  return 2 + 4 * particles;
            case Force:     return 2 + 7 * particles;
            case Shifted:   return 2 + 10 * particles;
        }
        return size();
    }

    std::size_t size() const { return 2 + 13 * particles; }
};

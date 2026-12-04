#pragma once
#include "../kernels/packets.h"
#include <cstddef>
#include <memory>

namespace cann {
class Device {
public:
    Device(int id, int particleCount);
    const StateLayout layout;
    ~Device();
    // Explicit state I/O. The integration loop only enqueues device kernels.
    void read(StateLayout::Field field, void* to, std::size_t bytes);
    void write(StateLayout::Field field, const void* from, std::size_t bytes);
    void clear(bool forces, bool energy);
    void bond(int first, int second, float length, float k, bool forces, bool energy);
    void integrate(float dt);
    void measure(float shift);

private:
    struct Resources;
    std::unique_ptr<Resources> resources;
};
}

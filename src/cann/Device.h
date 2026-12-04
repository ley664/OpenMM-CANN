#pragma once
#include <cstddef>
#include <memory>

namespace cann {
class Device {
public:
    explicit Device(int id);
    ~Device();
    // Explicit state I/O. The integration loop only enqueues device kernels.
    void read(std::size_t offset, void* to, std::size_t bytes);
    void write(std::size_t offset, const void* from, std::size_t bytes);
    void clear(bool forces, bool energy);
    void bond(int first, int second, float length, float k, bool forces, bool energy);
    void integrate(float dt);
    void measure(float shift);
private:
    struct Resources;
    std::unique_ptr<Resources> resources;
};
}

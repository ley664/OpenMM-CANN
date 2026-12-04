#include "Device.h"
#include "../kernels/packets.h"
#include <acl/acl.h>
#include <stdexcept>
#include <string>

extern "C" void launchClear(float*, int, aclrtStream, int, int);
extern "C" void launchBond(float*, int, aclrtStream, int, int, float, float, int, int);
extern "C" void launchVerlet(float*, int, aclrtStream, float);
extern "C" void launchMeasure(float*, int, aclrtStream, float);

namespace cann {
namespace {
void check(aclError status, const char* action) {
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string("CANN: ") + action + " failed (" +
                                 std::to_string(status) + ")");
}

// Preserve the caller's thread-local CANN context during OpenMM operations.
struct CurrentContext {
    aclrtContext previous = nullptr;

    CurrentContext() {
        aclrtGetCurrentContext(&previous);
    }

    explicit CurrentContext(aclrtContext next) : CurrentContext() {
        check(aclrtSetCurrentContext(next), "select context");
    }

    CurrentContext(const CurrentContext&) = delete;

    ~CurrentContext() {
        aclrtSetCurrentContext(previous);
    }
};

} // namespace

struct Device::Resources {
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    void* buffer = nullptr;

    Resources(int id, const StateLayout& layout) {
        auto status = aclInit(nullptr);
        if (status != ACL_ERROR_REPEAT_INITIALIZE)
            check(status, "aclInit");
        CurrentContext restore;
        try {
            check(aclrtCreateContext(&context, id), "create context");
            check(aclrtCreateStream(&stream), "create stream");
            check(aclrtMalloc(&buffer, layout.size() * sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "allocate");
        } catch (...) {
            release();
            throw;
        }
    }

    void release() {
        if (!context)
            return;
        aclrtSetCurrentContext(context);
        if (stream)
            aclrtSynchronizeStream(stream);
        if (buffer)
            aclrtFree(buffer);
        if (stream)
            aclrtDestroyStream(stream);
        aclrtDestroyContext(context);
    }

    ~Resources() {
        CurrentContext restore;
        release();
    }

    float* state() const {
        return static_cast<float*>(buffer);
    }

    CurrentContext activate() {
        return CurrentContext(context);
    }
};

Device::Device(int id, int particleCount)
    : layout{static_cast<std::size_t>(particleCount)}, resources(std::make_unique<Resources>(id, layout)) {}

Device::~Device() = default;

void Device::read(StateLayout::Field field, void* to, size_t bytes) {
    auto guard = resources->activate();
    check(aclrtSynchronizeStream(resources->stream), "complete device work before read");
    check(aclrtMemcpy(to, bytes, resources->state() + layout.offset(field), bytes,
                      ACL_MEMCPY_DEVICE_TO_HOST),
          "read requested state");
}

void Device::write(StateLayout::Field field, const void* from, size_t bytes) {
    auto guard = resources->activate();
    check(aclrtSynchronizeStream(resources->stream), "complete device work before write");
    check(aclrtMemcpy(resources->state() + layout.offset(field), bytes, from, bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE),
          "set state");
}

void Device::clear(bool forces, bool energy) {
    auto guard = resources->activate();
    launchClear(resources->state(), static_cast<int>(layout.particles), resources->stream, forces, energy);
}

void Device::bond(int first, int second, float length, float k, bool forces, bool energy) {
    auto guard = resources->activate();
    launchBond(resources->state(), static_cast<int>(layout.particles), resources->stream, first, second, length, k, forces, energy);
}

void Device::integrate(float dt) {
    auto guard = resources->activate();
    launchVerlet(resources->state(), static_cast<int>(layout.particles), resources->stream, dt);
}

void Device::measure(float shift) {
    auto guard = resources->activate();
    launchMeasure(resources->state(), static_cast<int>(layout.particles), resources->stream, shift);
}
}

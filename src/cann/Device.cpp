#include "Device.h"
#include "../kernels/packets.h"
#include <acl/acl.h>
#include <stdexcept>
#include <string>

extern "C" void launchClear(DimerState*, aclrtStream, int, int);
extern "C" void launchBond(DimerState*, aclrtStream, int, int, float, float, int, int);
extern "C" void launchVerlet(DimerState*, aclrtStream, float);
extern "C" void launchMeasure(DimerState*, aclrtStream, float);
namespace cann {
namespace {
void check(aclError status, const char* action) {
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string("CANN: ")+action+" failed ("+std::to_string(status)+")");
}

// Preserve the caller's thread-local CANN context during OpenMM operations.
struct CurrentContext {
    aclrtContext previous = nullptr;
    CurrentContext() { aclrtGetCurrentContext(&previous); }
    explicit CurrentContext(aclrtContext next) : CurrentContext() { check(aclrtSetCurrentContext(next), "select context"); }
    CurrentContext(const CurrentContext&) = delete;
    ~CurrentContext() { aclrtSetCurrentContext(previous); }
};

} // namespace

struct Device::Resources {
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    void* buffer = nullptr;
    explicit Resources(int id) {
        auto status = aclInit(nullptr);
        if (status != ACL_ERROR_REPEAT_INITIALIZE) check(status, "aclInit");
        CurrentContext restore;
        try {
            check(aclrtCreateContext(&context, id), "create context");
            check(aclrtCreateStream(&stream), "create stream");
            check(aclrtMalloc(&buffer, sizeof(DimerState), ACL_MEM_MALLOC_NORMAL_ONLY), "allocate");
        } catch (...) { release(); throw; }
    }
    void release() {
        if (!context) return;
        aclrtSetCurrentContext(context);
        if (stream) aclrtSynchronizeStream(stream);
        if (buffer) aclrtFree(buffer);
        if (stream) aclrtDestroyStream(stream);
        aclrtDestroyContext(context);
    }
    ~Resources() { CurrentContext restore; release(); }
    DimerState* state() const { return static_cast<DimerState*>(buffer); }
    CurrentContext activate() {
        return CurrentContext(context);
    }
};
Device::Device(int id) : resources(std::make_unique<Resources>(id)) {}
Device::~Device() = default;
void Device::read(size_t offset, void* to, size_t bytes) {
    auto guard = resources->activate();
    check(aclrtSynchronizeStream(resources->stream), "complete device work before read");
    check(aclrtMemcpy(to, bytes, static_cast<char*>(resources->buffer)+offset, bytes,
                      ACL_MEMCPY_DEVICE_TO_HOST), "read requested state");
}
void Device::write(size_t offset, const void* from, size_t bytes) {
    auto guard = resources->activate();
    check(aclrtSynchronizeStream(resources->stream), "complete device work before write");
    check(aclrtMemcpy(static_cast<char*>(resources->buffer)+offset, bytes, from, bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE), "set state");
}
void Device::clear(bool forces, bool energy) {
    auto guard = resources->activate();
    launchClear(resources->state(),resources->stream,forces,energy);
}
void Device::bond(int first, int second, float length, float k, bool forces, bool energy) {
    auto guard = resources->activate();
    launchBond(resources->state(),resources->stream,first,second,length,k,forces,energy);
}
void Device::integrate(float dt) {
    auto guard = resources->activate();
    launchVerlet(resources->state(),resources->stream,dt);
}
void Device::measure(float shift) {
    auto guard = resources->activate();
    launchMeasure(resources->state(),resources->stream,shift);
}
}

#include "Device.h"
#include "CubeDft.h"
#include "../kernels/packets.h"
#include <acl/acl.h>
#include <stdexcept>
#include <string>
#include <vector>
using cann::NonbondedBuffers;
using cann::MeshBuffers;
using cann::ParticleParameters;

extern "C" void launchClear(float*, int, aclrtStream, int, int);
extern "C" void launchBond(float*, int, aclrtStream, int, int, float, float, int, int);
extern "C" void launchVerlet(float*, int, aclrtStream, float);
extern "C" void launchMeasure(float*, int, aclrtStream, float);

extern "C" void launchLangevin(float*, int, aclrtStream, float, float, float, unsigned, unsigned, unsigned, int);
extern "C" void launchDirectPairs(float*, int, aclrtStream, NonbondedBuffers, int, int);
extern "C" void launchMesh(float*, int, aclrtStream, MeshBuffers, ParticleParameters*, int, int);

extern "C" void launchScaleCenters(float*,int,aclrtStream,cann::BarostatBuffers,cann::Deformation);
extern "C" void launchMolecularKinetic(float*,int,aclrtStream,cann::BarostatBuffers,int);
extern "C" void launchMotion(float*, int, aclrtStream, cann::RigidBuffers, cann::Motion,float,float);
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
    std::vector<void*> auxiliary;
    std::vector<std::unique_ptr<CubeProduct>> ewaldProducts;
    std::vector<std::unique_ptr<CubeDft>> cubePlans;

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
        cubePlans.clear();
        ewaldProducts.clear();
        for (void* ptr : auxiliary) aclrtFree(ptr);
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

void* Device::allocateBytes(std::size_t bytes) {
    auto guard = resources->activate();
    resources->auxiliary.push_back(nullptr);
    check(aclrtMalloc(&resources->auxiliary.back(), bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate workspace");
    return resources->auxiliary.back();
}

void Device::upload(void* destination, const void* source, std::size_t bytes) {
    auto guard = resources->activate();
    check(aclrtSynchronizeStream(resources->stream), "wait before parameter upload");
    check(aclrtMemcpy(destination, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload parameters");
}

void Device::langevin(float dt, float damping, float thermal, unsigned seed, unsigned long long step, bool kickedAlready) {
    auto guard = resources->activate();
    launchLangevin(resources->state(), layout.particles, resources->stream, dt, damping, thermal,
                   seed, static_cast<unsigned>(step), static_cast<unsigned>(step >> 32), kickedAlready);
}

void Device::directPairs(NonbondedBuffers params, bool forces, bool energy) {
    auto guard = resources->activate();
    launchDirectPairs(resources->state(), layout.particles, resources->stream, params, forces, energy);
}

void Device::prepareEwald(EwaldBuffers& b) {
    auto guard=resources->activate();
    int n=b.paddedParticles, pitch=b.xyPitch;
    size_t bytes=4ul*n*pitch*sizeof(float);
    check(aclrtMemset(b.xyPhase,bytes,0,bytes),"clear Ewald padding");
    auto forward=std::make_unique<CubeProduct>(*this,b.nz,2*n,2*pitch,b.zPhase,b.xyPhase,b.structure,ACL_FLOAT);
    auto backward=std::make_unique<CubeProduct>(*this,3*b.nz,2*pitch,2*n,b.weighted,b.xyPhase,b.projected,ACL_FLOAT,true);
    b.forward=forward.get(); b.backward=backward.get();
    resources->ewaldProducts.push_back(std::move(forward));
    resources->ewaldProducts.push_back(std::move(backward));
}

extern "C" void launchEwald(float*, int, EwaldBuffers, ParticleParameters*, bool, bool, aclrtStream);
extern "C" void multiplyEwald(void* product, aclrtStream stream) {
    static_cast<CubeProduct*>(product)->execute(stream);
}
void Device::ewald(EwaldBuffers b, ParticleParameters* particles, bool forces, bool energy) {
    auto guard=resources->activate();
    launchEwald(resources->state(),layout.particles,b,particles,forces,energy,resources->stream);
}
void Device::prepareCube(MeshBuffers& mesh, int cells) {
    auto guard = resources->activate();
    void* input = mesh.cubeTerms ? mesh.packedRows : mesh.grid;
    for (int dir=0; dir<2; ++dir)
        for (int axis=0; axis<3; ++axis) {
            int n=mesh.dim[axis];
            auto plan=std::make_unique<CubeDft>(*this,n,cells/n,dir!=0,mesh.cubeTerms,input,mesh.scratch);
            mesh.cubePlans[dir][axis]=plan.get();
            resources->cubePlans.push_back(std::move(plan));
        }
}

void Device::mesh(MeshBuffers mesh, ParticleParameters* particles, bool forces, bool energy) {
    auto guard = resources->activate();
    launchMesh(resources->state(), layout.particles, resources->stream, mesh, particles, forces, energy);
}
void Device::motion(RigidBuffers buffers, Motion operation, float tolerance, float dt) {
    auto guard = resources->activate();
    launchMotion(resources->state(),layout.particles,resources->stream,buffers,operation,tolerance,dt);
}

void Device::scaleCenters(BarostatBuffers buffers, Deformation transform) {
    auto guard = resources->activate();
    launchScaleCenters(resources->state(),layout.particles,resources->stream,buffers,transform);
}

void Device::molecularKinetic(BarostatBuffers buffers, int components, float* result) {
    auto guard = resources->activate();
    launchMolecularKinetic(resources->state(),layout.particles,resources->stream,buffers,components);
    check(aclrtSynchronizeStream(resources->stream), "wait for molecular kinetic energy");
    const auto bytes = sizeof(float)*components;
    check(aclrtMemcpy(result,bytes,buffers.kinetic,bytes,ACL_MEMCPY_DEVICE_TO_HOST),"read kinetic tensor");
}

void Device::copyPositions(float* saved, bool save) {
    auto guard = resources->activate();
    float* positions = resources->state()+layout.offset(StateLayout::Position);
    auto bytes = 3*layout.particles*sizeof(float);
    check(aclrtMemcpyAsync(save ? saved : positions,bytes,save ? positions : saved,bytes,
                           ACL_MEMCPY_DEVICE_TO_DEVICE,resources->stream),"copy barostat coordinates");
}
}

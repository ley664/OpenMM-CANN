#pragma once
#include "../kernels/packets.h"
#include <cstddef>
#include <memory>
#include "../kernels/NonbondedData.h"
#include "../kernels/PmeData.h"
#include "../kernels/EwaldData.h"
#include "../kernels/RigidData.h"
#include "../kernels/BarostatData.h"

namespace cann {
struct PairActivity;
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

    void langevin(float dt, float damping, float thermal, unsigned seed, unsigned long long step, bool kickedAlready);
    void scaleCenters(BarostatBuffers buffers, Deformation transform);
    void molecularKinetic(BarostatBuffers buffers, int components, float* result);
    void copyPositions(float* saved, bool save);
    void motion(RigidBuffers buffers, Motion operation, float tolerance=0, float dt=0);
    void directPairs(NonbondedBuffers params, const PairSettings& settings, const PairActivity& activity, bool forces, bool energy);
    void prepareEwald(EwaldBuffers&);
    void ewald(EwaldBuffers, ParticleParameters*, bool forces, bool energy,bool overlap);
    void joinReciprocal(bool forces,bool energy);
    void prepareCube(MeshBuffers& mesh, int cells);
    void mesh(MeshBuffers mesh, ParticleParameters* particles, bool forces, bool energy,bool overlap);

    // Auxiliary arrays share the lifetime of this Context's stream and state.
    template<class T> T* allocate(std::size_t count) {
        return static_cast<T*>(allocateBytes(count * sizeof(T)));
    }
    void upload(void* destination, const void* source, std::size_t bytes);

private:
    void* allocateBytes(std::size_t bytes);
    struct Resources;
    std::unique_ptr<Resources> resources;
};
}

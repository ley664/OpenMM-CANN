#include "Device.h"
#include "CubeDft.h"
#include "CubeNeighbors.h"
#include <map>
#include <limits>
#include <cmath>
#include <algorithm>
#include "../kernels/packets.h"
#include <acl/acl.h>
#include <stdexcept>
#include <string>
#include <vector>
using cann::NonbondedBuffers;
using cann::MeshBuffers;
using cann::ParticleParameters;

extern "C" void mergeReciprocal(float*,float*,int,bool,bool,aclrtStream);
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

template<class T> struct NeighborStorage {
    T* data=nullptr;
    size_t capacity=0;
    void reserve(size_t n) {
        if(n<=capacity) return;
        T* replacement=nullptr;
        check(aclrtMalloc(reinterpret_cast<void**>(&replacement),n*sizeof(T),ACL_MEM_MALLOC_NORMAL_ONLY),"allocate neighbor tiles");
        if(data) aclrtFree(data);
        data=replacement;
        capacity=n;
    }
    ~NeighborStorage() { if(data) aclrtFree(data); }
};

struct NeighborCache {
    NeighborStorage<NeighborTile> tiles;
    NeighborStorage<int> ids, slots, groupOffsets;
    NeighborStorage<GroupNeighborTile> groupTiles;
    bool grouped=false,dual=false;
    double outerRadius=0,referenceMagnitude=0;
    std::array<double,3> innerBox{};
    NeighborStorage<float> innerRef;
    NeighborStorage<int> innerCounts;
    NeighborStorage<GroupNeighborTile> innerList;
    NeighborStorage<float> packed;
    int packedCount=0;
    unsigned revision=0;
    std::array<double,3> referenceBox{};
    int* offsets=nullptr;
    int* atoms=nullptr;
    size_t capacity=0;
    bool valid=false;
    bool denseFallback=false;
    ~NeighborCache() { if (atoms) aclrtFree(atoms); }
};

struct Device::Resources {
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    aclrtStream reciprocalStream=nullptr;
    aclrtEvent positionsReady=nullptr,reciprocalDone=nullptr;
    float* reciprocalState=nullptr;
    void* buffer = nullptr;
    // Snapshot only positions. The two streams accumulate into disjoint force
    // and potential arrays. The main stream merges them before integration.
    float* beginReciprocal(const StateLayout& layout,bool forces,bool energy,bool overlap) {
        if(!overlap) return state();
        if(!reciprocalStream) check(aclrtCreateStream(&reciprocalStream),"create reciprocal stream");
        if(!positionsReady) check(aclrtCreateEventWithFlag(&positionsReady,ACL_EVENT_SYNC),"create position event");
        if(!reciprocalDone) check(aclrtCreateEventWithFlag(&reciprocalDone,ACL_EVENT_SYNC),"create reciprocal event");
        if(!reciprocalState) check(aclrtMalloc(reinterpret_cast<void**>(&reciprocalState),layout.size()*sizeof(float),ACL_MEM_MALLOC_NORMAL_ONLY),"allocate reciprocal output");
        check(aclrtRecordEvent(positionsReady,stream),"signal position update");
        check(aclrtStreamWaitEvent(reciprocalStream,positionsReady),"wait for positions");
        check(aclrtResetEvent(positionsReady,reciprocalStream),"reset consumed position event");
        size_t offset=layout.offset(StateLayout::Position),bytes=3*layout.particles*sizeof(float);
        check(aclrtMemcpyAsync(reciprocalState+offset,bytes,state()+offset,bytes,ACL_MEMCPY_DEVICE_TO_DEVICE,reciprocalStream),"snapshot reciprocal positions");
        launchClear(reciprocalState,layout.particles,reciprocalStream,forces,energy);
        return reciprocalState;
    }
    std::vector<void*> auxiliary;
    std::map<const void*,NeighborCache> neighborCaches;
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
        if(reciprocalStream) aclrtSynchronizeStream(reciprocalStream);
        if(positionsReady) aclrtDestroyEvent(positionsReady);
        if(reciprocalDone) aclrtDestroyEvent(reciprocalDone);
        if(reciprocalState) aclrtFree(reciprocalState);
        if(reciprocalStream) aclrtDestroyStream(reciprocalStream);
        neighborCaches.clear();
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

extern "C" void checkCubeNeighborDisplacement(float*, NonbondedBuffers, int,float,float,float,float, aclrtStream);

extern "C" void checkCubeNeighborSkins(float*,NonbondedBuffers,float*,int,SkinFrame,SkinFrame,aclrtStream);
namespace {
SkinFrame skinFrame(const std::array<double,3>& current,const std::array<double,3>& reference,
                    double radius,double cutoff) {
    SkinFrame frame{};
    for(int a=0;a<3;++a) frame.scale[a]=current[a]/reference[a];
    float minScale=std::min({frame.scale[0],frame.scale[1],frame.scale[2]});
    frame.limit=std::max(0.f,float(0.49*(minScale*radius-cutoff)));
    return frame;
}
}
void Device::directPairs(NonbondedBuffers params, const PairSettings& settings, const PairActivity& activity, bool forces, bool energy) {
    auto guard = resources->activate();
    auto& cache=resources->neighborCaches[params.particles];
    const int count=static_cast<int>(layout.particles);
    auto* positions=resources->state()+layout.offset(StateLayout::Position);
    std::array<double,3> box{settings.box[0][0],settings.box[1][1],settings.box[2][2]};
    const double innerRadius=settings.cutoff+0.12;
    const double largeRadius=settings.cutoff+0.45;
    const double minBox=*std::min_element(box.begin(),box.end());
    const bool tryDual=params.screenedTable && count>=16384 && minBox>3.01*largeRadius;
    const double radius=tryDual ? largeRadius : settings.cutoff+double(NeighborSkin);
    bool refreshInner=false;
    const double volume=box[0]*box[1]*box[2];
    // Sparse shells and tiny systems do not fill 32-row Cube tiles. Tilted
    // boxes retain the fractional-coordinate Vector grid and its exact PBC.
    if (params.invalidate) cache.denseFallback=false;
    bool cube=!cache.denseFallback && params.bucketCount && settings.method>=2 && count>=1024 &&
              !settings.box[1][0] && !settings.box[2][0] && !settings.box[2][1] &&
              *std::min_element(box.begin(),box.end())>3.01*radius &&
              count*radius*radius*radius>=16*volume;
    if (cube) {
        bool refresh=!cache.valid || cache.revision!=activity.revision || radius!=cache.outerRadius;
        if (!refresh) {
            unsigned flags[48*16];
            // Affine contraction decreases any old minimum-image separation by
            // at most min(scale). Bound the remaining two particle displacements.
            auto outer=skinFrame(box,cache.referenceBox,cache.outerRadius,settings.cutoff);
            if(cache.dual) {
                auto inner=skinFrame(box,cache.innerBox,innerRadius,settings.cutoff);
                checkCubeNeighborSkins(positions,params,cache.innerRef.data,count,outer,inner,resources->stream);
            } else {
                checkCubeNeighborDisplacement(positions,params,count,outer.scale[0],outer.scale[1],
                                              outer.scale[2],outer.limit,resources->stream);
            }
            check(aclrtSynchronizeStream(resources->stream),"check candidate displacement");
            check(aclrtMemcpy(flags,sizeof(flags),params.rebuild,sizeof(flags),ACL_MEMCPY_DEVICE_TO_HOST),"read rebuild flags");
            for(unsigned b=0;b<48;++b) {
                refresh|=(flags[b*16]&1u)!=0;
                refreshInner|=(flags[b*16]&2u)!=0;
            }
        }
        if (refresh) {
            std::vector<float> xyz(3ul*count);
            read(StateLayout::Position,xyz.data(),xyz.size()*sizeof(float));
            double maxCoord=0;
            for(float v:xyz) maxCoord=std::max(maxCoord,std::abs(double(v)));
            // Extreme unwrapped coordinates can exhaust the quantizer's
            // numerical safety margin. Use the general grid for that frame.
            if (radius+32*std::numeric_limits<float>::epsilon()*std::max(maxCoord,*std::max_element(box.begin(),box.end()))
                     > *std::min_element(box.begin(),box.end())/3) cube=false;
            if (cube) {
                auto rows=screenCubeNeighbors(xyz,box,radius,resources->stream,params.screenedTable ? &activity : nullptr,true);
                if (rows.offsets.empty() && !rows.useGroups) {
                    cache.denseFallback=true;
                    cube=false;
                } else {
                    if (!rows.useGroups && !cache.offsets) cache.offsets=allocate<int>(size_t(count)+1);
                    if (rows.partners.size()>cache.capacity) {
                        int* expanded=nullptr;
                        size_t capacity=rows.partners.size()+rows.partners.size()/8;
                        check(aclrtMalloc(reinterpret_cast<void**>(&expanded),capacity*sizeof(int),ACL_MEM_MALLOC_NORMAL_ONLY),"grow candidate list");
                        if (cache.atoms) aclrtFree(cache.atoms);
                        cache.atoms=expanded; cache.capacity=capacity;
                    }
                    if(!rows.useGroups) upload(cache.offsets,rows.offsets.data(),rows.offsets.size()*sizeof(int));
                    if (!rows.partners.empty()) upload(cache.atoms,rows.partners.data(),rows.partners.size()*sizeof(int));
                    if(params.screenedTable) {
                        cache.grouped=rows.useGroups;
                        if(cache.grouped) {
                            cache.groupOffsets.reserve(rows.groupOffsets.size());
                            cache.groupTiles.reserve(rows.groupTiles.size());
                            cache.slots.reserve(count);
                            upload(cache.groupOffsets.data,rows.groupOffsets.data(),rows.groupOffsets.size()*sizeof(int));
                            upload(cache.groupTiles.data,rows.groupTiles.data(),rows.groupTiles.size()*sizeof(GroupNeighborTile));
                            upload(cache.slots.data,rows.packedSlot.data(),count*sizeof(int));
                        } else {
                            cache.tiles.reserve(rows.tileList.size());
                            if(!rows.tileList.empty()) upload(cache.tiles.data,rows.tileList.data(),rows.tileList.size()*sizeof(NeighborTile));
                        }
                        size_t groups=rows.groupOffsets.empty() ? 0 : rows.groupOffsets.size()-1;
                        size_t capacity=rows.groupTiles.size()+15*groups;
                        cache.dual=tryDual && cache.grouped && capacity<=size_t(std::numeric_limits<int>::max());
                        if(cache.dual) {
                            cache.innerList.reserve(capacity);
                            cache.innerCounts.reserve(groups);
                            cache.innerRef.reserve(3ul*count);
                            refreshInner=true;
                        }
                        cache.ids.reserve(rows.packedIds.size());
                        cache.packed.reserve((cache.grouped ? 9 : 6)*rows.packedIds.size());
                        upload(cache.ids.data,rows.packedIds.data(),rows.packedIds.size()*sizeof(int));
                        cache.packedCount=rows.packedIds.size();
                    }
                    upload(params.reference,xyz.data(),xyz.size()*sizeof(float));
                    cache.revision=activity.revision;
                    cache.referenceBox=box;
                    cache.outerRadius=radius;
                    cache.referenceMagnitude=maxCoord;
                    cache.valid=true;
                }
            }
        }
    }
    if (cube) {
        params.candidateOffsets=cache.grouped ? nullptr : cache.offsets;
        params.candidateAtoms=cache.atoms;
        if(params.screenedTable) {
            if(cache.grouped) {
                params.groupOffsets=cache.groupOffsets.data;
                params.groupTiles=cache.groupTiles.data;
                params.packedSlot=cache.slots.data;
                if(cache.dual) {
                    params.outerGroupTiles=cache.groupTiles.data;
                    params.groupTiles=cache.innerList.data;
                    params.innerCounts=cache.innerCounts.data;
                    params.refreshInner=refreshInner;
                    if(refreshInner) {
                        cache.innerBox=box;
                        size_t bytes=3ul*count*sizeof(float);
                        check(aclrtMemcpyAsync(cache.innerRef.data,bytes,positions,bytes,
                              ACL_MEMCPY_DEVICE_TO_DEVICE,resources->stream),"refresh inner-list coordinates");
                    }
                    double maxScale=0;
                    for(int a=0;a<3;++a) maxScale=std::max(maxScale,box[a]/cache.referenceBox[a]);
                    const double bound=cache.referenceMagnitude*maxScale+radius+*std::max_element(box.begin(),box.end());
                    params.innerRadius=innerRadius+64*std::numeric_limits<float>::epsilon()*bound;
                }
            } else params.tileList=cache.tiles.data;
            params.packedIds=cache.ids.data;
            params.tileData=cache.packed.data;
            params.packedCount=cache.packedCount;
        }
    } else {
        params.invalidate |= cache.valid;
        cache.valid=false;
    }
    launchDirectPairs(resources->state(), layout.particles, resources->stream, params, forces, energy);
}

void Device::prepareEwald(EwaldBuffers& b) {
    auto guard=resources->activate();
    int n=b.paddedParticles, pitch=b.xyPitch;
    size_t bytes=2ul*n*pitch*sizeof(float);
    check(aclrtMemset(b.xyPhase,bytes,0,bytes),"clear Ewald padding");
    auto forward=std::make_unique<CubeProduct>(*this,2*b.nz,n,2*pitch,b.zPhase,b.xyPhase,b.structure,ACL_FLOAT,true);
    auto backward=std::make_unique<CubeProduct>(*this,6*b.nz,2*pitch,n,b.weighted,b.xyPhase,b.projected,ACL_FLOAT);
    b.forward=forward.get(); b.backward=backward.get();
    resources->ewaldProducts.push_back(std::move(forward));
    resources->ewaldProducts.push_back(std::move(backward));
}

extern "C" void launchEwald(float*, int, EwaldBuffers, ParticleParameters*, bool, bool, aclrtStream);
extern "C" void multiplyEwald(void* product, aclrtStream stream) {
    static_cast<CubeProduct*>(product)->execute(stream);
}
void Device::ewald(EwaldBuffers b, ParticleParameters* particles, bool forces, bool energy,bool overlap) {
    auto guard=resources->activate();
    auto* state=resources->beginReciprocal(layout,forces,energy,overlap);
    auto stream=overlap ? resources->reciprocalStream : resources->stream;
    launchEwald(state,layout.particles,b,particles,forces,energy,stream);
    if(overlap) check(aclrtRecordEvent(resources->reciprocalDone,stream),"signal reciprocal Ewald");
}
void Device::prepareCube(MeshBuffers& mesh, int cells) {
    auto guard = resources->activate();
    void* input = mesh.cubeTerms ? mesh.packedRows : mesh.grid;
    for (int dir=0; dir<2; ++dir)
        for (int axis=0; axis<3; ++axis) {
            int n=mesh.dim[axis];
            int lines=axis==2 ? mesh.dim[0]*mesh.dim[1] :
                      (axis==1 ? mesh.dim[0]*mesh.spectral[2] : mesh.spectral[1]*mesh.spectral[2]);
            auto plan=std::make_unique<CubeDft>(*this,n,lines,dir!=0,mesh.cubeTerms,input,mesh.scratch,
                                                mesh.spectral[axis],mesh.halfSpectrum && axis==2);
            mesh.cubePlans[dir][axis]=plan.get();
            resources->cubePlans.push_back(std::move(plan));
        }
}

void Device::mesh(MeshBuffers mesh, ParticleParameters* particles, bool forces, bool energy,bool overlap) {
    auto guard = resources->activate();
    auto* state=resources->beginReciprocal(layout,forces,energy,overlap);
    auto stream=overlap ? resources->reciprocalStream : resources->stream;
    launchMesh(state,layout.particles,stream,mesh,particles,forces,energy);
    if(overlap) check(aclrtRecordEvent(resources->reciprocalDone,stream),"signal reciprocal PME");
}
void Device::joinReciprocal(bool forces,bool energy) {
    auto guard=resources->activate();
    check(aclrtStreamWaitEvent(resources->stream,resources->reciprocalDone),"wait for reciprocal force");
    check(aclrtResetEvent(resources->reciprocalDone,resources->stream),"reset consumed reciprocal event");
    mergeReciprocal(resources->state(),resources->reciprocalState,layout.particles,forces,energy,resources->stream);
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

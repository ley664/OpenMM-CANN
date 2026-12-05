#pragma once
#include <acl/acl.h>
#include "../kernels/NonbondedData.h"
#include <array>
#include <vector>

namespace cann {
// Returns one row of candidate particle IDs per central atom. Only the coarse
// screen uses INT8. The force kernel must still check its physical FP32 cutoff.
struct PairActivity {
    std::vector<unsigned char> terms;
    std::vector<std::vector<int>> excluded;
    unsigned revision=0;
};
struct NeighborRows {
    std::vector<int> offsets;
    std::vector<int> partners;
    std::vector<int> packedIds, packedSlot;
    std::vector<NeighborTile> tileList;
    // Four adjacent packed centers share partner packets. Each mask still
    // belongs to one center and carries its own exclusions and cutoff skin.
    std::vector<int> groupOffsets;
    std::vector<GroupNeighborTile> groupTiles;
    bool useGroups=false;
};
NeighborRows screenCubeNeighbors(const std::vector<float>& positions,
                                 std::array<double,3> box, double listRadius,
                                 aclrtStream stream, const PairActivity* activity=nullptr, bool selectLayout=false);
}

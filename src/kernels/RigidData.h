#pragma once
namespace cann {
// Independent clusters have at most three atoms and three constrained distances.
struct RigidCluster {
    int atoms[3], count, edges;
    int first[3], second[3];
    float distance[3], inverseMass[3];
};
struct WeightedSite {
    int site, atoms[3];
    float weights[3];
};
enum class Motion { Kick, Snapshot, ProjectPositions, ProjectVelocities, Sites, Spread, Center };
struct RigidBuffers {
    RigidCluster* clusters = nullptr;
    WeightedSite* sites = nullptr;
    float* partialMomentum = nullptr;
    float* original = nullptr;
    int clusterCount = 0, siteCount = 0;
    bool packedClusters = false, packedSites = false;
};
}

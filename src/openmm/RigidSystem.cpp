#include "ContextData.h"
#include <openmm/VirtualSite.h>
#include <algorithm>
#include <map>
#include <numeric>
#include <vector>

using namespace OpenMM;
namespace cann {
void Data::initializeGeometry(const System& system) {
    int n = system.getNumParticles();
    std::vector<WeightedSite> sites;
    for (int i = 0; i < n; ++i) {
        if (!system.isVirtualSite(i)) continue;
        auto* site = dynamic_cast<const ThreeParticleAverageSite*>(&system.getVirtualSite(i));
        if (!site) throw OpenMMException("CANN supports three-particle average virtual sites");
        WeightedSite entry{};
        entry.site = i;
        for (int j = 0; j < 3; ++j) {
            entry.atoms[j] = site->getParticle(j);
            if (system.isVirtualSite(entry.atoms[j]))
                throw OpenMMException("CANN: nested virtual sites are unsupported");
            entry.weights[j] = site->getWeight(j);
        }
        sites.push_back(entry);
    }

    // Partition constraints into connected components before uploading each cluster.
    std::vector<int> parent(n);
    std::iota(parent.begin(),parent.end(),0);
    auto root = [&](int i) {
        while (parent[i] != i) i = parent[i];
        return i;
    };
    for (int e = 0; e < system.getNumConstraints(); ++e) {
        int a,b; double length;
        system.getConstraintParameters(e,a,b,length);
        parent[root(a)] = root(b);
    }
    std::map<int,RigidCluster> components;
    for (int e = 0; e < system.getNumConstraints(); ++e) {
        int a,b; double length;
        system.getConstraintParameters(e,a,b,length);
        auto& g = components[root(a)];
        auto slot = [&](int particle) {
            auto it = std::find(g.atoms,g.atoms+g.count,particle);
            if (it != g.atoms+g.count) return static_cast<int>(it-g.atoms);
            if (g.count == 3 || system.getParticleMass(particle) <= 0)
                throw OpenMMException("CANN constraints require independent groups of up to three massive atoms");
            g.atoms[g.count] = particle;
            g.inverseMass[g.count] = 1/system.getParticleMass(particle);
            return g.count++;
        };
        if (g.edges == 3) throw OpenMMException("CANN: too many constraints in cluster");
        g.first[g.edges] = slot(a);
        g.second[g.edges] = slot(b);
        g.distance[g.edges++] = length;
    }
    std::vector<RigidCluster> clusters;
    for (auto& item : components) clusters.push_back(item.second);
    geometry.partialMomentum = device.allocate<float>(48*16);
    geometry.clusterCount = clusters.size();
    geometry.siteCount = sites.size();
    // Disjoint four-particle groups can be partitioned at cache-line boundaries.
    geometry.packedClusters = true;
    for (size_t g=0; g<clusters.size(); ++g)
        for (int i=0; i<clusters[g].count; ++i)
            if (clusters[g].atoms[i]/4 != static_cast<int>(g)) geometry.packedClusters=false;
    geometry.packedSites = true;
    for (size_t g=0; g<sites.size(); ++g) {
        if (sites[g].site/4 != static_cast<int>(g)) geometry.packedSites=false;
        for (int i=0; i<3; ++i)
            if (sites[g].atoms[i]/4 != static_cast<int>(g)) geometry.packedSites=false;
    }
    if (!clusters.empty()) {
        geometry.original = device.allocate<float>(3ul*n);
        geometry.clusters = device.allocate<RigidCluster>(clusters.size());
        device.upload(geometry.clusters,clusters.data(),clusters.size()*sizeof(RigidCluster));
    }
    if (!sites.empty()) {
        geometry.sites = device.allocate<WeightedSite>(sites.size());
        device.upload(geometry.sites,sites.data(),sites.size()*sizeof(WeightedSite));
    }
}
}

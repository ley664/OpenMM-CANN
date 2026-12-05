#include "CubeNeighbors.h"
#include <aclnnop/aclnn_quant_matmul_v5.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <stdexcept>
#include <string>

extern "C" void expandNeighborPanels(int*,int*,int*,int*,int*,int*,int,aclrtStream);
extern "C" void compactNeighborDots(int*,int*,int*,uint32_t*,int,int,aclrtStream);
namespace cann {
namespace {
constexpr int width = 32;
constexpr int maxBatch = 1024;
constexpr int packetChunk=32*1024;
constexpr int panelWords=72; // 32 packed XYZ values, eight zero words, 32 squared norms
constexpr int panel = width*width;
using Point = std::array<double,3>;
using Coord = std::array<int,3>;
void require(int code, const char* operation) {
    if (code) {
        const char* detail=aclGetRecentErrMsg();
        throw std::runtime_error(std::string(operation)+" failed: "+std::to_string(code)+(detail ? detail : ""));
    }
}
struct Allocation {
    void* data = nullptr;
    explicit Allocation(size_t bytes) {
        if (bytes) require(aclrtMalloc(&data,bytes,ACL_MEM_MALLOC_NORMAL_ONLY),"allocate Cube workspace");
    }
    ~Allocation() { if (data) aclrtFree(data); }
    Allocation(const Allocation&)=delete;
};
struct MatrixBatch {
    const int batch;
    Allocation left{size_t(batch)*panel}, right{size_t(batch)*panel}, result{size_t(batch)*panel*sizeof(int32_t)};
    Allocation normLeft{batch*width*sizeof(int)}, normRight{batch*width*sizeof(int)};
    using Tensor = std::unique_ptr<aclTensor,decltype(&aclDestroyTensor)>;
    using Executor = std::unique_ptr<aclOpExecutor,decltype(&aclDestroyAclOpExecutor)>;
    Tensor tensor(void* data, aclDataType type) {
        int64_t shape[]={batch,width,width}, stride[]={panel,width,1};
        Tensor t(aclCreateTensor(shape,3,type,stride,0,ACL_FORMAT_ND,shape,3,data),aclDestroyTensor);
        if (!t) throw std::runtime_error("CANN: cannot create neighbor matrix descriptor");
        return t;
    }
    Tensor a=tensor(left.data,ACL_INT8), b=tensor(right.data,ACL_INT8), c=tensor(result.data,ACL_INT32);
    Executor executor{nullptr,aclDestroyAclOpExecutor};
    std::unique_ptr<Allocation> workspace;
    uint64_t bytes=0;
    Allocation scaleValue{sizeof(float)};
    Tensor scale{nullptr,aclDestroyTensor};
    explicit MatrixBatch(int batchSize) : batch(batchSize) {
        int64_t one=1;
        float identity=1;
        require(aclrtMemcpy(scaleValue.data,sizeof(float),&identity,sizeof(float),ACL_MEMCPY_HOST_TO_DEVICE),"upload identity scale");
        scale.reset(aclCreateTensor(&one,1,ACL_FLOAT,&one,0,ACL_FORMAT_ND,&one,1,scaleValue.data));

        aclOpExecutor* e=nullptr;
        require(aclnnQuantMatmulV5GetWorkspaceSize(a.get(),b.get(),nullptr,scale.get(),nullptr,
                nullptr,nullptr,nullptr,nullptr,false,true,0,c.get(),&bytes,&e),"plan INT8 neighbor matmul");
        executor.reset(e);
        require(aclSetAclOpExecutorRepeatable(e),"cache INT8 neighbor matmul");
        workspace=std::make_unique<Allocation>(bytes);
    }
    void screen(int* bank,int* indices,uint32_t* output,int used,int threshold,aclrtStream stream) {
        expandNeighborPanels(bank,indices,static_cast<int*>(left.data),static_cast<int*>(right.data),
            static_cast<int*>(normLeft.data),static_cast<int*>(normRight.data),used,stream);
        require(aclnnQuantMatmulV5(workspace->data,bytes,executor.get(),stream),"execute INT8 neighbor matmul");
        compactNeighborDots(static_cast<int*>(result.data),static_cast<int*>(normLeft.data),
                static_cast<int*>(normRight.data),output,used*width,threshold,stream);
    }
};
struct Tile { const int* lhs; const int* rhs; int m,n; };
struct PackedPanel {
    int index;
    Coord low{127,127,127},high{-127,-127,-127};
};
using LaneMask = std::array<uint32_t,width>;

struct PacketNeighbors {
    int partner;
    LaneMask lanes;
};

// Transpose a 32x32 bit matrix with five fixed exchanges. In a dense
// packet, iterating individual set bits would do up to 1024 insertions.
void transposeMask(LaneMask& rows) {
    constexpr uint32_t lowBits[]={0x55555555u,0x33333333u,0x0f0f0f0fu,0x00ff00ffu,0x0000ffffu};
    for(int stage=0;stage<5;++stage) {
        int stride=1<<stage;
        for(int start=0;start<width;start+=2*stride) {
            for(int k=start;k<start+stride;++k) {
                uint32_t swap=((rows[k]>>stride)^rows[k+stride]) & lowBits[stage];
                rows[k]^=swap<<stride;
                rows[k+stride]^=swap;
            }
        }
    }
}

struct PacketList {
    const PairActivity& activity;
    NeighborRows& result;
    std::vector<std::array<uint32_t,2>> terms;
    std::unordered_map<uint64_t,LaneMask> exclusions;
    std::vector<std::vector<PacketNeighbors>> neighbors;
    static uint64_t key(int lhs,int rhs) {
        return (uint64_t(static_cast<unsigned>(lhs))<<32)|static_cast<unsigned>(rhs);
    }
    PacketList(const PairActivity& activity,NeighborRows& result)
        : activity(activity),result(result),terms(result.packedIds.size()/width),neighbors(terms.size()) {
        for(size_t i=0;i<activity.terms.size();++i) {
            int slot=result.packedSlot[i],tile=slot/width;
            uint32_t bit=1u<<(slot%width);
            for(int k=0;k<2;++k) if(activity.terms[i]&(1<<k)) terms[tile][k]|=bit;
            for(int j:activity.excluded[i]) {
                int partner=result.packedSlot[j];
                exclusions[key(tile,partner/width)][slot%width]|=1u<<(partner%width);
            }
        }
    }
    void append(const Tile& tile,const uint32_t* raw) {
        int left=result.packedSlot[tile.lhs[0]]/width;
        int right=result.packedSlot[tile.rhs[0]]/width;
        auto ex=exclusions.find(key(left,right));
        const auto& rightTerms=terms[right];
        LaneMask rows{};
        uint32_t any=0;
        for(int i=0;i<tile.m;++i) {
            unsigned char type=activity.terms[tile.lhs[i]];
            uint32_t bits=raw[i] & ((type&1 ? rightTerms[0] : 0u)|(type&2 ? rightTerms[1] : 0u));
            if(ex!=exclusions.end()) bits &= ~ex->second[i];
            if(left==right) bits &= ~(1u<<i);
            rows[i]=bits;
            any|=bits;
        }
        if(!any) return;
        neighbors[left].push_back({right,rows});
        // OpenMM exceptions and the mixing rules are both symmetric.
        if(left!=right) {
            transposeMask(rows);
            neighbors[right].push_back({left,rows});
        }
    }
    bool flatten(bool selectLayout) {
        constexpr size_t maxOffset=std::numeric_limits<int>::max();
        size_t singlePackets=0;
        result.groupOffsets.reserve(result.packedIds.size()/4+1);
        result.groupOffsets.push_back(0);
        for(const auto& packets:neighbors) {
            for(int lane=0;lane<width;lane+=4) {
                if(packets.size()>maxOffset-result.groupTiles.size()) return false;
                for(const auto& packet:packets) {
                    const auto* m=&packet.lanes[lane];
                    singlePackets+=(m[0]!=0)+(m[1]!=0)+(m[2]!=0)+(m[3]!=0);
                    if(m[0]|m[1]|m[2]|m[3])
                        result.groupTiles.push_back({packet.partner,{m[0],m[1],m[2],m[3]}});
                }
                result.groupOffsets.push_back(static_cast<int>(result.groupTiles.size()));
            }
        }
        if(selectLayout) {
            // Materialize only the selected layout for production. Offline
            // pair validation can still request both layouts for comparison.
            result.useGroups=result.packedSlot.size()>=4096 && !result.groupTiles.empty() &&
                             result.groupTiles.size()<=singlePackets/2;
            if(result.useGroups) return true;
            std::vector<int>().swap(result.groupOffsets);
            std::vector<GroupNeighborTile>().swap(result.groupTiles);
        }
        result.offsets.reserve(result.packedSlot.size()+1);
        result.offsets.push_back(0);
        for(int slot:result.packedSlot) {
            const auto& packets=neighbors[slot/width];
            if(packets.size()>maxOffset-result.tileList.size()) return false;
            for(const auto& packet:packets) {
                uint32_t mask=packet.lanes[slot%width];
                if(mask) result.tileList.push_back({packet.partner,mask});
            }
            result.offsets.push_back(static_cast<int>(result.tileList.size()));
        }
        return true;
    }
};
// Spatially compact packets reduce the union of targets for four adjacent
// centers. Split the longest dimension at a packed-lane boundary, keeping
// complete 32-site DMA packets together before subdividing into four centers.
void partitionCenters(std::vector<int>& ids,const std::vector<Point>& pos,int begin,int end) {
    if(end-begin<=4) return;
    int cut=0;
    for(int multiple=width;multiple>=4;multiple/=2) {
        cut=((begin+end+multiple)/(2*multiple))*multiple;
        if(begin<cut && cut<end) break;
    }
    if(cut<=begin || cut>=end) return;
    Point low=pos[ids[begin]],high=low;
    for(int i=begin+1;i<end;++i)
        for(int axis=0;axis<3;++axis) {
            low[axis]=std::min(low[axis],pos[ids[i]][axis]);
            high[axis]=std::max(high[axis],pos[ids[i]][axis]);
        }
    int axis=0;
    for(int a=1;a<3;++a) if(high[a]-low[a]>high[axis]-low[axis]) axis=a;
    std::nth_element(ids.begin()+begin,ids.begin()+cut,ids.begin()+end,[&](int i,int j) {
        return pos[i][axis]==pos[j][axis] ? i<j : pos[i][axis]<pos[j][axis];
    });
    partitionCenters(ids,pos,begin,cut);
    partitionCenters(ids,pos,cut,end);
}

void orderPacketCenters(std::vector<int>& bin,const std::vector<Point>& pos,const PairActivity& activity) {
    std::stable_sort(bin.begin(),bin.end(),[&](int i,int j){return activity.terms[i]<activity.terms[j];});
    for(int begin=0;begin<int(bin.size());) {
        int end=begin+1;
        while(end<int(bin.size()) && activity.terms[bin[end]]==activity.terms[bin[begin]]) ++end;
        partitionCenters(bin,pos,begin,end);
        begin=end;
    }
}

struct Screen {
    std::vector<std::array<int32_t,panelWords>> bank;
    std::vector<std::array<int,2>> indices;
    std::vector<Tile> tiles;
    std::vector<std::vector<int>>& rows;
    std::unique_ptr<PacketList> packets;
    aclrtStream stream;
    const double scale;
    const int threshold;
    Screen(std::vector<std::vector<int>>& rows,aclrtStream stream,double scale,double radius) :
        rows(rows),stream(stream),scale(scale),
        threshold(int(std::ceil(std::pow(radius/scale+std::sqrt(3.0),2)))) {}
    std::vector<PackedPanel> packCell(const std::vector<Point>& pos,const std::vector<int>& ids,const Point& origin) {
        std::vector<PackedPanel> panels((ids.size()+width-1)/width);
        if(bank.size()+panels.size()>size_t(std::numeric_limits<int>::max()/panelWords))
            throw std::overflow_error("CANN packed neighbor panel index exceeds 32 bits");
        size_t start=bank.size();
        bank.resize(start+panels.size());
        for(size_t t=0;t<panels.size();++t) panels[t].index=static_cast<int>(start+t);
        for(size_t i=0;i<ids.size();++i) {
            auto& p=panels[i/width];
            auto& words=bank[p.index];
            int lane=i%width;
            for(int a=0;a<3;++a) {
                int q=int(std::round((pos[ids[i]][a]-origin[a])/scale));
                if(std::abs(q)>127) throw std::logic_error("CANN neighbor tile exceeds quantizer range");
                words[lane]|=int32_t(uint8_t(q))<<(8*a);
                words[40+lane]+=q*q;
                p.low[a]=std::min(p.low[a],q);p.high[a]=std::max(p.high[a],q);
            }
        }
        return panels;
    }
    void add(Tile tile,const PackedPanel& left,const PackedPanel& right) {
        int lowerBound=0;
        for(int a=0;a<3;++a) {
            int gap=std::max({0,left.low[a]-right.high[a],right.low[a]-left.high[a]});
            lowerBound+=gap*gap;
        }
        // The same conservatively expanded threshold is used by the Cube mask.
        if(lowerBound>threshold) return;
        indices.push_back({left.index,right.index});
        tiles.push_back(tile);
    }
    void consume(size_t first,size_t count,const std::vector<uint32_t>& masks) {
        for(size_t b=0;b<count;++b) {
            const auto& t=tiles[first+b];
            if(packets) {
                packets->append(t,masks.data()+b*width);
                continue;
            }
            for(int i=0;i<t.m;++i) {
                uint32_t bits=masks[b*width+i];
                while (bits) {
                    int j=__builtin_ctz(bits);
                    bits&=bits-1;
                    if (j>=t.n || (t.lhs==t.rhs && j<=i)) continue;
                    int lhs=t.lhs[i],rhs=t.rhs[j];
                    rows[lhs].push_back(rhs);
                    rows[rhs].push_back(lhs);
                }
            }
        }
    }
    void flush() {
        if(tiles.empty()) return;
        const int batchSize=static_cast<int>(std::min(tiles.size(),size_t(maxBatch)));
        MatrixBatch cube(batchSize);
        const size_t bankBytes=bank.size()*sizeof(bank.front());
        Allocation deviceBank(bankBytes);
        require(aclrtMemcpy(deviceBank.data,bankBytes,bank.data(),bankBytes,ACL_MEMCPY_HOST_TO_DEVICE),
                "upload unique quantized neighbor panels");
        std::vector<std::array<int32_t,panelWords>>().swap(bank);
        const size_t chunk=std::min(tiles.size(),size_t(packetChunk));
        const size_t pairCapacity=chunk*sizeof(indices.front());
        const size_t maskCapacity=chunk*width*sizeof(uint32_t);
        Allocation devicePairs(pairCapacity),deviceMasks(maskCapacity);
        std::vector<uint32_t> masks(chunk*width);
        for(size_t first=0;first<tiles.size();first+=chunk) {
            size_t count=std::min(tiles.size()-first,chunk);
            require(aclrtMemcpy(devicePairs.data,pairCapacity,indices.data()+first,
                    count*sizeof(indices.front()),ACL_MEMCPY_HOST_TO_DEVICE),"upload neighbor packet indices");
            for(size_t t=0;t<count;t+=batchSize) {
                int used=static_cast<int>(std::min(size_t(batchSize),count-t));
                cube.screen(static_cast<int*>(deviceBank.data),static_cast<int*>(devicePairs.data)+2*t,
                        static_cast<uint32_t*>(deviceMasks.data)+width*t,used,threshold,stream);
            }
            require(aclrtSynchronizeStream(stream),"complete neighbor packet chunk");
            require(aclrtMemcpy(masks.data(),maskCapacity,deviceMasks.data,count*width*sizeof(uint32_t),
                    ACL_MEMCPY_DEVICE_TO_HOST),"download compact neighbor masks");
            consume(first,count,masks);
        }
    }
};
}

NeighborRows screenCubeNeighbors(const std::vector<float>& xyz,Point box,double radius,aclrtStream stream,const PairActivity* activity,bool selectLayout) {
    int count=int(xyz.size()/3);
    // Allow for rounding of FP32 displacement and minimum-image subtraction.
    double magnitude=*std::max_element(box.begin(),box.end());
    for (float v:xyz) magnitude=std::max(magnitude,std::abs(double(v)));
    radius+=32*std::numeric_limits<float>::epsilon()*magnitude;
    Coord dim; Point cell;
    for(int a=0;a<3;++a) {
        dim[a]=int(std::floor(box[a]/radius));
        if (dim[a]<3) throw std::invalid_argument("Cube neighbor screen needs three cells per axis");
        cell[a]=box[a]/dim[a];
    }
    auto index=[&](Coord c) { return (size_t(c[0])*dim[1]+c[1])*dim[2]+c[2]; };
    std::vector<std::vector<int>> bins(size_t(dim[0])*dim[1]*dim[2]), rows(count);
    std::vector<Point> pos(count);
    for (int i=0;i<count;++i) {
        Coord c;
        for(int a=0;a<3;++a) {
            double v=xyz[3ul*i+a];
            pos[i][a]=v-box[a]*std::floor(v/box[a]);
            c[a]=std::min(dim[a]-1,int(pos[i][a]/cell[a]));
        }
        bins[index(c)].push_back(i);
    }
    // Bound the worst-case row storage before constructing a single tile.
    // An empty offset array asks the caller to stream the general cell grid.
    size_t freeBytes=0,totalBytes=0;
    require(aclrtGetMemInfo(ACL_HBM_MEM,&freeBytes,&totalBytes),"query neighbor workspace budget");
    size_t rowBudget=std::min(size_t(std::numeric_limits<int>::max()),freeBytes/(4*sizeof(int)));
    size_t upper=0;
    for(int x=0;x<dim[0];++x) for(int y=0;y<dim[1];++y) for(int z=0;z<dim[2];++z) {
        size_t center=bins[index({x,y,z})].size();
        if (!center) continue;
        for(int dx=-1;dx<=1;++dx) for(int dy=-1;dy<=1;++dy) for(int dz=-1;dz<=1;++dz) {
            size_t targets=bins[index({(x+dx+dim[0])%dim[0],(y+dy+dim[1])%dim[1],
                                       (z+dz+dim[2])%dim[2]})].size();
            if (targets>(rowBudget-upper)/center) return {};
            upper+=center*targets;
        }
    }
    // Both tile panels use the same image of the central cell's origin. All
    // components are at most 1.5 cell widths from it. Rounding each component
    // to nearest introduces <=scale/2 per atom, hence <=sqrt(3)*scale per pair.
    double scale=std::exp2(std::ceil(std::log2(*std::max_element(cell.begin(),cell.end())*1.51/127)));
    Screen screen(rows,stream,scale,radius);
    NeighborRows result;
    if(activity) {
        result.packedSlot.resize(count);
        for(auto& bin:bins) {
            orderPacketCenters(bin,pos,*activity);
            for(int id:bin) {
                result.packedSlot[id]=static_cast<int>(result.packedIds.size());
                result.packedIds.push_back(id);
            }
            while(result.packedIds.size()%width) result.packedIds.push_back(-1);
        }
        screen.packets=std::make_unique<PacketList>(*activity,result);
    }
    for(int i=0;i<dim[0];++i) for(int j=0;j<dim[1];++j) for(int k=0;k<dim[2];++k) {
        Coord src{i,j,k};auto id=index(src);const auto& lhs=bins[id];
        if(lhs.empty()) continue;
        Point center{};
        for(int a=0;a<3;++a) center[a]=(src[a]+0.5)*cell[a];
        const auto leftPanels=screen.packCell(pos,lhs,center);
        for(int dx=-1;dx<=1;++dx) for(int dy=-1;dy<=1;++dy) for(int dz=-1;dz<=1;++dz) {
            Coord dst{i+dx,j+dy,k+dz};Point origin,shifted;
            for(int a=0;a<3;++a) {
                int raw=dst[a];dst[a]=(raw+dim[a])%dim[a];
                origin[a]=(src[a]+0.5)*cell[a];
                shifted[a]=origin[a]+(dst[a]-raw)*cell[a];
            }
            auto other=index(dst);if(other<id) continue;
            const auto& rhs=bins[other];
            if(rhs.empty()) continue;
            const auto rightPanels=screen.packCell(pos,rhs,shifted);
            for(int l=0;l<int(lhs.size());l+=width)
                for(int r=other==id?l:0;r<int(rhs.size());r+=width) {
                    if(activity) {
                        const auto& terms=screen.packets->terms;
                        auto a=terms[result.packedSlot[lhs[l]]/width],b=terms[result.packedSlot[rhs[r]]/width];
                        if(!(a[0] && b[0]) && !(a[1] && b[1])) continue;
                    }
                    screen.add({lhs.data()+l,rhs.data()+r,std::min(width,int(lhs.size())-l),
                        std::min(width,int(rhs.size())-r)},leftPanels[l/width],rightPanels[r/width]);
                }
        }
    }
    screen.flush();
    if(activity) {
        if(!screen.packets->flatten(selectLayout)) return {};
        return result;
    }
    result.offsets.push_back(0);
    for (const auto& row:rows) {
        if (result.partners.size()+row.size()>size_t(std::numeric_limits<int>::max()))
            throw std::overflow_error("CANN neighbor offsets exceed 32 bits");
        result.partners.insert(result.partners.end(),row.begin(),row.end());
        result.offsets.push_back(int(result.partners.size()));
    }
    return result;
}
}

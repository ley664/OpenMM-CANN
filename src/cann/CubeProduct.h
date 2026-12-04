#pragma once
#include <aclnnop/aclnn_mm.h>
#include <acl/acl.h>
#include <memory>
namespace cann {
class Device;
class CubeProduct {
public:
    CubeProduct(Device&, int rows, int inner, int cols, void* left, void* right,
                void* output, aclDataType type, bool transposeRight=false);
    ~CubeProduct();
    void execute(aclrtStream stream);
private:
    struct Resources;
    std::unique_ptr<Resources> resources;
};
}

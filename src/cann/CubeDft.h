#pragma once
#include <acl/acl.h>
#include <aclnnop/aclnn_mm.h>
#include <memory>
#include "CubeProduct.h"

namespace cann {
class Device;
// One immutable executor per direction and axis. All addresses remain valid for
// the lifetime of the Context and all six plans use the same in-order stream.
class CubeDft {
public:
    CubeDft(Device& device, int length, int lines, bool inverse, int terms,
            void* input, void* output, int frequencies, bool positiveOnly);
    ~CubeDft();
    void execute(aclrtStream stream);
private:
    std::unique_ptr<CubeProduct> product;
};
}

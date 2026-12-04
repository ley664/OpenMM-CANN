#include "CubeProduct.h"
#include "Device.h"
#include <stdexcept>
#include <string>
namespace cann {
namespace {
void require(int code, const char* action) {
    if (code != 0)
        throw std::runtime_error(std::string("CANN Cube product: ")+action+" ("+std::to_string(code)+")");
}

aclTensor* matrix(int64_t rows, int64_t columns, aclDataType type, void* data, bool transpose=false) {
    int64_t dims[] = {rows,columns}, strides[] = {columns,1};
    int64_t view[] = {transpose ? columns : rows, transpose ? rows : columns};
    if (transpose) { strides[0]=1; strides[1]=columns; }
    auto* tensor = aclCreateTensor(view,2,type,strides,0,ACL_FORMAT_ND,dims,2,data);
    if (!tensor) throw std::runtime_error("CANN Cube product: matrix descriptor creation failed");
    return tensor;
}
}

struct CubeProduct::Resources {
    aclTensor *a=nullptr, *b=nullptr, *c=nullptr;
    aclOpExecutor* executor=nullptr;
    uint64_t bytes=0;
    void* workspace=nullptr;
    ~Resources() {
        if (executor) aclDestroyAclOpExecutor(executor);
        if (a) aclDestroyTensor(a);
        if (b) aclDestroyTensor(b);
        if (c) aclDestroyTensor(c);
    }
};

CubeProduct::CubeProduct(Device& device,int lines,int inner,int width,void* input,void* coefficients,void* output,aclDataType type,bool transposeRight) : resources(std::make_unique<Resources>()) {
    auto& r=*resources;
    r.a=matrix(lines,inner,type,input);
    r.b=matrix(transposeRight ? width : inner, transposeRight ? inner : width,type,coefficients,transposeRight);
    r.c=matrix(lines,width,ACL_FLOAT,output);
    require(aclnnMmGetWorkspaceSize(r.a,r.b,r.c,0,&r.bytes,&r.executor),"plan");
    require(aclSetAclOpExecutorRepeatable(r.executor),"cache executor");
    if (r.bytes) r.workspace=device.allocate<char>(r.bytes);
}
CubeProduct::~CubeProduct()=default;
void CubeProduct::execute(aclrtStream stream) {
    auto& r=*resources;
    require(aclnnMm(r.workspace,r.bytes,r.executor,stream),"matrix multiply");
}
}

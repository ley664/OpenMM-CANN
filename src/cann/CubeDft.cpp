#include "CubeDft.h"
#include "Device.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace cann {
CubeDft::CubeDft(Device& device, int n, int lines, bool inverse, int terms,
                 void* input, void* output) {
    // A complex transform becomes a real matrix with 2-by-2 rotation blocks.
    int width=2*n;
    std::vector<float> weights(width*width);
    for (int j=0; j<n; ++j)
        for (int k=0; k<n; ++k) {
            double phase=(inverse ? 2 : -2)*3.14159265358979323846*((j*k)%n)/n;
            float c=std::cos(phase), s=std::sin(phase);
            int i=2*j*width+2*k;
            weights[i]=c; weights[i+1]=s;
            weights[i+width]=-s; weights[i+width+1]=c;
        }
    void* coefficients;
    aclDataType type;
    int inner=width;
    if (terms==0) {
        type=ACL_FLOAT;
        coefficients=device.allocate<float>(weights.size());
        device.upload(coefficients,weights.data(),weights.size()*sizeof(float));
    } else {
        type=ACL_FLOAT16;
        inner*=terms;
        std::vector<__fp16> packed(weights.size()*terms);
        for (size_t i=0; i<weights.size(); ++i) {
            __fp16 hi=weights[i];
            packed[i]=hi;
            if (terms==3) {
                packed[weights.size()+i]=weights[i]-static_cast<float>(hi);
                packed[2*weights.size()+i]=hi;
            }
        }
        coefficients=device.allocate<__fp16>(packed.size());
        device.upload(coefficients,packed.data(),packed.size()*sizeof(__fp16));
    }
    product=std::make_unique<CubeProduct>(device,lines,inner,width,input,coefficients,output,type);
}
CubeDft::~CubeDft()=default;
void CubeDft::execute(aclrtStream stream) { product->execute(stream); }
}
extern "C" void executeCubeDft(void* plan, aclrtStream stream) {
    static_cast<cann::CubeDft*>(plan)->execute(stream);
}

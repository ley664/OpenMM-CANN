cmake_minimum_required(VERSION 3.18)
project(OpenMMCANN LANGUAGES CXX)
set(OPENMM_ROOT "" CACHE PATH "OpenMM.libs from the OpenMM 8.6.1 wheel")
set(CANN_ROOT "" CACHE PATH "Architecture-specific CANN toolkit root")
set(device_object "${CMAKE_CURRENT_BINARY_DIR}/dimer.o")
add_custom_command(OUTPUT "${device_object}"
    COMMAND "${CANN_ROOT}/bin/bisheng" -O2 -x asc --npu-arch=dav-2201 -fPIC
            "-I${CANN_ROOT}/include" -c "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/dimer.asc" -o "${device_object}"
    DEPENDS src/kernels/dimer.asc src/kernels/packets.h VERBATIM)
add_library(OpenMMCANN MODULE src/openmm/DeviceState.cpp src/openmm/Platform.cpp src/openmm/HarmonicBond.cpp src/openmm/Verlet.cpp src/cann/Device.cpp "${device_object}")
target_compile_features(OpenMMCANN PRIVATE cxx_std_17)
target_include_directories(OpenMMCANN PRIVATE "${OPENMM_ROOT}/include" "${CANN_ROOT}/include")
target_link_directories(OpenMMCANN PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(OpenMMCANN PRIVATE "${OPENMM_ROOT}/lib/libOpenMM.so" ascendc_runtime ascendcl runtime profapi mmpa unified_dlog platform c_sec)
target_link_options(OpenMMCANN PRIVATE "-Wl,-z,defs")
install(TARGETS OpenMMCANN LIBRARY DESTINATION openmm_cann/lib)

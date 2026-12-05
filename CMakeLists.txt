cmake_minimum_required(VERSION 3.18)
project(OpenMMCANN LANGUAGES CXX)
set(OPENMM_ROOT "" CACHE PATH "OpenMM.libs from the OpenMM 8.6.1 wheel")
set(CANN_ROOT "" CACHE PATH "Architecture-specific CANN toolkit root")
foreach(kernel IN ITEMS vectorPairs neighborMask ewald cubeRows neighbors fourierLines state harmonicBond verlet barostat rigidMotion nonbonded pme langevinMiddle)
    set(object "${CMAKE_CURRENT_BINARY_DIR}/${kernel}.o")
    add_custom_command(OUTPUT "${object}"
        COMMAND "${CANN_ROOT}/bin/bisheng" -O2 -x asc --npu-arch=dav-2201 -fPIC
                "-I${CANN_ROOT}/include" -c "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/${kernel}.asc" -o "${object}"
        DEPENDS src/kernels/${kernel}.asc src/kernels/packets.h src/kernels/DeviceMath.h
                src/kernels/NonbondedData.h src/kernels/NeighborList.h src/kernels/PmeData.h src/kernels/RigidData.h src/kernels/BarostatData.h src/kernels/EwaldData.h VERBATIM)
    list(APPEND device_objects "${object}")
endforeach()
add_library(OpenMMCANN MODULE
    src/cann/CubeProduct.cpp
    src/cann/CubeNeighbors.cpp
    src/cann/CubeDft.cpp
    src/openmm/EwaldPlan.cpp
    src/cann/Device.cpp
    src/openmm/Platform.cpp
    src/openmm/DeviceState.cpp
    src/openmm/HarmonicBond.cpp
    src/openmm/Verlet.cpp
    src/openmm/LangevinMiddle.cpp
    src/openmm/Nonbonded.cpp
    src/openmm/PmePlan.cpp
    src/openmm/RigidSystem.cpp
    src/openmm/Barostat.cpp
    src/openmm/WaterKernels.cpp
    ${device_objects})
target_compile_features(OpenMMCANN PRIVATE cxx_std_17)
target_include_directories(OpenMMCANN PRIVATE "${OPENMM_ROOT}/include" "${CANN_ROOT}/include")
target_link_directories(OpenMMCANN PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(OpenMMCANN PRIVATE "${OPENMM_ROOT}/lib/libOpenMM.so" opapi nnopbase ascendc_runtime ascendcl runtime profapi mmpa unified_dlog platform c_sec)
target_link_options(OpenMMCANN PRIVATE "-Wl,-z,defs")
set_target_properties(OpenMMCANN PROPERTIES INSTALL_RPATH "$ORIGIN/../../OpenMM.libs/lib")
install(TARGETS OpenMMCANN LIBRARY DESTINATION openmm_cann/lib)

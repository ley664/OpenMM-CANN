# OpenMM-CANN
Experimental OpenMM platform for molecular dynamics on a single Ascend A3. This release candidate targets Linux AArch64, CANN 9.2.1, DAV-2201, OpenMM 8.6.1 and CPython 3.12.

## Install and use
Activate the CANN toolkit environment and install the wheel into an environment with OpenMM 8.6.1.

    python -m pip install ./openmm_cann-0.3.0rc1-cp312-cp312-linux_aarch64.whl

Import the package once before creating the Context. The device index is local to the visible devices.

    import openmm as mm
    import openmm_cann
    platform = mm.Platform.getPlatformByName("CANN")
    context = mm.Context(system, integrator, platform, {"DeviceIndex": "0"})

Choose Ewald or PME on NonbondedForce, or pass app.Ewald or app.PME to ForceField.createSystem. The platform includes harmonic bonds, Verlet and LangevinMiddle integration, supported rigid constraints and virtual sites, and Monte Carlo box updates. Flexible harmonic angles and double precision are unsupported in this release. Systems requiring additional OpenMM force kernels need another backend.

## PME configurations
The default FP32 Cube path uses exact spectral pruning where supported. To select the benchmarked bounded spectral pruning mode, set OPENMM_CANN_PME_PRUNING=bounded before creating the Context. The implementation evaluates the charge and box dependent bound; the complete spectrum remains available via OPENMM_CANN_PME_PRUNING=off. Set the physical cutoff, PME error tolerance and barostat through OpenMM.

## Build from source
With CANN development tools loaded (ASCEND_HOME_PATH set), CMake, a C++17 compiler, setuptools, wheel, and OpenMM 8.6.1 installed, run:

    python -m pip wheel --no-build-isolation --no-deps . -w dist

The src/openmm directory implements OpenMM interfaces. src/cann manages device memory and Cube operations. src/kernels contains Ascend device kernels and their shared data structures. python/openmm_cann registers the packaged shared library.

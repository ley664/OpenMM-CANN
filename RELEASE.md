# Release 0.3.0rc1

See [README.md](README.md) for the supported toolchain, installation instructions and PME settings.

Build the source distribution with the OpenMM build dependencies installed, then build the wheel from that archive:

    python -c "from setuptools.build_meta import build_sdist; print(build_sdist('dist'))"
    python -m pip wheel --no-build-isolation --no-deps dist/openmm_cann-0.3.0rc1.tar.gz -w dist

The wheel targets CPython 3.12 on Linux AArch64 with CANN 9.2.1 and OpenMM 8.6.1. Source distributions contain the plugin and build files. Benchmark inputs and measurement logs are maintained separately.

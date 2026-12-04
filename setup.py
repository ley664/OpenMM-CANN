"""Build the host plugin and its embedded dav-2201 device kernels with CMake."""
import os
import subprocess
from pathlib import Path

import openmm
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildPlugin(build_ext):
    def build_extension(self, ext):
        source = Path(__file__).resolve().parent
        build = Path(self.build_temp).resolve()
        destination = Path(self.build_lib).resolve()
        openmm_root = Path(openmm.__file__).resolve().parent.parent / "OpenMM.libs"
        cann_root = Path(os.environ["ASCEND_HOME_PATH"]) / "aarch64-linux"
        subprocess.run([
            "cmake", "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
            f"-DOPENMM_ROOT={openmm_root}", f"-DCANN_ROOT={cann_root}",
            f"-DCMAKE_INSTALL_PREFIX={destination}",
        ], check=True)
        subprocess.run(["cmake", "--build", str(build), "-j2"], check=True)
        subprocess.run(["cmake", "--install", str(build)], check=True)


setup(package_dir={"": "python"}, packages=["openmm_cann"], ext_modules=[Extension("openmm_cann.lib.OpenMMCANN", [])],
      cmdclass={"build_ext": BuildPlugin})

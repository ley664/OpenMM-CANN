"""Register the packaged CANN platform in this OpenMM process."""
from pathlib import Path
from openmm import Platform

Platform.loadPluginLibrary(str(Path(__file__).parent / "lib" / "libOpenMMCANN.so"))

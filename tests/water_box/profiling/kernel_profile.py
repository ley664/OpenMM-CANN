"""Report CUPTI kernel durations separately from Python call wall times."""
import ctypes
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path


def category(name):
    if name.startswith("integrateLangevinMiddle"):
        return "Langevin integration updates"
    if name in {"findBlockBounds", "computeSortKeys", "sortBoxData", "findBlocksWithInteractions"}:
        return "Neighbor list checks, bounds and interaction search"
    if name in {"computeKineticEnergy", "gridEvaluateEnergy", "reduceEnergy", "addEnergy"}:
        return "Dedicated energy kernels"
    if name.startswith("applySettle"):
        return "SETTLE constraints"
    if name in {"computeNonbonded", "computeBondedForces"}:
        return "Bonded and nonbonded interactions (force/energy shared)"
    if "regular_fft" in name or name in {"gridSpreadCharge", "reciprocalConvolution", "gridInterpolateForce"}:
        return "PME grid and FFT (shared work)"
    return "Other kernels (including sort and RNG)"


def cpu_category(symbol):
    name = symbol.lower()
    for group, keys in (
        ("Neighbor list", ("neighborlist",)),
        ("SETTLE and constraints", ("settle", "constraint")),
        ("Dedicated energy", ("kineticenergy", "reduceenergy")),
        ("PME and FFT", ("pme", "pocketfft", "fft")),
        ("Langevin integration", ("langevin",)),
        ("Bonded and nonbonded interactions", ("nonbonded", "bondforce", "lennardjones", "coulomb")),
    ):
        if any(key in name for key in keys):
            return group
    return "Other or unresolved instructions"


@contextmanager
def cpu_profile(output, report):
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("cpu_profile.so")))
        if lib.start_cpu_samples() != 0:
            raise RuntimeError("CPU sampling timer unavailable")
    except (OSError, RuntimeError) as error:
        report(f"CPU samples unavailable: {error}")
        yield
        return
    try:
        yield
    finally:
        path = output / "cpu-samples.tsv"
        lost = lib.finish_cpu_samples(os.fsencode(path))
        if lost < 0:
            report("CPU sample output failed.")
        else:
            counts = defaultdict(int)
            for line in path.read_text().splitlines():
                count, library, symbol = line.split("\t", 2)
                counts[cpu_category(symbol)] += int(count)
            total = sum(counts.values())
            report(f"CPU sampled instructions: {total} samples (statistical, not wall time)")
            for group, count in sorted(counts.items(), key=lambda item: -item[1]):
                report(f"  {count:8d} samples  {count/total:7.2%}  {group}")
            report(f"CPU samples by instruction (samples, library, symbol): {path}; hash drops: {lost}")


@contextmanager
def kernel_profile(platform, output, report):
    if platform == "CPU" and os.environ.get("OPENMM_KERNEL_PROFILE", "1") != "0":
        with cpu_profile(output, report):
            yield
        return
    lib = None
    if platform == "CUDA" and os.environ.get("OPENMM_KERNEL_PROFILE", "1") != "0":
        try:
            lib = ctypes.CDLL(str(Path(__file__).with_name("cuda_profile.so")))
            lib.start_profile.restype = ctypes.c_char_p
            error = lib.start_profile()
            if error:
                raise RuntimeError(error.decode())
        except (OSError, RuntimeError) as error:
            lib = None
            report(f"CUDA kernel timing unavailable: {error}")
    if lib is None:
        report("Device kernel timing unavailable for this run; neighbor list time unmeasured.")
    try:
        yield
    finally:
        if lib is not None:
            path = output / "cuda-kernels.tsv"
            dropped = lib.finish_profile(os.fsencode(path))
            if dropped < 0:
                report("CUPTI could not finish collecting kernel timings.")
            else:
                totals = defaultdict(int)
                for line in path.read_text().splitlines():
                    ns, calls, name = line.split("\t", 2)
                    totals[category(name)] += int(ns)
                duration = sum(totals.values())
                report(f"CUDA kernel duration sum (streams can overlap): {duration / 1e9:.6f} s")
                for group, ns in sorted(totals.items(), key=lambda item: -item[1]):
                    report(f"  {ns / 1e9:12.6f} s  {ns / max(duration, 1):7.2%}  {group}")
                report(f"Per kernel (duration_ns, launches, name): {path}; lost records: {dropped}")

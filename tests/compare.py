"""Exercise both logical devices against OpenMM's CPU implementation."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import openmm as mm
from openmm import unit

def sample(name, steps, device):
    system = mm.System()
    for mass in (12, 12):
        system.addParticle(mass)
    bonds = mm.HarmonicBondForce()
    bonds.addBond(0, 1, 0.15, 1000)
    system.addForce(bonds)
    integrator = mm.VerletIntegrator(0.001)
    platform = mm.Platform.getPlatformByName(name)
    props = {"DeviceIndex":str(device)} if name == "CANN" else {"Threads":"1"}
    context = mm.Context(system, integrator, platform, props)
    context.setPositions([(0,0,0), (0.16,0,0)])
    context.setVelocities([(0,0,0), (0,0,0)])
    frames = []
    start = perf_counter()
    for i in range(steps+1):
        state = context.getState(getPositions=True, getForces=True, getEnergy=True)
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).flatten()
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer).flatten()
        energies = [q.value_in_unit(unit.kilojoule_per_mole) for q in
                    (state.getPotentialEnergy(), state.getKineticEnergy())]
        frames.append(np.r_[positions, forces, energies])
        if i < steps:
            integrator.step(1)
    print(name, device, steps, "steps with state readout (s):", round(perf_counter()-start, 4))
    assert context.getStepCount()==steps
    return np.asarray(frames)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--devices", nargs="+", type=int, default=[0,1])
    args = parser.parse_args()
    if args.library:
        mm.Platform.loadPluginLibrary(str(args.library.resolve()))
    else:
        import openmm_cann
    cpu = sample("CPU", args.steps, 0)
    for device in args.devices:
        npu = sample("CANN", args.steps, device)
        np.testing.assert_allclose(npu[0,6:12], [10,0,0,-10,0,0], atol=2e-5)
        np.testing.assert_allclose(npu[0,12], 0.05, atol=1e-6)
        errors = np.max(np.abs(npu-cpu), axis=0)
        print("max |NPU-CPU|: position, force, potential, kinetic:",
              errors[:6].max(), errors[6:12].max(), *errors[12:])
        for cols, tol in [(slice(0,6), 1e-5), (slice(6,12), 0.01), (slice(12,14), 1e-4)]:
            np.testing.assert_allclose(npu[:,cols], cpu[:,cols], rtol=0, atol=tol)
    print("PASS")

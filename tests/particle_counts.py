"""Compare a chain in one HarmonicBondForce to Reference, including shared atoms."""
import argparse

import numpy as np
import openmm as mm
from openmm import unit


def sample(count, platform_name):
    masses = 12.0 + np.arange(count)
    system = mm.System()
    bonds = mm.HarmonicBondForce()
    for mass in masses:
        system.addParticle(float(mass))
    for i in range(count - 1):
        bonds.addBond(i, i + 1, 0.15, 500)
    system.addForce(bonds)

    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform_name))
    positions = np.zeros((count, 3))
    positions[:, 1] = 0.16 * np.arange(count)
    velocities = np.zeros_like(positions)
    velocities[:, 0] = 0.03
    context.setPositions(positions)
    context.setVelocities(velocities)

    def snapshot():
        state = context.getState(positions=True, velocities=True, forces=True, energy=True)
        return (
            state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
            state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole),
        )

    initial = snapshot()
    expected = np.zeros_like(positions)
    expected[:-1, 1] += 5
    expected[1:, 1] -= 5
    np.testing.assert_allclose(initial[2], expected, atol=3e-4)
    np.testing.assert_allclose(initial[3], 0.025 * (count - 1), atol=2e-5)
    if count > 1:
        last = count - 2
        bonds.setBondParameters(last, last, last + 1, 0.14, 600)
        bonds.updateParametersInContext(context)
    integrator.step(3)
    final = snapshot()
    saved = context.createCheckpoint()
    integrator.step(1)
    context.loadCheckpoint(saved)
    assert context.getStepCount() == 3
    for actual, wanted in zip(snapshot(), final):
        np.testing.assert_allclose(actual, wanted, atol=1e-7, rtol=0)
    return initial, final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    if not args.reference_only:
        import openmm_cann
    for count in (1, 2, 20):
        reference = sample(count, "Reference")
        if not args.reference_only:
            for result, baseline in zip(sample(count, "CANN"), reference):
                for actual, expected, tolerance in zip(result, baseline,
                                                        (2e-6, 2e-5, 3e-4, 2e-5, 2e-5)):
                    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=1e-5)
        print(count, "particles passed", "Reference" if args.reference_only else "CANN vs Reference")

"""Exercise the device-resident candidate list across position and box updates."""
import numpy as np
import openmm as mm
from openmm import unit

def evaluate(platform):
    system = mm.System()
    force = mm.NonbondedForce()
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.setCutoffDistance(0.85)
    system.addForce(force)
    count = 125
    for i in range(count):
        system.addParticle(12)
        force.addParticle((i % 3 - 1)*0.1, 0.2, 0.03)
    force.addException(0, 124, 0.012, 0.2, 0.02)
    box = np.diag([3., 3., 3.])
    system.setDefaultPeriodicBoxVectors(*box)
    integrator = mm.VerletIntegrator(.001)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform))
    pos = np.indices((5, 5, 5)).reshape(3, -1).T.astype(float)*0.57
    def frame():
        ctx.setPositions(pos)
        state = ctx.getState(forces=True, energy=True)
        return (state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer),
                state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    frames = [frame()]
    pos[21, 0] += 0.03
    frames.append(frame())
    pos[21, 1] += 0.39
    frames.append(frame())
    for shear, length in [(0, 3.2), (0.2, 3.2), (0, 3.0)]:
        box[1, 0] = shear
        box[0, 0] = length
        ctx.setPeriodicBoxVectors(*box)
        frames.append(frame())
    return frames

if __name__ == "__main__":
    import openmm_cann
    for actual, expected in zip(evaluate("CANN"), evaluate("Reference")):
        for observed, reference in zip(actual, expected):
            np.testing.assert_allclose(observed, reference, rtol=3e-4, atol=2e-3)
    print("Neighbor list: reuse, displacement, exception and box changes PASS")

"""Check the installed CANN plugin, or pass the path to a freshly built plugin."""
import sys
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

ENERGY = unit.kilojoule_per_mole
FORCE = ENERGY / unit.nanometer
POSITIONS = [(0.2, 0.1, 0.1), (0.5, 0.4, 0.3), (1.88, 0.1, 0.18), (1.1, 0.5, 0.6)]


def make_system(method):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(2,0,0), mm.Vec3(.1,2,0), mm.Vec3(.2,.1,2))
    force = mm.NonbondedForce()
    force.setNonbondedMethod(method)
    force.setCutoffDistance(.85)
    force.setUseSwitchingFunction(True)
    force.setSwitchingDistance(.7)
    force.setReciprocalSpaceForceGroup(1)
    if method == force.PME:
        force.setPMEParameters(3.5, 16, 17, 18)
    for q in (.2, -.4, .1, .35):
        system.addParticle(12)
        force.addParticle(q, .24, .18)
    force.addException(1, 0, -.04, .25, .02)
    system.addForce(force)
    return system, force


def sample(platform, method):
    system, force = make_system(method)
    integrator = mm.LangevinMiddleIntegrator(0, 0, .001)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform))
    ctx.setPositions(POSITIONS)
    ctx.setVelocities([(0.01, .02, -.01)] * len(POSITIONS))
    frames = []
    for mask in (1, 2, 3):
        state = ctx.getState(forces=True, energy=True, groups=mask)
        frames.append(state.getForces(asNumpy=True).value_in_unit(FORCE))
        frames.append(state.getPotentialEnergy().value_in_unit(ENERGY))
    force.setParticleParameters(2, .23, .25, .24)
    force.updateParametersInContext(ctx)
    integrator.step(3)
    state = ctx.getState(positions=True, velocities=True, energy=True)
    frames.extend((state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                   state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond),
                   state.getKineticEnergy().value_in_unit(ENERGY)))
    return frames


def thermal_trajectory(seed):
    system = mm.System()
    for _ in range(128):
        system.addParticle(12)
    integrator = mm.LangevinMiddleIntegrator(300, 10, .002)
    integrator.setRandomNumberSeed(seed)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("CANN"))
    ctx.setPositions(np.zeros((128, 3)))
    ctx.setVelocities(np.zeros((128, 3)))
    integrator.step(100)
    checkpoint = ctx.createCheckpoint()
    def velocities():
        return ctx.getState(velocities=True).getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer/unit.picosecond)
    integrator.step(1)
    expected = velocities()
    # Restore into a new Context, even when OpenMM picked a fresh random seed.
    del ctx, integrator
    integrator = mm.LangevinMiddleIntegrator(300, 10, .002)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("CANN"))
    ctx.loadCheckpoint(checkpoint)
    integrator.step(1)
    np.testing.assert_array_equal(velocities(), expected)
    return expected


if __name__ == "__main__":
    if len(sys.argv) == 2:
        mm.Platform.loadPluginLibrary(str(Path(sys.argv[1]).resolve()))
    else:
        import openmm_cann
    for name in ("NoCutoff", "CutoffNonPeriodic", "CutoffPeriodic", "PME"):
        method = getattr(mm.NonbondedForce, name)
        reference = sample("Reference", method)
        actual = sample("CANN", method)
        for result, expected in zip(actual, reference):
            np.testing.assert_allclose(result, expected, rtol=2e-4, atol=2e-3)
        print(name, "PASS", flush=True)
    thermal_trajectory(0)
    first = thermal_trajectory(17)
    np.testing.assert_array_equal(first, thermal_trajectory(17))
    assert not np.array_equal(first, thermal_trajectory(18))
    np.testing.assert_allclose(np.var(first), .008314462618*300/12*(1-np.exp(-4.04)), rtol=.25)
    print("LangevinMiddle: thermal variance, seed and checkpoint PASS")

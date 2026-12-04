"""Cover grouped forces, state replacement, checkpointing and batched stepping."""
import argparse
import numpy as np

import openmm as mm
from openmm import unit
import openmm_cann

def make_context(device):
    system = mm.System()
    for mass in (12, 24):
        system.addParticle(mass)
    for group in (0, 1):
        bond = mm.HarmonicBondForce()
        bond.addBond(group, 1-group, 0.15, 500)
        bond.setForceGroup(group)
        system.addForce(bond)
    integrator = mm.VerletIntegrator(0.001)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("CANN"),
                     {"DeviceIndex": str(device)})
    ctx.setPositions([(0,0,0), (0,0.16,0)])
    ctx.setVelocities([(0,0,0), (0,0,0)])
    return ctx, integrator

def snapshot(ctx):
    state = ctx.getState(getPositions=True, getVelocities=True, getEnergy=True)
    return np.r_[state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).flatten(),
                 state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond).flatten(),
                 state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                 state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)]

def verify(ctx, integrator):
    for groups, fraction in [(1,0.5), (2,0.5), (3,1), (0,0)]:
        state = ctx.getState(getForces=True, getEnergy=True, groups=groups)
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
        np.testing.assert_allclose(forces, np.array([[0,10,0],[0,-10,0]])*fraction, atol=2e-5)
        np.testing.assert_allclose(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                                   0.05*fraction, atol=1e-6)
    integrator.step(10)
    saved = ctx.createCheckpoint()
    integrator.step(25)
    expected = snapshot(ctx)
    ctx.setPositions([(1,1,1),(1.1,1.1,1.1)])
    ctx.setVelocities([(1,1,1),(-1,-1,-1)])
    ctx.loadCheckpoint(saved)
    assert ctx.getStepCount() == 10
    integrator.step(25)
    np.testing.assert_array_equal(snapshot(ctx), expected)
    print("group masks, reversed bond, checkpoint continuation: PASS")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, help="Profiler workload: one readout after N steps")
    args = parser.parse_args()
    ctx, integrator = make_context(args.device)
    if args.batch is None:
        verify(ctx,integrator)
    else:
        integrator.step(args.batch)
        snapshot(ctx)
        assert ctx.getStepCount() == args.batch

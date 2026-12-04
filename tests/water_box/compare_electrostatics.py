"""Compare CANN Ewald and PME on identical coordinates and periodic boxes."""
import argparse
import csv
from pathlib import Path

import numpy as np
import openmm as mm
import openmm_cann
from openmm import app, unit

ENERGY = unit.kilojoule_per_mole
FORCE = ENERGY/unit.nanometer


def evaluate(root, platform, method, frames):
    top = app.PDBxFile(str(root/"topology.cif")).topology
    system = app.ForceField(str(root/"tip4p-ice.xml")).createSystem(
        top, nonbondedMethod=method, nonbondedCutoff=0.85*unit.nanometer,
        rigidWater=True, ewaldErrorTolerance=1e-5)
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setReciprocalSpaceForceGroup(1)
    integrator = mm.VerletIntegrator(.002)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform))
    values = []
    for box, pos in frames:
        ctx.setPeriodicBoxVectors(*box)
        ctx.setPositions(pos)
        observation = {}
        for label, mask in [('total', 3), ('reciprocal', 2)]:
            state = ctx.getState(energy=True, forces=True, groups=mask)
            observation[label] = (state.getPotentialEnergy().value_in_unit(ENERGY),
                                  state.getForces(asNumpy=True).value_in_unit(FORCE))
        values.append(observation)
    return values


def compare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('states', type=Path, nargs='+')
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    frames = []
    for path in args.states:
        state = mm.XmlSerializer.deserialize(path.read_text())
        frames.append((state.getPeriodicBoxVectors(asNumpy=True), state.getPositions(asNumpy=True)))
    # Return to the initial box after visiting both NPT end states. Reusing the
    # same Context exercises weight invalidation in both directions.
    frames.append(frames[0])
    root = Path(__file__).resolve().parent
    results = {}
    for label, platform, method in [('reference', 'Reference', app.Ewald),
                                    ('ewald', 'CANN', app.Ewald), ('pme', 'CANN', app.PME)]:
        result = evaluate(root, platform, method, frames)
        for component in ('total', 'reciprocal'):
            initial_energy, initial_force = result[0][component]
            restored_energy, restored_force = result[-1][component]
            np.testing.assert_allclose(restored_force, initial_force, rtol=2e-6, atol=2e-3)
            np.testing.assert_allclose(restored_energy, initial_energy, rtol=0, atol=.02)
        results[label] = result
    with args.csv.open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['frame','method','component','relative_force_l2','force_rmse_kJ_mol_nm',
                         'energy_delta_kJ_mol','max_force_component_error_kJ_mol_nm'])
        for index, path in enumerate(args.states):
            for method in ('ewald', 'pme'):
                for component, (energy, forces) in results[method][index].items():
                    ref_energy, ref_forces = results['reference'][index][component]
                    diff = forces-ref_forces
                    assert np.isfinite(diff).all() and np.isfinite(energy)
                    writer.writerow([str(path),method,component,np.linalg.norm(diff)/np.linalg.norm(ref_forces),
                                     np.sqrt(np.mean(diff**2)),energy-ref_energy,np.max(abs(diff))])


if __name__ == '__main__':
    compare()

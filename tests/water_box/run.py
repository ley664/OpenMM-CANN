from time import perf_counter

started = perf_counter()

from datetime import timedelta
from pathlib import Path

from profiling.kernel_profile import kernel_profile
from profiling.resource_monitor import ResourceMonitor, run_report, timed_stage

import openmm as mm
from openmm import app, unit


# 读取体系和第 0 步状态。state.xml 的坐标来自能量最小化后的 em.gro。
inputs = Path(__file__).resolve().parent
topology = app.PDBxFile(str(inputs / "topology.cif")).topology
topology_loaded = perf_counter()
forcefield = app.ForceField(str(inputs / "tip4p-ice.xml"))
system = forcefield.createSystem(
    topology, 
    nonbondedMethod=app.PME, 
    nonbondedCutoff=0.85 * unit.nanometer,
    rigidWater=True, 
    ewaldErrorTolerance=1e-5,
)
system_built = perf_counter()
state = mm.XmlSerializer.deserialize((inputs / "state.xml").read_text())

state_loaded = perf_counter()

# 260 K、1.01325 bar。XY 等比缩放，Z 独立缩放，每 25 步尝试一次。
temperature = 260 * unit.kelvin
barostat = mm.MonteCarloMembraneBarostat(
    1.01325 * unit.bar, 
    0 * unit.bar * unit.nanometer, temperature,
    mm.MonteCarloMembraneBarostat.XYIsotropic,
    mm.MonteCarloMembraneBarostat.ZFree, 
    25,
)
system.addForce(barostat)
step_fs = 2
integrator = mm.LangevinMiddleIntegrator(
    temperature, 
    5 / unit.picosecond, 
    step_fs * unit.femtoseconds,
)

# 从冰水共存构型开始，使用原例程的初始速度和周期盒。
cuda = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(topology, system, integrator, cuda, {"Precision": "mixed"})
simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
simulation.context.setPositions(state.getPositions())
simulation.context.setVelocities(state.getVelocities())

platform = simulation.context.getPlatform()
device = platform.getPropertyValue(simulation.context, "DeviceIndex")
precision = platform.getPropertyValue(simulation.context, "Precision")
platform_info = f"{platform.getName()} (GPU {device}, {precision} precision)"
if "DeviceName" in platform.getPropertyNames():
    platform_info += f" - {platform.getPropertyValue(simulation.context, 'DeviceName')}"

# 每 500 步取能量并写 CSV，每 10000 步取坐标并写 XTC。
output = Path("production")
run_number = 1
while True:
    try:
        output.mkdir()
        break
    except FileExistsError:
        run_number += 1
        output = Path(f"production-{run_number}")
timing_dir = output / "timing"
timing_dir.mkdir()
with run_report(timing_dir / "run.log") as report:
    report(f"OpenMM platform: {platform_info}")
    report(f"Output directory: {output.resolve()}")
    report(f"Timing reports: {timing_dir.resolve()}")
    trajectory = app.XTCReporter(str(output / "md.xtc"), 10_000)
    log = app.StateDataReporter(
        str(output / "md.csv"), 500, step=True, time=True, potentialEnergy=True,
        kineticEnergy=True, temperature=True, volume=True,
    )
    total_steps = 25_000_000  # 50 ns
    step_ns = step_fs * 1e-6
    md_started = last_update = perf_counter()
    measured = dict(step=0.0, energy=0.0, csv=0.0, xtc=0.0, save=0.0)

    try:
        with kernel_profile(platform.getName(), timing_dir, report), ResourceMonitor(platform.getName(), emit=report):
            while simulation.currentStep < total_steps:
                with timed_stage(measured, "step"):
                    simulation.step(min(500, total_steps - simulation.currentStep))
                step = simulation.currentStep
                with timed_stage(measured, "energy"):
                    frame = simulation.context.getState(energy=True)

                if step % 500 == 0:
                    with timed_stage(measured, "csv"):
                        log.report(simulation, frame)

                if step % 10_000 == 0:
                    with timed_stage(measured, "xtc"):
                        coordinates = simulation.context.getState(positions=True, enforcePeriodicBox=True)
                        trajectory.report(simulation, coordinates)

                now = perf_counter()
                if now - last_update >= 30 or step == total_steps:
                    elapsed = now - md_started
                    eta = elapsed * (total_steps - step) / step
                    speed = step * step_ns * 86400 / elapsed
                    report(f"{step:,}/{total_steps:,} steps ({step / total_steps:.2%}) | "
                          f"Simulated {step * step_ns:.3f} ns | {speed:.1f} ns/day | "
                          f"Elapsed {timedelta(seconds=int(now - started))} | "
                          f"Remaining {timedelta(seconds=round(eta))}")
                    last_update = now

        with timed_stage(measured, "save"):
            simulation.saveState(str(output / "final-state.xml"))
    finally:
        finished = perf_counter()
        total = finished - started
        timings = {
            "Startup and topology loading": topology_loaded - started,
            "System construction": system_built - topology_loaded,
            "Initial state loading": state_loaded - system_built,
            "Platform and output setup": md_started - state_loaded,
            "simulation.step (wall, includes forces and internal energy requests)": measured["step"],
            "Explicit energy query and synchronization (wall)": measured["energy"],
            "Thermodynamic reporting and CSV output": measured["csv"],
            "Coordinate retrieval and XTC output": measured["xtc"],
            "Loop overhead and progress reporting": finished - md_started - sum(measured.values()),
            "Final state output": measured["save"],
        }
        report(f"Run summary | OpenMM platform: {platform_info}")
        report(f"Total wall time: {total:.3f} s. Stages ranked by wall time:")
        for stage, seconds in sorted(timings.items(), key=lambda item: item[1], reverse=True):
            report(f"  {seconds:12.6f} s  {seconds / total:7.2%}  {stage}")

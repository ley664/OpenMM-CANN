# 构建和分发

## 接收方安装

本版 wheel 适用于 Linux AArch64、CPython 3.12、OpenMM 8.6.1，已在 openEuler、CANN 9.2.1 和 Ascend A3 上验证。接收方需要可用的驱动、逻辑设备，以及动态链接器能找到的 CANN 运行库。同型号容器之间可以传递 wheel，无需复制项目的 build、stage 或虚拟环境。不同驱动、CANN 版本和架构需要重新验证。

    python -m pip install ./openmm_cann-0.2.0-cp312-cp312-linux_aarch64.whl
    python -c "import openmm, openmm_cann; print(openmm.Platform.getPlatformByName('CANN').getName())"

在模型脚本中导入 openmm_cann，然后创建 Context：

    platform = openmm.Platform.getPlatformByName("CANN")
    context = openmm.Context(system, integrator, platform, {"DeviceIndex": "0"})

## 开发者构建新版本

1. 修改 pyproject.toml 的 project.version，并同步更新发布说明中的文件名。
2. 在已装 OpenMM 8.6.1、setuptools、wheel 的构建环境中，确认 ASCEND_HOME_PATH 指向 CANN 开发工具包。需要 CMake、C++17 编译器与 BiSheng。
3. 在源码根目录执行以下命令。先生成源码归档，再从该归档构建 wheel，以验证归档包含了编译所需的全部文件。

    source /home/naie/work/.venv-openmm/bin/activate
    cd /home/naie/work/project/openmm-cann
    mkdir -p dist
    archive=$(python -c 'from setuptools.build_meta import build_sdist; print(build_sdist("dist"))' | tail -1)
    python -m pip wheel --no-index --no-deps --no-build-isolation -w dist "dist/$archive"

4. 在匹配的验证环境中安装新 wheel，运行 tests/nonbonded_langevin.py 验证计算结果。
5. 向同事交付对应版本的 .whl、兼容性说明和 SHA256 校验值。需要审阅或重新编译时附上同版 .tar.gz。内部包仓库可上传这两个同版文件；按组织提供的仓库地址和凭据执行。通用 linux_aarch64 wheel 的系统依赖和平台标签需要按目标公共仓库的规则另行处理。

## 正确性检查

运行 tests/nonbonded_langevin.py 对照 Reference，再用 tests/water_box/run_cann.py 验证水盒。

## TIP4P/Ice water box on Ascend

From the repository root, run the following commands with the plugin installed.
The water-box example defaults to direct Ewald for its orthorhombic box.
The membrane barostat attempts a box change every 25 steps.
Each run writes its trajectory data and timing log under a new production directory.

```bash
mkdir -p tests/water_box/run
cd tests/water_box/run
python ../run_cann.py --device 0 --steps 1000 --seed 173
OPENMM_CANN_PME_MODE=cube-fp32 python ../run_cann.py --electrostatics pme --device 0 --steps 1000 --seed 173
```

On one Ascend A3 logical device, the 3656-particle water box advanced at
6.65 ns/day with direct Ewald and 4.71 ns/day with Cube FP32 PME over 1000 steps
at 2 fs per step, measured inside `simulation.step()`.
Use `compare_electrostatics.py` with the initial and final state XML files
and `--csv <output.csv>` to compare forces and energies against OpenMM Reference Ewald.

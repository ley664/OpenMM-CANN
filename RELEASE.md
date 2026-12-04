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

4. 在匹配的验证环境中安装新 wheel，运行 tests/compare.py --devices 0 1；单设备环境使用 --devices 0。验证脚本从安装包加载插件，对每个设备逐步检查 1000 步 CPU 参考结果。
5. 向同事交付对应版本的 .whl、兼容性说明和 SHA256 校验值。需要审阅或重新编译时附上同版 .tar.gz。内部包仓库可上传这两个同版文件；按组织提供的仓库地址和凭据执行。通用 linux_aarch64 wheel 的系统依赖和平台标签需要按目标公共仓库的规则另行处理。

## 这次改了什么

0.2.0 将双粒子状态放入设备常驻内存，并将力和能量累加、半步动能及 Verlet 更新转移到 AI Vector Core。主机保留控制流、输入输出、时间元数据与验证逻辑。在对照测试外运行 python tests/resident.py 验证检查点和力分组。

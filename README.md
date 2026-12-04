# OpenMM CANN 双粒子插件

这是 OpenMM 8.6.1 的实验性计算后端。它给 OpenMM 注册 CANN 平台，并在 Ascend A3 上用 FP32 计算一条非周期谐振键的力、势能及两个粒子的 Verlet 时间步。每个 Context 使用一个逻辑设备。每个 Context 持有一份常驻设备的 DimerState。设备完成力清零、累加、势能求和、速度和位置更新、半步速度校正与动能归约。宿主负责提交、OpenMM 时间与步数元数据以及显式状态请求。当前实现适合读代码和验证算子，支持两个有质量的粒子，无约束和虚拟位点。

## 从一次调用开始读

在 Python 中执行 import openmm_cann 时，python/openmm_cann/__init__.py 加载包内的共享库。OpenMM 调用 src/openmm/Platform.cpp 末尾的 registerPlatforms，把 CANN 加入本进程的平台表。创建 Context 时，这个文件读取 DeviceIndex，分配与该 Context 同寿命的设备资源，并给 OpenMM 注册两种计算内核。

沿着「算一次键力」读下去：

1. src/openmm/DeviceState.cpp 的 Totals 在设备端清零本轮所需的力和能量。
2. src/openmm/HarmonicBond.cpp 提交粒子编号和键参数；src/kernels/dimer.asc 的 harmonic 直接读取常驻坐标，将两个方向的力与势能累加到设备状态。
3. src/openmm/Verlet.cpp 提交步长，设备内核 verlet 在原处更新速度和坐标。连续积分只提交工作；核函数参数属于发射参数，每步不拷贝状态数组。
4. OpenMM 请求动能时，measure 在设备上完成半步校正和归约；getState 只回读请求的数据。检查点也是显式读写边界。设备计算是异步的，Python 单步 API 墙钟耗时受排队和后续同步影响，设备核耗时应看 msprof。

结构布局在 src/kernels/packets.h，设备资源与读写边界在 src/cann/Device.cpp。

## 使用

安装和编译步骤见 [RELEASE.md](RELEASE.md)。在已有 OpenMM 双粒子体系的脚本中加载插件后，选择逻辑设备：

    import openmm
    import openmm_cann
    platform = openmm.Platform.getPlatformByName("CANN")
    context = openmm.Context(system, integrator, platform, {"DeviceIndex": "0"})

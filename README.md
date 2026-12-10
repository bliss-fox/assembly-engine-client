# Assembly Engine Client (装配引擎客户端)

独立、无业务耦合、本地优先（Local-First）的**真实机械装配与物理验真桌面客户端**。

打通 **L1 精确 B-Rep 几何与强类型 Port → L2 工业虚约束容错机构运动 → L3 轴向可装性与精确干涉核验 → L4 整机多体动力学（L4-A）与紧配合接触力学（L4-B）** 全链路。

## 仓库目录结构

```text
e:\assembly-engine-client\
├── apps/
│   └── desktop/          # 前台桌面进程：Tauri v2 原生壳 + React/TS + Three.js (WebGPU/WebGL2) 视口 & GPU ID-Buffer
├── native/
│   └── asm_kernel/       # 后台 C++20 内存内核 (nanobind -> asm_kernel.pyd)：
│                         # OCCT 7.9 在位编辑与拓扑继承 + Eigen SVD 降阶 + OndselSolver + Coal CCD + Project Chrono (L4-A)
├── packages/
│   └── engine/           # 后台 Python 3.12 编排层：
│                         # L0 STM 事务场景图 & 非破坏性修饰栈、强类型 Port/公差/K_6x6 刚度、AI 配对、OpenUSD、Newton/Drake (L4-B)
├── docs/
│   └── ARCHITECTURE.md   # 工程架构与技术选型设计基线（唯一架构真值文档）
└── tests/                # L0-L4 几何、虚约束降阶、在位编辑无 TNP 回归与物理验真基准测试
```

## 里程碑路线（M1 → M4）

- **M1**：双进程桌面底座（Tauri v2 + 共享内存二进制流 + GPU `ID-Buffer` 微秒级面/边拾取）+ L0/L1 外部 STEP 热重载、强类型 `Port` 磁吸快装与 5 类非破坏性在位轻量特征编辑（反推孔系配紧固件、避空开槽、引导倒角、面推拉偏置、过渡板原坯）
- **M2**：L2 `Eigen` QR/SVD 虚约束降阶 + 内存级 `OndselSolver` 机构联动 + L3 `Coal/OCCT` 扫掠包络、轴向插装走廊与螺纹/过盈工程白名单
- **M3**：L4-A `Project Chrono` 整机多体动力学、`ChLinkBushing` 静不定支承反力解算与电机 $\tau(t)-\omega(t)$ 动态工作点实时校核
- **M4**：L4-B `Port ROI` 局部高精度 SDF 提取 + `NVIDIA Newton` (GPU) / `MIT Drake` (CPU) 紧配合插装卡阻仿真与局域网重算力节点卸载

完整设计规范见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

# Assembly Engine Client (装配引擎客户端)

独立、无业务耦合、本地优先（Local-First）的**真实机械装配与物理验真桌面客户端**。

完整打通 **L0 事务场景图与非破坏性修饰栈 → L1 精确 B-Rep 几何与强类型 Port → L2 工业虚约束容错机构运动 → L3 轴向可装性与精确干涉核验 → L4-A 整机多体动力学 → L4-B 紧配合接触力学与 GPU 蒙特卡洛良率** 全链路。

---

## 仓库目录结构

```text
e:\assembly-engine-client\
├── apps/desktop/                 # 前台桌面进程：Tauri v2 原生壳 (src-tauri/) + React 19/TS + Three.js 视口
│   ├── src-tauri/                # Rust 原生壳：Seqlock 共享内存读 (shm.rs) + JobObject/退避自愈 & 随机 Token (sidecar.rs)
│   └── src/                      # WebGL2 工业 PBR 视口、32-bit GLSL3 flat ID-Buffer 拾取、L0-L4 模块化面板、时间轴与 τ-ω / F(z) 图表
├── native/asm_kernel/            # 后台 C++20 原生扩展源码 (CMake + nanobind -> asm_kernel.pyd)：
│                                 # 默认提供 Seqlock ShmWriter；通过 vcpkg 开关可选启用 OCCT 7.9 / Eigen / Ondsel / Coal / Chrono
├── packages/engine/src/assembly_engine/
│   ├── domain/                   # L0/L1 纯机械模型：Decimal 强类型 Port + K_6x6 刚度、ISO/GB 紧固件表、5 类在位修饰栈、L2/L3 契约
│   ├── kernel/                   # OCCT 7.9 (OCP) 精确 B-Rep 内核：STEP AP214/AP242 I/O、确定性特征提取、无 TNP Modified/Generated 继承
│   ├── l0/                       # STM 原子事务状态机（文档+几何缓存联合回滚/Undo/Redo/崩溃恢复）与 AssemblyWorkspace 编排
│   ├── l1/                       # 遵守红线的机械拓扑规则 Port 分类器（支持注入外部 ML hook）与 SE(3) 磁吸对齐求解器
│   ├── l2/                       # 刚体簇预降阶 + 列主元 QR/SVD 虚约束消解与冲突定位 + SE(3) 联动/拖拽/扫掠求解器
│   ├── l3/                       # 两级核验：原生 C++ FCL BVH 宽相/多帧代表扫掠/走廊 + OCCT 精确 mm³ 干涉与螺纹/压配白名单
│   ├── l4a/                      # OCCT 精确质量惯量 + 粘弹性 ChLinkBushing 静不定支承反力（含驱动力偏置力矩与 C_6x6 阻尼）+ 电机 τ-ω 校核
│   ├── l4b/                      # 严格惰性 Port ROI 3D 体素 SDF + NVIDIA Warp GPU / CPU 水弹性插装仿真 + 鉴权局域网算力卸载
│   ├── export/                   # 双向标准交付：Pixar OpenUSD (.usda，原型实例化) 导出 + 结构化 L0-L4 工程验真账单 (JSON)
│   └── ipc/                      # 双通道安全本地 IPC：Origin 白名单 + X-Asmk-Token RPC 控制通道 + Seqlock ASMK v1 共享内存流
├── scripts/                      # dev.py (一键启动)、check_env.py (环境体检)、build_native.ps1 (C++/Tauri 发布构建)
├── docs/ARCHITECTURE.md          # 工程架构与技术选型设计基线（唯一架构真值文档）
└── tests/                        # L0-L4 全链路自动化回归、物理验真与跨语言二进制协议基准测试
```

---

## 当前运行时后端说明（实际实现口径）

- **3D 视口**：当前使用 Three.js **WebGL2 PBR** 渲染管线 + **WebGL2 GLSL3 `flat` 32-bit RGBA ID-Buffer**（支持最多 4,095 实例 × 262,143 拓扑面/边，零平滑插值漂移）。
- **B-Rep / 运动学 / 碰撞 / 动力学运行时**：默认由 Python 3.12 编排层调用原生编译的 **OCCT 7.9 (`OCP`)**、**`python-fcl`**、**`scipy` QR/SVD**、**粘弹性 `ChLinkBushing` 静不定平衡** 及 **NVIDIA Warp GPU (`cuda:0` / CPU 回退)**；`native/asm_kernel` 在未配置 `vcpkg` 依赖时编译提供 Seqlock `ShmWriter`，配置 `vcpkg` 并开启对应 `-EnableOcct/-EnableEigen/-EnableCoal/-EnableChrono` 开关后可逐步启用 C++20 加速路径（`/health` 会如实汇报各项 `native_capabilities`）。
- **L1 语义分类**：内置确定性机械拓扑规则基线（`rule_heuristic`），预留 `PortClassifier(semantic_hook=...)` 扩展点接入外部 ML 语义模型，严格遵守零尺寸猜测红线。
- **本地与局域网安全**：本地 RPC 实施严格 `Origin` 白名单（无 `*` 通配）、每会话随机 `X-Asmk-Token` 鉴权、导出路径后缀与目录校验以及 `--allow-debug-crash` 调试开关；LAN 算力节点默认绑定 `127.0.0.1` 并支持 `--auth-token` 鉴权与并发 GPU 信号量限流。

---

## 里程碑交付状态（M1 → M4 全部完成）

- [x] **M1 — 双进程底座 + L0/L1 磁吸快装与在位编辑**：Tauri v2 原生壳 + Windows `mmap` Seqlock `ASMK v1` 协议 + 32-bit GLSL3 `flat` GPU `ID-Buffer` 面/边/Port 拾取；外部 STEP 导入与热重载、强类型 `Port` 磁吸快装（`F`/`R`）、5 类白名单在位编辑（含一键反推打孔配硬件实例化紧固件）、`STM` 文档+缓存联合原子回滚与 `OCCT Modified/Generated` 无 TNP 继承、标准 `STEP AP242` 导出。
- [x] **M2 — L2 虚约束容错机构求解 + L3 精确干涉与可装性**：列主元 QR/SVD 雅可比降阶（如双导轨四滑块 15 虚约束→1 DOF 零奇异矩阵，歪轨精准定位冲突零件对）、丝杠/同步带多圈相位耦合、3 标记居中副、硬限位与视口实时拖拽；原生 C++ FCL BVH 多帧代表扫掠包络与 OCCT 复核轴向插装走廊 + OCCT 精确 `mm³` 干涉体积 + 公称螺纹环形/过盈压配白名单。
- [x] **M3 — L4-A 整机机电多体动力学与电机扭矩实时校核**：OCCT 7.9 精确质量与任意轴 $3\times 3$ 惯量投影提取、粘弹性 `ChLinkBushing`（含 $\mathbf{C}_{6\times 6}$ 阻尼与驱动推力偏置倾覆力矩）静不定支承 3D 反力与悬臂末端弹性下垂 $(\Delta \mathbf{x}, \Delta \boldsymbol{\theta})$ 解算、底部仿真时间轴（零网格重传 `<5KB` 位姿流）、3D 视口动态反力矢量与实时联动电机 $\tau(t)-\omega(t)$ 工作点包络校核面板。
- [x] **M4 — L4-B 局部紧配合插装 + 局域网算力卸载 + 标准交付**：严格惰性 `Port ROI` 3D 体素 SDF 提取并直连 Warp 核函数采样、L4-A 悬臂弹性偏差边界注入、NVIDIA Warp GPU（`cuda:0` 延迟 JIT，无独显自动回退 CPU）水弹性接触插装与卡阻诊断、批量公差蒙特卡洛良率压测、带鉴权的局域网算力节点透明卸载，以及 Pixar `OpenUSD (.usda)` 原型实例化导出与全链路 L0–L4 结构化 JSON 验真账单交付。

---

## 快速开始

### 1. 环境体检
```powershell
.venv\Scripts\python.exe scripts\check_env.py
```

### 2. 启动本地工作台（含看门狗自愈微内核 + 3D 前端）
```powershell
.venv\Scripts\python.exe scripts\dev.py
```
启动后访问 `http://127.0.0.1:1420`（本地微内核监听 `http://127.0.0.1:18420`）。

### 3. （可选）启动局域网 GPU 重算力卸载节点（如本地工作站 / DGX）
```powershell
.venv\Scripts\python.exe -m assembly_engine.l4b.remote_offload --host 0.0.0.0 --port 18430 --auth-token "<shared-secret>"
```

### 4. 运行全量自动化测试与前端构建
```powershell
.venv\Scripts\pytest.exe -v
cd apps\desktop && npm run build
```

### 5. 原生 C++20 内核与 Tauri v2 Windows 安装包构建（需安装 MSVC 2022 + CMake/vcpkg + Rust）
```powershell
.\scripts\build_native.ps1 -BuildKernel -BuildDesktop
```

完整架构规范见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

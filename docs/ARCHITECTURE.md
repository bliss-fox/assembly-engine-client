# 真实装配引擎客户端 — 工程架构与技术选型设计书

> [!IMPORTANT]
> **核心架构原则**：以工程真值为第一性原则，彻底剥离 BOM/ERP/选型业务流与重型桌面 CAD 进程外壳；通过 **“现代轻量桌面外壳 + 内存级 C++20/Python 混合微内核”**，打通 **L1 精确 B-Rep 几何 → L2 虚约束容错机构运动 → L3 可装性与精确干涉 → L4 整机动力学与紧配合接触物理** 全链路。

---

## 1. 产品定位与核心工作流闭环

**装配引擎客户端（Assembly Engine Client）** 是一款面向机械与自动化装备工程的**独立、无业务耦合、本地优先（Local-First）桌面工作台**。它专注于解决传统 CAD（仅有纯代数配合、易报奇异矩阵、无真实物理过程）与游戏/机器人仿真器（仅有三角网格碰撞、丢失微米级公差与精确拓扑特征）之间的工程断层。

### 核心交互与工程闭环
1. **资产非破坏性接入**：导入标准件与加工件 `STEP (AP214/AP242)`，保持外部源文件引用链接，支持外部 CAD 修改后一键**热重载（Hot-Reload）**。
2. **精确特征提取 + AI `Port` 识别**：C++ `OCCT` 确定性提取平面、圆柱孔轴、孔组节距与沉头/螺纹特征；规则与 AI 模型自动打标强类型机械接口（`Port`），在 3D 视口生成磁吸锚点。
3. **3D 视口磁吸快装**：拖拽零件靠近时按 `Port` 类型兼容矩阵自动过滤与磁吸对齐，支持快捷键翻转朝向/步进旋转，毫秒级完成落位。
4. **在位轻量特征编辑（Modifier Stack）**：磁吸落位后，支持一键在对手件（如空白底板/转接板）上**反推打孔并自动实例化配齐紧固件阵列**，或进行避空开槽、引导倒角、厚度推拉微调，所有修改记录为非破坏性修饰栈。
5. **L1–L3 工程可行性核验**：自动完成冗余约束降阶求解、全行程扫掠包络碰撞检查、轴向插装退刀走廊检查及螺纹/过盈工程白名单豁免。
6. **L4 真实物理验真（先 L4-A 后 L4-B）**：
   - **L4-A 整机多体动力学**：基于 `Port` 六维接触刚度解算静不定导轨/轴承真实载荷分配、悬臂重力下垂与电机动态扭矩轨迹 $\tau(t) - \omega(t)$ 包络校核；
   - **L4-B 局部紧配合接触力学**：截取待插装 `Port` 局部感兴趣区域（ROI）生成高精度连续 SDF / 水弹性压力场，注入 L4-A 末端弹性偏差，验证轴孔/卡扣/螺纹插装是否楔死卡阻及峰值插装力 $F_{\max}$。
7. **双向标准交付**：导出包含在位编辑结果的精确 `STEP AP242` 总装/单件、用于下游协同的 `OpenUSD / glTF` 场景，以及结构化工程验真账单（JSON/报告）。

---

## 2. 双进程桌面客户端总体架构

客户端采用 **“轻量原生窗口渲染进程 + 内存级原生计算 Sidecar 进程”** 的双进程物理隔离架构，100% 离线运行于 Windows 本地，同时天然支持将重算力任务透明卸载至局域网算力节点（如本地 GPU 工作站 / DGX 服务器）。

```mermaid
flowchart LR
    subgraph Client["前台窗口进程：装配引擎客户端外壳 (Tauri v2)"]
        UI["React / TypeScript 工程工作台 (装配树 / 修饰栈 / 自由度表 / τ-ω 扭矩曲线)"]
        VP["Three.js (WebGPU 优先 / WebGL2 回退) 120FPS 工业 PBR 视口"]
        Pick["GPU 离屏 ID-Buffer (微秒级拾取精确 B-Rep 面 / 边 / Port)"]
    end

    subgraph Bridge["本地零延迟双通道 IPC"]
        RPC["控制通道 (Local Binary RPC): 几十字节动作事务指令"]
        SHM["数据通道 (Windows Shared Memory mmap): 零拷贝网格 & 每帧 ~5KB 位姿力学流"]
    end

    subgraph Kernel["后台计算进程：装配引擎本地内核 (Python 3.12 + C++20)"]
        STM["L0: STM 原子事务状态机 & 非破坏性 Modifier Stack"]
        CPP["C++20 asm_kernel.pyd (nanobind): OCCT 7.9 + Eigen SVD + OndselSolver + Coal + Chrono"]
        PY["Python 3.12 编排层: AI Port 语义分类 + OpenUSD + Newton (Warp GPU SDF) / Drake"]
    end

    UI <--> RPC <--> PY
    VP <--> SHM <--> CPP
    Pick --> VP
    PY <--> STM <--> CPP
```

### 关键桌面工程机制
* **零浏览器捆绑开销**：`Tauri v2` 直接复用 Windows 10/11 原生系统 `WebView2`（底层直通 DirectX 12），空壳体积极小，无 Electron 内存膨胀问题。
* **微秒级精确拓扑拾取**：C++ `OCCT` 离散网格时将 `brep_face_id` 与 `brep_edge_id` 直接编码进顶点缓冲区；前端通过离屏整数/颜色帧缓冲（ID-Buffer）在本地 GPU 1 微秒内拾取精确解析曲面、轴线与圆弧边，零跨进程射线等待。
* **硬件实例化与共享内存流**：同规格紧固件与标准件仅在显存驻留 1 份几何（`InstancedMesh`）；L2 拖动与 L4 物理仿真播放期间绝不重传网格，每帧仅通过共享内存刷新刚体位姿四元数与反力矢量数组。
* **永不闪退丢进度**：外部破面 STEP 引发的极端几何异常被严格隔离在后台计算进程；一旦后台异常退出，前台 UI 保持存活并在 0.2 秒内自动重启内核、回滚恢复至最近一次 `STM` 原子事务快照。

---

## 3. L0–L4 五层微内核详细设计

```mermaid
flowchart TD
    subgraph L0["L0 事务场景图与非破坏性修饰栈"]
        SG["Assembly Scene Graph IR (四重几何缓存 + 外部 STEP 热重载引用)"]
        MOD["非破坏性在位修饰栈 (Modifier Stack) + STM 原子事务回滚"]
    end

    subgraph L1["L1 精确几何、强类型 Port 与在位编辑层"]
        BRep["OCCT 7.9 + XCAF: 精确曲面/质心惯量提取 + TNaming 拓扑追踪"]
        Edit["5 类在位轻量特征算子 (反推孔系 / 避空切槽 / 引导倒角 / 面偏置 / 过渡板原坯)"]
        Port["强类型 Port (Decimal 零误差公差 + 六维刚度矩阵 K_6x6) & AI 语义配对"]
    end

    subgraph L2["L2 虚约束容错机构求解层"]
        SVD["约束图规范化合并 + Eigen QR/SVD 秩揭示雅可比降阶 (消灭奇异矩阵)"]
        MbD["内存级独立 C++ OndselSolver (含丝杠/同步带相位耦合、居中配合与行程硬限位)"]
    end

    subgraph L3["L3 可装性与两级精确干涉引擎"]
        Broad["第一级: Coal (HPP-FCL) BVH 全行程扫掠碰撞 (CCD) & 轴向插装走廊校验"]
        Narrow["第二级: OCCT Extrema/Common 精确干涉体积 (mm³) + 螺纹/压配工程白名单"]
    end

    subgraph L4["L4 双支路真实物理层 (先 L4-A 后 L4-B)"]
        L4A["L4-A 整机机电动力学: Project Chrono + ChLinkBushing 静不定载荷分配 + 电机扭矩校核"]
        L4B["L4-B 紧配合接触插装: 局部 Port ROI 高精度 SDF + NVIDIA Newton (GPU) / Drake (CPU)"]
    end

    L0 <--> L1 --> L2 --> L3 --> L4A -->|"注入末端弹性偏差 (Δx, Δθ)"| L4B
```

### 3.1 L0：事务场景图 IR、四重几何投影与无 TNP 修饰栈
1. **单零件四重几何按需投影（Multi-Fidelity Geometry Cache）**：
   - `ExactBRep`（`TopoDS_Shape`）：供 L1 精确测量、在位布尔编辑与 L3 窄相精确求交；
   - `VisualPickingMesh`（带拓扑面/边 ID 的受控弦高网格）：供客户端渲染与拾取；
   - `CollisionBVH`（凸分解与包围盒层次树）：供 L3 宽相扫掠与 L4-A 刚体限位碰撞；
   - `LocalPortSDF`（**严禁全局生成**，仅在触发 L4-B 时对目标接触副 `Port ROI` 局部包围盒按需生成微米级 SDF/水弹性场）。
2. **非破坏性修饰栈与外部 STEP 热重载**：
   - 工程存档记录 `SourceAssetRef (STEP 路径 + SHA256)` + `OrderedModifierOps[]`（参数化在位打孔/开槽/倒角指令序列）。外部 CAD 更新原零件 STEP 后，引擎自动重放修饰栈并在几何被破坏时显式告警。
3. **根治拓扑命名难题（TNP）**：
   - 装配约束**只绑定 `Port UUID`，严禁绑定瞬时 `Face Index`**。
   - 在位特征布尔运算在 C++ 内核直接挂接 `OCCT` 的 `BRepAlgoAPI_BooleanOperation::Modified() / Generated()` 演化映射，并叠加几何不变量指纹（局部法向、质心投影、曲率半径），在单次编辑事务内毫秒级完成存量 `Port` 原地继承。

### 3.2 L1：强类型 `Port` 磁吸快装、AI 分工红线与 5 类在位编辑白名单
> [!WARNING]
> **AI 与精确几何分工红线**：所有尺寸数值（孔径、轴径、节圆直径、平面度、深度、惯量）必须 **100% 由 C++ `OCCT` 确定性算法提取并用 `Decimal` 精确对齐公称规格**，严禁大模型猜测或插值任何几何尺寸；AI 模型仅负责对确定性特征集进行**工程语义分类（如区分电机止口法兰与导轨安装面）和装配配对拓扑推荐**。

* **在位轻量特征编辑严格限定 5 类白名单算子**（坚决不做 2D 草图器与自由曲面建模）：
  1. `HolePatternOp`：通孔、沉头孔、螺纹底孔、销钉孔（支持从已磁吸对手件 `Port` 一键反推投影并自动配齐标准螺钉/垫圈/销钉）；
  2. `CutoutSlotOp`：联轴器/电机轴伸避空孔、腰型调节槽、局部干涉让位切除；
  3. `ChamferFilletOp`：孔口与轴端引导倒角（直接服务于 L4-B 紧配合插装导向）、应力释放圆角；
  4. `FaceOffsetOp`：连接板厚度推拉、垫块高度补偿、轴类端面伸缩；
  5. `StockBridgeOp`：在两个待连接 `Port` 之间快速生成标准矩形过渡板/垫片/轴套原坯。
* **`Port` 内建六维物理刚度属性**：每个 `Port` 除了几何基准坐标系与公差带外，携带可选的六维接触刚度与阻尼矩阵 $(\mathbf{K}_{6\times 6}, \mathbf{C}_{6\times 6})$，打通 L2 运动学与 L4-A 静不定动力学。

### 3.3 L2：工业虚约束容错与内存级多体运动学
* **前置约束图降阶器（C++ `Eigen`）**：将零散面/轴配合合并为标准运动副，对闭环与并联支链雅可比矩阵执行 **列主元 QR / SVD 秩揭示分解**——几何公差内自洽的虚约束（如双平行直线导轨四滑块）自动降阶放行；几何矛盾的过约束直接精确定位冲突零件对报错，彻底终结大装配 `Singular Matrix Error`。
* **内存级 `OndselSolver` 直连**：将独立 C++17 `OndselSolver` 库直接编入 `asm_kernel.pyd`（无需安装或启动 FreeCAD），内置刚体/柔性子装配（`Flexible Subassembly`）、行程硬限位（`[min, max]`）、丝杠导程耦合、齿轮比及同步带相位耦合。

### 3.4 L3：两级精确干涉与轴向可装性核验
1. **宽相与连续扫掠（`Coal` / 原 `HPP-FCL`）**：微秒级校验机构在 `0% → 100%` 全行程运动包络中的扫掠碰撞，以及零件沿安装轴向退刀/插入走廊（Insertion Corridor）是否存在物理阻挡。
2. **窄相精确 B-Rep 核验与工程白名单（`OCCT`）**：仅对宽相筛出距离 `< ε` 的候选对调用 `BRepExtrema_DistShapeShape` / `BRepAlgoAPI_Common` 计算精确最小间隙与 `mm³` 级干涉体积；自动对照 `Port` 连接表豁免合法的公称螺纹啮合（如 M6 螺钉与 M6 底孔重叠体积）及设计过盈压配对。

### 3.5 L4：双支路真实物理层（先 L4-A，后 L4-B）
* **第一优先级落地 — L4-A 整机机电多体动力学（`Project Chrono` + `Chrono::Cascade`）**：
  - 在 C++ 内存内将 `OCCT` 的 `TopoDS_Shape` 零拷贝直传给 `Chrono` 提取精确质量与惯量张量；
  - **静不定结构真实受力解法**：主驱动副映射为 `ChLinkMotor*` / 标准运动副，并联冗余支承（多滑块、双轴承座、多螺栓法兰）自动依据 `Port` 的 $(\mathbf{K}_{6\times 6}, \mathbf{C}_{6\times 6})$ 编译为 **`ChLinkBushing` 六维柔性力元**，结合非光滑接触（`ChSystemNSC` 干摩擦与硬限位），一次性算出各滑块/轴承真实倾覆载荷、悬臂末端弹性位姿偏差 $(\Delta \mathbf{x}, \Delta \boldsymbol{\theta})$，以及驱动电机全周期动态扭矩轨迹 $\tau(t) - \omega(t)$。
* **第二阶段无缝接入 — L4-B 局部紧配合接触插装（`NVIDIA Newton` / `MIT Drake`）**：
  - 仅截取目标配合副 `Port ROI`（例如 `30×30×50 mm` 局部轴孔端面区域）生成高分辨率 SDF / 水弹性压力网格；
  - 将 L4-A 算出的真实末端下垂偏差 $(\Delta \mathbf{x}, \Delta \boldsymbol{\theta})$ 与浮动夹爪/机构柔度作为初始边界条件输入：本机具备 NVIDIA GPU 时优先走 **`Newton (Warp)` GPU 连续 SDF 水弹性接触**（支持多公差偏置并行压测），纯 CPU 环境自动回退至 **`Drake` 确定性水弹性接触**，输出楔死/卡阻（Jamming）判定、导向倒角自对中轨迹与最大插装阻力 $F_{\max}$。

---

## 4. 现有 `E:\project` 底座资产按需提纯与断舍离清单

> [!NOTE]
> 对现有仓库 [assembly-platform](file:///E:/project/factory_auto_background/assembly-platform) 保持 **100% 只读零改动**；仅按需提纯其中不到 8% 的纯机械与求解核心逻辑，彻底舍弃业务流、工站硬编码与旧版跨进程胶水。

| 处置策略 | 现有模块路径 | 迁入客户端内核后的重构与升级方式 |
| :--- | :--- | :--- |
| **直接提纯升级 (C++)** | [ondsel_symmetry.h](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/native/ondsel_symmetry.h)、[phase_belt.hpp](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/native/phase_belt.hpp)、[phase_screw.hpp](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/native/phase_screw.hpp) | 保留居中配合、角度限位、同步带与丝杠相位耦合算子；废弃原 `stdin/stdout` 文本子进程（[ondsel_native.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/adapters/ondsel_native.py)），用 `nanobind` 编入 `asm_kernel.pyd` 内存直调 |
| **思想复用重写 (C++)** | [rigid_reduction.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/adapters/rigid_reduction.py) | 保留刚体子载体簇合并逻辑，下沉至 C++ 结合 `Eigen` QR/SVD 升级为通用三维雅可比秩揭示虚约束消解器 |
| **直接提纯复用 (Python)** | [interface_types.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/domain/interface_types.py)、[measured_hole_patterns.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/domain/measured_hole_patterns.py)、[standard_fastener_specs.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/domain/standard_fastener_specs.py)、[nominal_thread_geometry.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/adapters/nominal_thread_geometry.py) | 零业务依赖的 `Decimal` 公差解析、孔组节圆匹配、标准紧固件规格表与公称螺纹几何，直接作为 L1 `Port` 兼容矩阵与 L3 螺纹干涉白名单底座，并扩充 $\mathbf{K}_{6\times 6}$ 刚度字段 |
| **按需裁剪接入** | [cad_measurements.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/adapters/cad_measurements.py)、[usd_exchange.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/workers/usd_exchange.py) | 几何测量高频热路径下沉至 C++ `OCCT`；保留 `OpenUSD` 舞台导出与校验协议 |
| **闭环对接 L4-A** | [equipment_motor_curve.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/domain/equipment_motor_curve.py)、[equipment_motor_duty.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/domain/equipment_motor_duty.py)、[equipment_load_calculation.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/domain/equipment_load_calculation.py) | 保留精确物理单位制电机包络校核逻辑，输入源从静态经验估算切换为 `Project Chrono` 输出的真实动态扭矩时间序列 $\tau(t)$ |
| **彻底舍弃 (不迁入)** | [product_service.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/application/product_service.py)、[canonical_port_reanchor.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/domain/canonical_port_reanchor.py)、[freecad_scheme_envelope.py](file:///E:/project/factory_auto_background/assembly-platform/src/assembly_platform/workers/freecad_scheme_envelope.py) 及全部 `bom_*` / `catalog_*` / `freecad_*` 子进程脚本 | 彻底剥离 BOM/选型业务流、特定非标工站模板、补丁式重锚定逻辑以及因缺少 L4 而手搓的数千行 FreeCAD 模拟脚本 |

---

## 5. 开源许可证合规矩阵与 Windows 绿色客户端打包

### 5.1 闭源商业客户端分发合规性（零 GPLv3 传染）
| 核心外部依赖 | 所属层级 | 开源许可证 | 商业闭源客户端合规方式 |
| :--- | :--- | :--- | :--- |
| `OpenCASCADE (OCCT 7.9)` | L1 / L3 精确 B-Rep 与 XCAF | **LGPL-2.1** | 动态链接（`.dll`），不修改或仅按 LGPL 公开内核补丁，主程序 100% 合法闭源 |
| `OndselSolver` | L2 机构运动学求解 | **LGPL-2.1** | 作为独立动态库链接，无需捆绑 FreeCAD，合法闭源商用 |
| `Eigen` / `nanobind` / `Coal` | L0 / L2 / L3 矩阵、桥接与碰撞 | **MPL-2.0 / BSD** | 宽松许可，可直接静态编入 `asm_kernel.pyd` |
| `Project Chrono` | L4-A 整机多体动力学 | **BSD-3-Clause** | 宽松许可，完全允许闭源商用 |
| `NVIDIA Newton (Warp)` / `MIT Drake` | L4-B 紧配合接触物理 | **Apache-2.0 / BSD-3** | 宽松许可，完全允许闭源商用 |
| `Tauri v2` + `Three.js` + `React` | 前台桌面客户端外壳与 3D 视口 | **MIT / Apache-2.0** | 宽松许可，零授权费、零商业限制 |

*(排雷备忘：严禁引入 `SolveSpace / libslvs`、`Dune3D` 或 `Qt GPL 模块` 等 GPL-3.0 强传染性代码。)*

### 5.2 Windows 开箱即用打包方案
* **构建工具链**：C++20 原生层通过 `CMake + Ninja + MSVC 2022 (vcpkg)` 编译为单一扩展模块 `asm_kernel.pyd`；Python 运行时依赖通过 `Pixi / conda-forge` 锁定二进制版本。
* **零环境配置安装包**：安装包内嵌独立裁剪版 `Python 3.12` 与所需动态库，与用户电脑系统环境完全隔离；`Warp / Newton` 自带运行时 JIT，**用户无需安装庞大 CUDA Toolkit**（有 NVIDIA 显卡驱动即启用 GPU 加速，轻薄本无独显时自动无感切换至多核 CPU 模式）。

---

## 6. 分阶段实施路线图（M1 → M4）

1. **M1 — 双进程客户端底座 + L0/L1 磁吸快装与在位编辑闭环**
   - 打通 `Tauri v2 + Three.js (WebGPU/WebGL2)` ↔ `C++20 asm_kernel.pyd + Python 3.12` 共享内存网格传输与 GPU `ID-Buffer` 微秒级面/边拾取；
   - 实现外部 STEP 导入热重载、确定性特征提取 + `Port` 磁吸吸附落位；
   - 落地 **5 个在位轻量特征编辑算子**（含一键反推打孔配紧固件）、非破坏性 `Modifier Stack`、`STM` 原子撤销回滚与基于 `OCCT Modified/Generated` 的无 TNP `Port` 继承，支持导出修改后的 `STEP AP242`。
2. **M2 — L2 虚约束容错机构求解 + L3 可装性与精确干涉核验**
   - 接入 `Eigen` QR/SVD 雅可比降阶器与内存级 `OndselSolver`（含迁入的居中、丝杠、同步带 C++ 算子与行程硬限位），支持视口内鼠标实时拖拽机构联动；
   - 接入 `Coal` 全行程扫掠包络碰撞、轴向插装走廊检查，以及 `OCCT` 窄相精确干涉体积 + 螺纹/过盈工程白名单。
3. **M3 — L4-A 整机多体动力学与电机扭矩实时校核闭环**
   - 在 C++ 内核打通 `OCCT` → `Project Chrono (Chrono::Cascade)` 零拷贝惯量传递与 `Port` 六维刚度 $\mathbf{K}_{6\times 6} \to$ `ChLinkBushing` 静不定编译；
   - 客户端底部上线仿真时间轴（Timeline Scrubber）、3D 视口轴承/导轨动态反力矢量可视化，以及右侧实时联动的电机 $\tau(t) - \omega(t)$ 工作点包络校核面板。
4. **M4 — L4-B 局部紧配合接触插装 + 局域网重算力节点卸载**
   - 实现 `Port ROI` 局部高精度 SDF 按需提取，打通 L4-A 末端弹性位姿偏差向 `NVIDIA Newton (GPU SDF)` / `MIT Drake (CPU)` 的边界注入；
   - 上线楔死/卡阻诊断、插装阻力曲线与局域网算力节点（如 DGX）远程卸载开关，支撑大批量公差蒙特卡洛插装良率压测。

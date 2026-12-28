# OneFLOW Living TODO

本页跟踪 [Phase Plan](oneflow-development-plan.md) 的当前切片。父项和子项沿用计划编号；更细的执行步骤记在对应子项下。当前验收完成后移出本页，将复验结论和证据索引留在计划或对应报告。

## 当前状态（2026-12-28 核对）

分支 `dev`，与 `origin/dev` 同步，工作树干净。2026-12-28 已把 origin/master（`d9b1a5cef`，
2026-12-24 tip）合并入 `dev`，合并提交 `896be48b3`：1032 文件（+147960/−3568），全部来自
master 的 hexin 线（CI workflow、geometry/mesh/io/partition 等）。**合并未触 `codes/accel/`、
`codes/ns/`、`codes/uns/` 与 `ci/kunshan/`（diff 为空），加速主线数值基线不变**；
下次集群验证以合并后的 HEAD 为基线重新构建。AGENTS.md §F 已随合并更新（按 delivery batch
打包提交，仍要求分清 review/revert 边界）。本页 2026-11-29 的集群诊断仍是最近一轮集群工作，
收口为两个提交：`b8c5748c7`（`UNsUpdate.cpp` q 回刷顺序修复 + `ci/kunshan/` 两个工具与门禁
参数）、`29ee00237`（本页 / Phase Plan / AI_CONTEXT / handoff 等文档）。文档提交后 HEAD 会
继续前移，**当前 SHA 一律以 `git rev-parse --short HEAD` 为准**，不要把本页的 SHA 当成
实时值。更早的代码基线是 `7b97d2b52`，文档基线 `824c352cf`。

**集群接入（2026-12-28 实测）**：OpenAPI（`--region 11250`）可用、队列空；SSH 后端在当前
环境不可用——本机 `~/.ssh/config` 无 `kseshell`/`zzeshell` 条目、无对应密钥，文档记录的
2026-11-27 那对密钥已于 **2026-12-27 到期**。日志查看改走 OpenAPI `logs --path`，或先重装
密钥再恢复 SSH 交互诊断（备份说明见 handoff §1）。

**本页就是加速器主线的活 handoff**：当前状态、活动切片和证据索引都在这里；固定路径/命令见
[当前交接](../handoff/oneflow-current-handoff.md) §1–§3，坑见 §5，导航与当前摘要见
[AI_CONTEXT](../AI_CONTEXT.md)。长期计划见 [Phase Plan](oneflow-development-plan.md)。

**推进原则（本轮血泪，必须遵守）**：

1. **数值/后端结论只在昆山 DCU 集群上判定，一律用 `scnet-hpc` skill**。本机是 CPU-only
   （`ONEFLOW_ENABLE_HIP=OFF`、无 MPI 头、CGNS 编译坏），本机单测/`-fsyntax-only` 只做契约与
   语法检查，**不是验证**。用户已明确：不要拿本机结果当验证。
2. **先做判别实验再改代码**：本轮五个失败假设（梯度下载、host 梯度新鲜度、dq 交换、ghost
   level、梯度同步）都是先有代码改动后被集群数据否掉。现在严格执行 DEVELOPMENT_PRINCIPLES
   的「bisect before accepting a root cause」——用 `stage.tsv` 计时 + res.dat 轨迹 + trace 先拿到
   事实，再动一行代码。
3. **一次只验证一个变量**：每个作业快照只改一处，证据目录用 `<jobid>` 区分，报告里同时写
   residual / aero / device-path 三判据，fail 也要落盘。
4. **口径纪律**：`tasks.tsv` 同名任务记两次（父 dispatch + 子 command），加速比只取同一次作业
   两臂；`rel=|d|/max(1,|a|,|b|)` 使 1e-12 门禁在残差 1e-6 量级等于 1e-6 相对。

**集群记录方法（scnet-hpc skill 实操）**：入口 `~/.agents/skills/scnet-hpc/scripts/scnet.py`。
OpenAPI（`--region 11250`）为默认提交/查询后端；SSH（`--backend ssh --cluster kseshell exec`）用于
交互式查看日志与文件。本轮每个实验的固定动作：
`git stash create` → `git archive --prefix=OneFLOW/` → `upload .../snapshots --cover`（核对字节数与
sha256）→ 作业内 `of-sync-src.sh` 解包 → `build-accel.sh --configure-only` + `build-app.sh` 构建 →
跑门禁 → 证据落 `<ws>/evidence/gate/<jobid>/`。提交偶发 `read operation timed out`，先 `jobs` 查
是否其实已提交，再决定是否重试，禁止无脑重投。8 rank / 1 DCU 用 `--nodes 1 --cpus 8 --dcus 1
--memory 27G --queue kshdnormal`（32G 会被 DefMemPerCPU 拒）。

**当前焦点**：B.4.1 的 L1–L3（1 zone / 1 rank）已全过；8 zone / 8 rank full-dev 已收敛到
state 所有权问题（详见 L4）：q 回刷顺序修复让 aero 逐位一致、冻结消失，但第 3 步 NaN 未解，
residual 仍 fail。**未 pass 前不报 8:1 加速比。**

## 历史基线（2026-11-22 轮次，只作对照）

> 这一轮的数据早于 2026-11-26 的 symmetry ghost 修复，**残差类结论已被取代**，不要当现状引用：
> 当时的 `residual 1.808152e-12` 是 B.4.1 的待修缺陷，后由 `128965585` / `128967034` 两作业
> 收敛到 `max_rel=0`。仍可参考的是当时的**性能量级**与**输出差异形态**（同一次作业、同一节点、
> 单 rank 1 zone，算例 `test/cfd/m6wingroe_sa`：vismodel=3 / Roe / LU-SGS / ilim=0）。

- **性能**：端到端墙钟 77.09s → 35.19s（2.19×，`128693499-saport`，b13r2n04）；`update_residuals`
  33.8s → 18.5s；boundary BC device 化约 20000ms → 90ms（`xb-boundary/128680850`）。
  这些都是 20 步、含固定开销的数字，且是 1 rank 对 1 DCU，不能外推到 8:1。
- **确定性**：同 binary 同配置两次，aero/res/turbres 逐字节相同（`xb-determinism/128677591`）。
- **`flow.dat` level2 差 7.58e-3**：等于一步物理变化（HIP `InitUnsteady` 重建历史层 vs CPU 保留
  上一步）；restart reader 用 level1 重建 current，**不影响续算**（`xb-history-shift/128676991`）。
- 该轮次无粘端到端 2.28×（`128698741-verify9f9`）同样是 1 核 / 1 DCU 口径。

### 已知不达预期（实测，勿再按旧结论推理）

- **LU-SGS 性能结论已于 2026-11-28 作废**：主控 LU-SGS 至今**没有设备代码**
  （`UNsLusgs.cpp` 只有一处 `ONEFLOW_TRACE_POINTS` 调试分支，`NsLusgs.cpp` 的 `Hip` 引用数为 0），
  因此「device LU-SGS 比 host 慢 6.6%」不成立，那是不同轮次 env/步数口径不一致造成的假象。
  它现在是 HIP 侧最大单项（52.7%），但仍是 host 循环；是否立项见下方 B.5.1。
- **门禁相对差口径**：`ci/kunshan/f2-main-solver-cross-backend-residual.sh` 的
  `rel(a,b) = |a-b| / max(1,|a|,|b|)`（`parse` 内联 Python，约 :279）。残差量级 1e-6 时
  "1e-12 门禁" 实际是 **1e-6 相对**；`residual 1.808e-12 fail` 对应真实相对差 **5.3e-7**（step20），
  不是"接近机器精度只差末位"。
- **`tasks.tsv` 同名任务被记两次、合计约 2×**：`CmxTask.cpp:70`（`TaskDispatchTimer`，整个 dispatch
  含 plan+execute）与 `Command.cpp:295`（每个 queued command 各一行，只有 execute）都以 `taskId`
  为 key 累加进同一张表，所以同一任务的总时长约等于真实值的两倍。单次实现时长看 `stage.tsv`；
  对比任何两组数字前先确认口径，否则会得出错误的加速比。
- **节点间性能波动可达 8%**：同一份代码 20 步墙钟 b13r2n04 为 35.19s、b13r3n03 为 38.06s，两臂同步变慢（CPU 77.09→83.42s），是节点差异不是代码回归。**任何加速比必须取自同一次作业的两臂**。

## 进行中 / 待收口

> 编号映射（旧标签保留以便对照证据名，不代表新编号）：下文的 **B.4.1 = 计划 B.3.3**
> （多区边界契约 + 壁面/对称面 BC 的 host/device 一致性），不是计划里的 SA 生产入口。
> 证据目录与作业名仍带 `b41sym`，改名会断证据链，因此不改。

- [x] **B.4.1 boundary 残差 1.808e-12**（**Done**，三级验收全部通过）
  - [x] **L1 host-flux 20 步**：`evidence/gate/128965585-b41sym`，residual/aero 均 `max_rel=0`。当时两臂都不走 device flux，所以这一级只隔离了 boundary 一项。
  - [x] **L2 full-dev 20 步**：`evidence/gate/129045272-b41sym`，`DEVICE_FLUX_ON=yes`、`DEVICE_GRADIENT_ON=yes`、`TIMING_USABLE=yes`（parse exit 0），residual `6.776264e-21` pass、aero `0`。
  - [x] **L3 full-dev 200 步**：`evidence/gate/129048798-b41sym`，同三判据全 yes，residual `3.218725e-20` pass（row 179 field 6）、aero `0`，两臂 rc=0。`flow` 仍是 level2 历史槽 `binary_byte_diff`，属已知项，不影响续算。
  - [ ] **L4 8 zone / 8 rank（未通过；已定位到 state 所有权，正在收敛）**：上述 L1–L3 都是 **1 zone / 1 rank**。8 zone 的 flagship full-dev 数值 fail。
  - **初始三分法（历史证据）**：全 host `129082789` residual 0 pass；device flux on + 梯度 off `129083701` residual 3.4e-21 pass；双 on `129056842` residual 2.0e-6 fail。8 zone 下 aero 3.6e-2 的差在纯 host 对照里同样存在（分区累加顺序差异），aero 闸门只对单 zone 有效。这一阶段把问题指向「device 梯度链」，但后续六次集群实验改变了结论。

  **2026-11-29 集群诊断（全部经 scnet-hpc 在昆山 kshdnormal / 8 rank / 1 DCU 上实跑；证据在 `<ws>/evidence/gate/<jobid>/`）**

  | 作业 | 改动 / 目的 | residual | aero | 结论 |
  |---|---|---:|---:|---|
  | `129290670` | 粘性不走 packed，强制整场梯度下载 | `1.416016e-04 fail` | `3.89e-2 fail` | 设备路径完整（`download_gradient=1`）但假设证伪；**host 梯度新鲜度不是根因**。已回退 |
  | `129291971` | 干净 HEAD + `ONEFLOW_HIP_SKIP_UNUSED_INTERFACE=0`（恢复 dq 交换） | `2.004349e-06 fail` | `3.64e-2 fail` | dq 被当「未使用字段」跳过确实恶化残差，但仍非根因 |
  | `129293023` | 同上 + 状态 trace，4 步 | `2.295878e-07 fail` | — | `state_update=0`：设备状态更新内核从未执行；trace 证实 q 冻结 |
  | `129295049` | `UNsUpdate.cpp` 把 `NsRefreshHostStateMirror()` 从更新循环**之后移到之前** | `2.09e-10 fail`（第 3 步起 `-nan`） | **`0.0 PASS`** | **方向证实**：aero 由 fail 变逐位一致，冻结消失。NaN 待解 |
  | `129295463` | 在上一项基础上补梯度整场同步 | `2.089051e-10 fail`（第 3 步 `-nan`） | `0.0 PASS` | 与上一项几乎相同；梯度同步不是 NaN 来源，已回退 |

  - **已确认的根因**：`UNsUpdate::UpdateFlowField()` 因 `UseHipDeviceStateUpdate()` 对 `vismodel!=0` 返回 false 而走 host 路径；该路径逐单元算出新 q 写入 host 场后，紧接着的 `NsRefreshHostStateMirror()`（`codes/ns/src/NsRhs.cpp:111`，经 `RefreshHostPrimitiveState()`）做 **device→host** 覆盖，把刚算出的更新抹回旧设备值；`NotifyHostFieldStateModified()` 只 bump generation、不写设备。结果每步更新都被抵消，残差从第 3 步冻结、`state_update=0`。
  - **已证实有效的修复（提交 `b8c5748c7`）**：把 `NsRefreshHostStateMirror()` 移到 host 更新循环**之前**让 host 读到当前 q，循环后只保留 `NotifyHostFieldStateModified()`。作业 `129295049`：aero `3.89e-2 → 0.0`、residual `1.4e-4 → 2.09e-10`、冻结消失。
  - **仍未解决**：第 3 步起 `-nan`，residual 仍 fail。`UNsInvFlux.cpp` / `UNsGrad.cpp` 的梯度同步实验（`129295463`）无效已回退，未进入提交；`b8c5748c7` 只包含 `UNsUpdate.cpp` 这一处数值改动。
  - **NaN 的可能机制（未证实；2026-12-28 代码核对后存疑）**：原假设是 `NsRefreshHostStateMirror()` 刷 q 后调用 `NsCalcGamaT()` 用 **host 梯度 `dqdx`** 算 gamma（`RefreshHostPrimitiveState()`（`HipFluxBackend.hip:5210`）只刷 q、不刷梯度）。2026-12-28 核对当前代码：`NsCalcGamaT()`（`codes/ns/src/NsRhs.cpp:73`）非 chem 分支用常量 `nscom.gama_ref` + 刷后的 q 算温度，chem 分支为空，**不读 `dqdx`**——假设与现码不符，是否成立以 trace 数据裁决，不得按它直接改码。
  - **trace 现状（2026-12-28 核对）**：`UNsUpdate.cpp` 的 `ONEFLOW_TRACE_POINTS` 分支（约 :283）被 `Iteration::outerSteps <= 2`、固定 `probeCell=254656`、最多 8 条输出限制——**NaN 从第 3 步开始，现有 trace 抓不到失败现场**；扩展时必须放开步数限制。
  - **下一步（按证据，不叠加假设）**：先定位第 3 步 NaN 的字段与单元——扩展 `ONEFLOW_TRACE_POINTS`（`UNsUpdate.cpp`）打印 NaN 步的 `q`/`dq`/`gama`/`timestep`，或让 `NsUpdate::CalcFlowField()` 的非物理分支（`codes/ns/src/NsUpdate.cpp:65`，当前只对固定探针 `DumpProbeInfo()` 后静默 `SolutionFix()`）报出 cell/field/value。拿到位置后再改代码，改完重跑 8 zone 门禁才算验证。**residual pass 之前不得声称 8 zone 已通过、不得引用 8:1。**
  - [x] `HipBoundarySupported` 的 `vismodel!=0` 硬拒绝已去掉（`codes/ns/src/NsSolverImp.cpp`，提交 `ab7a40fa8`）；kernel 补 viscous 壁面、symmetry ghost、bcQ 覆盖所有 BC。
  - [x] `bnd_kernel 2.78 / bnd_ghost_copy 10.04 / boundary_device 89.19ms`，`boundary_calc_face_bc` 归零；aero max_rel=0。
  - [x] **已排除 SA 移植的影响**：SA 设备化前后 res/turbres 逐位相同，证明这 1.808e-12 来自 NS 非壁面 BC，与湍流无关。
  - [x] **已收：对称面 ghost 反射语义**（2026-11-26）
    - 假设成立。host `NsBcSolver::SymmetryBc` 把 `primt1` 的速度分量覆盖成反射值，`UNsBcSolver::UpdateBc` 写回 `q[rc]`；device type==3 却写 owner 副本。ilim=0 时 ghost 进 `0.5*(q[lc]+q[rc])`，对称面法向速度没被消掉 → 通量不同 → 残差。
    - 改法：新增 backend-neutral `codes/accel/include/BoundaryArithmetic.h`（`ReflectVelocityRelativeToMovingFaceHd` / `ArithmeticAverageHd` / `RelativeFaceNormalVelocityHd`，仿 `TurbSaArithmetic.h` 的 HD 宏），host `NsBcPolicy.cpp` 与 device kernel 都转调同一实现，公式不再有第二份转录。
    - 验收：`evidence/gate/128965585-b41sym`（20 步）、`evidence/gate/128967034-b41sym`（200 步），两作业均 `residual max_rel=0.000000e+00`、`aero max_rel=0`，两臂 rc=0。残差非平凡（step20 `5.01829618388647769e-06`，step200 `3.06957041038148102e-06`），HIP 臂 `boundary_device 97.77ms` / `bnd_kernel 2.82ms` 非零证明设备真执行。
    - 本地契约测试：`bc_policy_test` 新增 3 例（法向抵消、面平均法向归零、斜法向幅值守恒），13/13 通过。
    - **归因已隔离**：只含 `-O3`、不含 symmetry 修复的快照独立跑 20 步门禁（`evidence/gate/128976121-o3only`，binary `4b8b4ef9`），residual 仍为 `1.808152e-12` fail、aero 仍 0。因此 `-O3` 对数值无影响，逐位归零完全来自 symmetry ghost 修复。
- [x] **B.4.1 次要项：farfield 幂函数快路不一致**（Done）
  - host `FarFieldPower` 的 `x*x*sqrt(x)` 快路只在 `vismodel == INVISCID` 时走；device `BoundaryPower` 原先无条件走。已给 device 加 `inviscid` 参数（= `!viscousWall`，等价于 `vis_model.vismodel == INVISCID`），三处调用点同步更新。随同上条 200 步门禁一并验证为逐位一致。
- [x] **B.4.2 SA 湍流 device 化**（Done，code-complete）
  - [x] 梯度（CSR 重写，去掉 O(nCells×nFaces)）、显式更新、隐式谱、边界、LU-SGS 全部接线；`TurbSaGradientView`/`TurbSaUpdateView` 由孤儿代码变为生产路径。
  - [x] 三个 "已有入口但从未调用" 的根因已修：`CalcGradient`/`Update` 曾把 host 指针直接传给 kernel。
  - [x] 集群验证：编译链接通过，HIP rc=0，数值与移植前逐位等价。
- [x] **B.4.3 HIP 开关语义统一**（Done）
  - [x] 9 个 `ONEFLOW_ENABLE_UTURB_HIP_*` 并入 `HipProductionPolicy.h` 白名单，backend=HIP 即生效；显式 =0 仍可单独关闭。与 UNS 语义一致。
- [x] **完整 device 链 env 硬化**（Done，B.5.1 的前置）
  - [x] 根因：`vismodel != 0` 时 `UseHipBatchAdapter` 与 `UseHipGradient` 各查一个独立开关
    （`ONEFLOW_ALLOW_VISCOUS_HIP_BATCH` 在 `UNsInvFlux::UseHipBatchAdapter`，`ONEFLOW_ALLOW_VISCOUS_HIP_GRADIENT`
    在 `UNsInvFlux::UseHipGradient`；行号随文件变动，按函数名定位），只设前者会得到
    「device flux + host 梯度」的混合路径（作业 `128983927`：`gradient_kernel=0`、`rhs_inviscid` 360 ms/step）。
  - [x] `ci/kunshan/f2-main-solver-cross-backend-residual.sh`：flagship profile **默认双 allow**，
    inviscid profile 保持 0，两者都可用 `=0` 覆盖出 host-flux 对照臂。
  - [x] 新增 `ci/kunshan/parse-xb-device-path.py`：三判据（`DEVICE_FLUX_ON` / `DEVICE_GRADIENT_ON` /
    `TIMING_USABLE`），exit 0=完整设备、exit 2=mixed 或 host_fallback；gate 末尾自动输出 `device-path.txt`。
  - [x] `tests/euler_inv_flux_capability_test.cpp` 补 2 例（viscous 与 opt-in 无关、ilim=0 仍需 5 方程），8/8 通过。

## 后续（性能提升路径）

> 编号说明：本节的 LU-SGS / 同步 / 多 rank 三项都属 [Phase Plan](oneflow-development-plan.md) 的
> **B.5 隐式 LU-SGS**，用计划里的 `B.5.x`；计划中 `B.4.x` 专指 SA 湍流，不要再用 `B.4.4` 指 LU-SGS。

- [ ] **B.5.1 LU-SGS 设备化（full-dev 基线已建立，待决策）**
  - **旧结论作废**：「device LU-SGS 比 host 慢 6.6%」不成立。主控 LU-SGS 至今**没有设备代码**——
    `codes/uns/src/UNsLusgs.cpp` 只有一处 `ONEFLOW_TRACE_POINTS` 调试分支提到 HIP，
    `codes/ns/src/NsLusgs.cpp` 与两个头文件对 `Hip` 的引用数为 0；所谓差异来自不同轮次的
    env 与步数口径不一致。
  - **full-dev 200 步基线**（`evidence/gate/129048798-b41sym`，b13r3n03，1 rank，binary `c51e1706`）：
    单步顶层合计 CPU 7155.56 → HIP 2957.66 ms/step，**端到端 2.42×**。
  - **口径警告**：上述 2.42× 是 **1 核 / 1 DCU**，与历史 18.5×（8 核 / 1 DCU 的无粘受限路径）不可比。
    1 核跑 294,912 单元时 cache 几乎全失效，CPU 基线被高估；8 核分摊后每核 36,864 单元进 L2，
    从 1→8 核墙钟改善达 18.6×（超线性）。8c/8c1d 口径下新测的 device flux 单臂
    `rhs_inviscid` 仅 0.76×（`129083701`），远小于 1c/1d 的 0.03×。在 8 zone device 梯度修好、
    且用同 rank 数配对测出可信 8:1 数字之前，不要把 2.42× 当作对外性能结论。

    | 顶层阶段 | CPU ms/step | HIP ms/step | HIP 占比 |
    |---|---:|---:|---:|
    | LU-SGS 上下扫 | 1864.82 | 1558.92 | **52.7%** |
    | update_residuals | 3159.49 | 1161.33 | 39.3% |
    | calc_time_step | 196.44 | 164.26 | 5.6% |
    | calc_boundary | 1894.54 | 37.53 | 1.3% |
    | lusgs_update_flowfield | 40.27 | 35.62 | 1.2% |

  - **LU-SGS 仍是 host**：HIP/CPU = 1558.92/1864.82 ≈ **0.84**（并非加速）。对照
    `rhs_inviscid` 0.03、`reconstruction` 0.01、`calc_boundary` 0.02——真正上设备的三项都是 1–2 个数量级。
  - **它现在是 HIP 侧最大的单项**（52.7%），也是唯一没上设备的大块。
  - **next action 三选一（只能选一条）**：
    - (a) 维持 host LU-SGS，继续优化仍走 host 的 `rhs_viscous`（HIP/CPU 0.78，575.37 ms/step，占 19.5%）与同步开销（B.5.2）
    - (b) 立项**主控 LU-SGS device 化**（单 zone 优先，独立 milestone；当前 0 设备代码，收益上限约 52.7% 的顶层时间）
    - (c) 先做 **A.4 宏步**，减少每步 LU-SGS 前后的 H2D/D2H 往返
  - **建议**：(b)。理由——(a) 的剩余空间只有 `rhs_viscous` 的 22% 与同步项，(c) 的前置是 A.4 本身尚未实现；
    而 (b) 直接作用在 52.7% 的最大项上，且主控 LU-SGS 是标量 5 方程块扫、比 SA 的单方程扫更适合按层并行。
    立项前必须先做一次**层数测量**（历史记录 221 层、每层约 1300 单元），若层数确实上千，
    每层一次 kernel launch 的固定开销会吃掉并行收益——这正是当初"设备更慢"传闻的来源，
    需要先把这个数字测准再决定是否值得做。
- [ ] **B.5.2 同步开销**：`gradient_download 206ms / v_download 116ms / v_upload 88ms / gradient_mirror 37ms`（20步累计）是为 oracle 对齐付出的回传代价，SA 常驻化后可减少。
- [ ] **B.5.3 更长步数/多 rank**：35.19s 是 20 步含固定开销的数字，需 200+ 步、多 rank 复测端到端。

## 证据索引

- 准确性 gate：`evidence/gate/xb-dlfinal/128674985`（res 6.78e-21, aero 0）
- 三项输出：`xb-final-check/128676813`、`xb-history-shift/128676991`
- 确定性：`xb-determinism/128677591`
- boundary device：`xb-boundary/128680850`（220x；当时的 `res 1.8e-12` 已由 2026-11-26 symmetry ghost 修复收口，见 `128965585` / `128967034`）
- **B.4.1 收口（symmetry ghost）**：`evidence/gate/128965585-b41sym`（L1 20 步）、`evidence/gate/128967034-b41sym`（200 步）
- **B.4.1 L2/L3（full-dev）**：`evidence/gate/129045272-b41sym`（20 步，三判据 yes）、`evidence/gate/129048798-b41sym`（200 步，residual 3.2e-20 / aero 0）
- **B.5.1 full-dev 基线**：同 `129048798`，LU-SGS 占 HIP 顶层 52.7%，端到端 2.42×
- **混合路径反例（勿当基线）**：`evidence/gate/128983927-b41sym`，只设 batch allow，`gradient_kernel=0`
- **SA 全链路**：`128693499-saport`（首版，b13r2n04）、`128694886-saport`（去无用上传后，b13r3n03）
- 早期粘性：`xb-*` 历史作业（§5 早期记录已随 2026-11-28 文档收口删除，见下方历史快照链接）；H1/H2 与网格阶梯同理

## 接手第一条命令

集群作业脚本在集群侧 `<workspace>/scripts/`（不入库）。本轮已备好可直接复用的工具：
`of-gradfix.slurm`（sync→configure→build→8 zone 门禁全流程）、`f2-gradient-viscous-multizone-gate.sh`
（仓库内可复现门禁）、`compare_state_trace.py`（两臂 q 场比对）。路径用 runbook 的 `<workspace>`
约定，仓库里不写账号与绝对路径。

```bash
SKILL=~/.agents/skills/scnet-hpc/scripts/scnet.py
WS=<workspace>   # 集群侧 $HOME/oneflow

# 1) 打包工作树（含未提交改动；untracked 脚本要单独补进包）
cd <repo> && SHA=$(git stash create) && \
  git archive --format=tar.gz --prefix=OneFLOW/ "$SHA" -o /tmp/of.tgz
# git archive 不含 untracked 文件，若有新脚本需解包补入再重打：
#   tar -xzf /tmp/of.tgz -C /tmp/stage && cp <new-file> /tmp/stage/OneFLOW/<path> && \
#   tar -czf /tmp/of.tgz -C /tmp/stage OneFLOW

# 2) 上传（超时常见；核对字节数与 sha256 后再用）
python3 $SKILL --region 11250 --timeout 600 \
  upload /tmp/of.tgz "$WS/snapshots" --cover

# 3) 提交：先 jobs 确认队列空（避免并发踩 build/app），再 submit
python3 $SKILL --region 11250 jobs
python3 $SKILL --region 11250 submit --name of-<purpose> \
  --command "bash $WS/scripts/of-<purpose>.slurm" \
  --work-dir "$WS/logs" --queue kshdnormal \
  --nodes 1 --cpus 8 --dcus 1 --memory 27G --walltime 01:30:00

# 4) 等结果（API timeout 先 jobs 查状态，勿盲目重投）
python3 $SKILL --region 11250 wait <jobid>
# 查日志：SSH 后端 exec（OpenAPI 也可 logs --path）
python3 $SKILL --backend ssh --cluster kseshell exec \
  "tail -30 $WS/logs/std.out.<jobid>"
```

**关键坑（本轮踩过，勿重犯）**：
- `of-sync-src.sh` 会删除 `build/app`，之后必须 `build-accel.sh --configure-only` 重建配置，
  直接 `build-app.sh` 会 `No such file`；`build-accel.sh` 没有 `--sdk` 参数，SDK 类型自动推断。
- 配置后要建 `build/app/system` 符号链接指向 `src/OneFLOW/system`，否则程序报
  `Could not locate OneFLOW system directory`。
- `strings | grep -q` 在 `set -o pipefail` 下会因 SIGPIPE 误报 stale，用 `grep -c` 取计数代替。
- 能力报告（`HIP_BATCH_DIAGNOSTIC` / `HIP_STAGE_DIAGNOSTIC`）需 `ONEFLOW_UNS_HIP_STAGE_DIAGNOSTIC=1`
  才打印；门禁用 `ONEFLOW_XB_HIP_EXTRA_ENVS` / `ONEFLOW_XB_CPU_EXTRA_ENVS` 透传（分号分隔）。
- memory 上限 27G（32G 被 DefMemPerCPU 拒）。作业名固定 `of-<purpose>`，证据目录 `evidence/gate/<jobid>/`。

[历史 Living TODO 快照](https://github.com/lql341/OneFLOW/blob/1eee55499a69e6b9bc7dadf28188f484af0fc983/docs/plans/oneflow-development-todo.md)保留原章节、测量口径和证据位置。

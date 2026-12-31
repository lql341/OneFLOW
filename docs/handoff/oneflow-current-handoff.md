# OneFLOW 交接（living）

> 2026-12-28（第三轮）核对。工作分支 `dev`，当前接手项为 B.4.1 的多区（8 zone / 8 rank）L4：
> 第 3 步 NaN 已修复（F2，`HostInterfaceSkipped()` 只在设备拥有全部 halo 时为真），residual 降到 1.406e-12、
> 距 1e-12 门禁差 1.4 倍，剩余为独立的第二偏差，待判别实验定位；B.5.1 LU-SGS 是待决策的性能项。
> 历史测量和旧章节从 Living TODO 的证据索引进入。

> **这是唯一的交接文档，就地更新，不再按日期新建。**
> 当前切片与验收勾选在 [`../plans/oneflow-development-todo.md`](../plans/oneflow-development-todo.md)；
> 长期阶段的取舍与里程碑在 [`../plans/oneflow-development-plan.md`](../plans/oneflow-development-plan.md)；
> 规则以仓库根 `AGENTS.md` 为准；集群操作流程见
> [`../runbooks/oneflow-kunshan-workspace-runbook.md`](../runbooks/oneflow-kunshan-workspace-runbook.md)。
>
> 本文只放"接手时立刻需要"的东西：**环境与固定路径、启动顺序、常量和坑、当前任务指针**。
> 当前验收以 Living TODO 为准，完整路线和任务编号以 Phase Plan 为准。

## 0. 60 秒上手

1. 读 `AGENTS.md`（分支模型、门禁顺序、口径纪律、工作区规则）。
2. 打开 **Living TODO 当前切片**。当前焦点是 8 zone / 8 rank 的 L4：第 3 步 NaN 已修复（F2，见 §4），
   residual 1.406e-12 仍 fail（门禁 1e-12）；第二偏差已判别（`133159661`：step 1 更新后两臂 q 已不同，
   差异从无粘残差链进场）。**2026-12-29 起主线按用户决定切到 B.5 性能（LU-SGS+粘性设备化）**，
   第二偏差邻域二分降级为后续（状态块有原设计）；1 zone / 1 rank 已通过 200 步门禁。
   2026-12-30：LU-SGS 设备扫与粘性 device 路径**已过全门禁阶梯并入生产白名单**（1 zone 200 步
   residual 2.2e-20 / CPU 五算例 5/5+5/5 / HIP contract 全过；扫 ~2.9–3.9×、粘性 ~5.9–6.8×）。
   **2026-12-31 晚：时间步谱与 LU-SGS 流场更新也过四段阶梯入白名单（`133420348`）**，所有时间数字一律
   用 Release 构建口径（先看证据里的 `build-flags.txt`）。
   **主线优先级只以 Living TODO 当前切片 为准**；本文只记“怎么跑”和“已经踩过的坑”，
   两边不一致时改本文，不要改 todo 的台账。
3. 要动集群先读 §1（固定路径）与 runbook：**OpenAPI 仍是结构化提交的默认后端**（2026-12-28
   实测可用）；2026-11-27 那对 SSH 密钥已于 **2026-12-27 到期**，且当前环境 `~/.ssh/config`
   无 `kseshell`/`zzeshell` 条目——重装密钥前不要依赖 SSH，日志先走 OpenAPI `logs --path`。
   远端改动仍按固定工作区与可复现作业脚本执行，不要手搓 ssh/scp 循环。
4. 收尾：勾选 todo、证据落 `evidence/<gate>/<jobid>/`、更新本文 §4 与 §5；
   环境或路径变化同步 runbook 与 本文 §1。

## 1. 环境与固定路径（不要另建目录）

| 位置 | 路径 | 用途 | 规则 |
|---|---|---|---|
| 本地仓库 | 本 checkout 根（`git rev-parse --show-toplevel`） | 源码、文档、提交 | 只在 `dev` 上提交；`master` 只读、与 upstream 同步 |
| 本地临时 | `/tmp` | 一次性脚本、打包、比较 | 不入库；需要保留的结论写进文档 |
| 集群接入 | scnet-hpc 技能（按当前安装位置解析入口） | 查询、提交、上传、探测 | OpenAPI 为默认提交后端；SSH（`kseshell` / `zzeshell`）可用于交互诊断。不要手搓 ssh/scp 循环，也不要静默切换后端 |
| 昆山工作区 | **`$HOME/oneflow/`（唯一）** | `src/ build/ fixtures/ evidence/ snapshots/ scripts/ logs/ _attic/` | 固定布局，见下表与 runbook |
| 门禁证据 | `$HOME/oneflow/evidence/<category>/<jobid>/` | **6 个固定 category**：`gate` / `paired-ab` / `cpu-regression` / `probe` / `fixture` / `build` | 只增不改；不要按实验临时起目录名（规则见 runbook §1c）；`*.stage` 等大二进制提取指标后可删 |
| 源码快照 | `$HOME/oneflow/src/OneFLOW` + `src/REVISION` | 每轮覆盖 | 不建 `OneFLOW-<hash>` 目录 |
| 构建 | `$HOME/oneflow/build/app` | 唯一增量构建 | 日常不重新 configure；必要时按 runbook 的 SDK 接口在 DCU 分配内处理 |
| fixture | `$HOME/oneflow/fixtures/m6-8zone-cpu8/` | 唯一**登记**的分区算例（8 zone / 294,912 cell） | 只读；派生副本用 `prep-case.sh`。其它 zone 数用 runbook §1b 的配方现生成 |
| 快照归档 | `$HOME/oneflow/snapshots/*.tgz` | 保留最近 5 个 | `cleanup.sh` 轮转 |
| 日志 | `$HOME/oneflow/logs/` | 作业 stdout/stderr | 保留 14 天 |
| 弃用 | `$HOME/oneflow/_attic/<date>/` | 待删物 | 观察一轮后清（`cleanup.sh`，7 天） |

**集群接入现状（2026-12-28 实测）**：OpenAPI（`--region 11250`）可用、队列空。2026-11-27 那对
昆山（`kseshell`）/华中一区（`zzeshell`）SSH 密钥已于 **2026-12-27 到期**，且当前环境
`~/.ssh/config` 无这两个条目、无对应私钥（2026-11-27 的 `~/.ssh/backup-20261127/` 备份属于
当时会话的环境，本机已不存在）。SSH 交互诊断不可用：日志先走 OpenAPI `logs --path`；恢复 SSH
需重新换 KEY 并按 §5 的指纹流程验证。同批更换中 `wuzhshell` / `xianshell` 的公钥被服务器
拒绝，已改走密码/agent，不影响昆山流程。

当前约束（区分后端）：

- **提交与查询**仍默认 OpenAPI：`submit --command` 的作业脚本路径是已审计的口径；
- OpenAPI 没有 `exec`，交互式 `make`、rsync 仍不可用；需要时用 SSH 直接做，
  或用 `git archive` tgz → `upload` → 作业内解包（两种都可，选一种并记录）；
- SSH 与 OpenAPI 不要混用同一作业状态：提交走哪边，查询/取消就走哪边；
- 提交参数有内存/CPU 比例上限（`--memory` 过大直接被 sbatch 拒绝），4 核请用 ≤8G；
- 偶发 `Socket timed out` / `HTTP 502`：隔十几秒原样重试即可，不要当成作业失败。

**禁止清单**（写在这里就是为了不再重复）：

- 在 `$HOME` 根目录或 `softwares/projects/` 下新建 OneFLOW 目录、日志、一次性脚本；
- 按 job 号或轮次新建 build/run 目录（`build/<jobid>`、`runs/<name>-<jobid>`）；
- 在仓库里提交绝对私有路径、主机名、账号、作业号、原始 CI/Slurm 日志；
- 为一次会话新建 dated handoff 或多份并行计划（本文就地更新）；
- 直接跑 `scnet`/`ssh` 绕开技能去改远端状态；
- 按实验内容临时给证据目录或作业起名（`a17`/`ab2`/`attr` 这类）。作业名固定
  `of-<category>[-<purpose>]`，证据目录固定 `evidence/<category>/<jobid>/`，规则见 runbook §1c。

## 2. 昆山环境常量

| 项 | 值 | 原因 |
|---|---|---|
| 启动 | **只能 `mpirun --bind-to core --map-by slot`** | `srun` 下 MPI size=1，每个 rank 会解全部 zone |
| 环境 | 常规作业 source `scripts/env.sh` | MPI/UCX/DTK 必须显式进 PATH；rocprof 另需下节「测量与工具链」里的 module 初始化 |
| HCA | `UCX_NET_DEVICES=mlx5_0:1`、`UCX_IB_DEVICES=mlx5_0` | 其它 HCA 的 `ibv_create_ah` 返回 EINVAL |
| MPI coll | `OMPI_MCA_coll=^hcoll,han` | 非均匀分布会崩在 `coll/han` |
| CMake | 集群侧 `<workspace>/apprepo/cmake/4.4.3/bin/cmake`（`env.sh` 已把它加入 `PATH`） | 旧的 `$HOME/tools/cmake-3.30.5` 已随家目录清理删除；模块里的 cmake 是死链 |
| DTK | `dtk-26.04`（显式加 `bin/llvm/bin/hip/lib` 等） | 不显式设会落到系统旧 ROCm |
| 资源口径 | 1 DCU 槽 = 8 核；CPU 基线在 `kshcnormal` | 跨队列比较必须换算到同一口径 |
| 基准 | 1000 步、50 步 warmup、`nFieldSave/nResSave/nForceSave=100000`、CFL 0.01 | 100 步或 kernel-only 不能作生产结论 |

## 3. 常用命令

**注意：提交默认走 OpenAPI 技能；SSH 已恢复（见 §1），可用于交互诊断和编译。**

```bash
# 仓库侧
git -C <repo> status --short          # 提交前必须干净
# 集群侧脚本（都在固定工作区，由作业内执行）
source $HOME/oneflow/scripts/env.sh
$HOME/oneflow/scripts/build-app.sh                    # 增量编译（两步 make，见下节）
$HOME/oneflow/scripts/gate.slurm                      # 3 步 trace + 200 步 XB + 500 步分项 + 3x1000 步
$HOME/oneflow/scripts/paired-ab.slurm                 # 同二进制 paired A/B
$HOME/oneflow/scripts/cpu-regression.slurm            # CPU 五算例 normal/strict
$HOME/oneflow/scripts/of-nantrace.slurm               # L4 诊断：sync→build→8 步两臂 trace→trace-lines.txt
$HOME/oneflow/scripts/of-nanfix-gate.slurm             # L4 修复门禁：同流程不开 trace，OF_STEPS 默认 200，exit 跟 residual verdict
$HOME/oneflow/scripts/of-wlgate.sh                     # 白名单四段阶梯：selfcheck → 1 zone 200 步 → CPU 五算例 → HIP contract（Release，8 核 1 卡，2 h）
$HOME/oneflow/scripts/of-bcprobe.sh                    # 边界 BC 归因探针：BC family 分项、面数普查、LD_PRELOAD pow 计时
$HOME/oneflow/scripts/of-fpenv.sh                      # host 浮点环境探针（不重建）：MXCSR 相位、POWSLOW 参数采样、hipInit 后 pow 微基准
$HOME/oneflow/scripts/of-ffpow.sh                      # 远场幂形式改动阶梯：selfcheck/scale/gate/cpureg/contract + 新旧两臂逐值对比（8 核 1 卡，3 h）
$HOME/oneflow/scripts/cleanup.sh                      # 日志/快照/attic 轮转

# 提交（唯一方式，OpenAPI）
SKILL=$HOME/.agents/skills/scnet-hpc
python3 $SKILL/scripts/scnet.py --region 11250 submit --name of-gate \
  --command "bash /public/home/<user>/oneflow/scripts/gate.slurm" \
  --work-dir <ws>/logs --queue kshdnormal \
  --nodes 1 --cpus 8 --dcus 1 --memory 27G --walltime 01:30:00 \
  --stdout <ws>/logs/of-gate-%j.out --stderr <ws>/logs/of-gate-%j.err
python3 $SKILL/scripts/scnet.py --region 11250 --details job <jobid>
python3 $SKILL/scripts/scnet.py --region 11250 logs --path <abs path> --lines 200
python3 $SKILL/scripts/scnet.py --region 11250 --timeout 180 upload <local tgz> <ws>/snapshots
```

门禁顺序固定：3 步多区 trace（含 resident contract）→ 200 步跨后端 → CPU 五算例
normal/strict → 50 步稳定性；性能改动再加 paired。任何一步失败都不算完成。

## 4. 当前任务指针（每次会话就地更新）

**2026-12-28 核对**。`dev` 与 `origin/dev` 同步，工作树干净。2026-12-28 已把 origin/master
（`d9b1a5cef`，2026-12-24 tip）合并入 `dev`（合并提交 `896be48b3`；1032 文件均为 hexin 线
CI/geometry/io 改动，`codes/accel|ns|uns` 与 `ci/kunshan` 零改动，数值基线不变）。最近一轮
集群工作仍是 2026-11-29 的两个提交：`b8c5748c7`（`UNsUpdate.cpp`
q 回刷顺序修复 + `ci/kunshan/` 工具与门禁参数）、`29ee00237`（文档同步）。
**当前 SHA 以 `git rev-parse --short HEAD` 为准**，本页记录的提交号是历史定位点，不是实时状态。
基线 `824c352cf` 只改文档；`7b97d2b52` 是上一轮最后一个代码提交
（symmetry 算术共享、`-O3` 设备编译、LU-SGS profiler、门禁硬化）。

**已验证（1 zone / 1 rank）**：B.4.1 L1–L3 全过。
L3 full-dev 200 步 `129048798`：residual `3.2e-20`、aero `0`，三判据全 yes。
端到端 2.42× 是 1 核 / 1 DCU 口径，不可与 18.5×（8:1 无粘）混谈。
完整数值与证据索引见 [Living TODO](../plans/oneflow-development-todo.md)。

**8 zone / 8 rank（仍未通过；第 3 步 NaN 已修复，residual 差 1.4 倍，第二偏差待定位）**：历史三分法（全 host `129082789` pass /
device flux on + 梯度 off `129083701` pass / 双 on `129056842` fail）与 2026-11-29 六次诊断把问题
收到 state 所有权：`b8c5748c7` 把 `NsRefreshHostStateMirror()` 移到 host 更新循环之前，aero
`3.89e-2 → 0.0`、冻结消失，但第 3 步起 `-nan`（`129295049`）。

**2026-12-28 诊断轮（HEAD `adcccbe96` + 诊断输出，数值逻辑零改动，证据 `<ws>/evidence/gate/<jobid>/`）**：
- `133080823` 既有 trace 的固定探针 254656 在 8 zone 越界 → GCC 16 断言 SIGABRT；加守卫。
- `133082409` step 2 更新入口 `dq` 全 NaN、q/gama/timestep 有限（残差用了错名 `rhs`，假阴性）。
- `133084154` 正确名 `res` 后：残差（INV/VIS/SRC）、梯度、粘性、谱半径全部有限，仍只有 `dq` NaN。
- `133084948` NaN 诞生在 **LU-SGS 上扫掠第一个 cell**（下扫掠干净），其 `rhs/impsr/邻居 dq` 全有限。
- `133085783` 首病面的 ghost 邻居 **γ=0、visl=vist=0，部分 rank q=0** → `x1=0/0`、Roe `p/ρ=0/0`。
- `133087153` 时序：`CALC_BOUNDARY_END`(step 1) 全好 → `LUSGS_LOWER_INIT`(step 2) **接口 ghost 段被清零**
  （rank 5 的数量恰等于该 zone 的 `nIFaces`）。

**根因（Verified）**：`CUpdateInterface::SwapInterfaceData` 按 `HostInterfaceSkipped()` 跳过了填
`INTERFACE_DATA` 接收 dataBook 的 host MPI 交换，但 `UploadInterfaceData`/`DownloadInterfaceData`
的逐字段 pack/unpack 由 `ComputeSkipHostFieldPack()` 决定、对粘性算例恒 false，于是
`DownloadInterfaceValue` 把**本轮从未被交换填充的接收缓冲 scatter 进 host 接口 ghost**
（`inter.txt`：q/tempr/gama/visl/vist）。设备侧 `ExchangeHipInterfaceQ` 只修复设备 ghost q，
host 的 γ/visl/vist 没有设备来源。host LU-SGS 是上扫掠第一个访问 ghost 邻居的阶段，`0/0` 从
`nCells-1` 灌满 `dq` → `q` → 残差。1 zone 无接口不触发，所以全过。旧「stale 梯度→gamma」假设证伪。

**2026-12-28 修复轮（HEAD `a2ef4ccd8` + 一处修复，8 步带 trace）**：
- `133090982` F1（`InterfaceTaskReg.cpp` 跳过 host 状态字段的 pack/unpack）：零态 ghost 全 0、无 NaN、
  aero 0、device-path usable、**residual 1.405e-12 fail**。
- `133092223` F2（**保留**，`InterfaceTask.cpp::HostInterfaceSkipped()` = `HipDeviceGradientInterfaceEnabled(vismodel!=0)`，
  粘性多区算例保留完整 host 交换）：同样全 0、无 NaN、aero 0、usable、**residual 1.406e-12 fail**。
- F1/F2 残差曲线逐位相同 ⇒ 剩余偏差与 ghost 所有权无关：step 1 只有 res4 差 8.7e-14，之后 eq2/eq5
  线性漂移 +1.5e-13/步，1 zone 没有——**第二偏差，未定位**。

**2026-12-29 判别轮（HEAD `f9956f68c` + `TRACE_QSUM` 只读校验和，作业 `133159661`，b13r4n17，
binary `b42f6a09`）**：答案=**不同**。step 1 host 更新后的 q 校验和 8/8 rank 全部不同（eq3 全员；
eq0/eq2/4 在 rank 0/1（相对 ~1e-15），rank 7 的 eq0/eq1/eq4 仅 max 不同；64/64 个 step-rank 对有差异）。
同作业探针行免改动补充：
step 1 `timestep` 两臂逐位相同；`TRACE_RHS AFTER_INV` 探针 8/8 rank 已不同，`AFTER_VIS` 再增差异，
`AFTER_SRC`≈`AFTER_VIS`；res.dat step 1 仅 res4 差 8.738e-14。结论：差异在 step 1 RHS 链
（无粘残差项或其设备梯度输入）进场，1 zone 逐位通过 ⇒ 分区路径特有、roundoff 量级。
证据：`evidence/gate/133159661/`；`TRACE_QSUM` 行在 `xb/cpu.log`/`xb/hip.log`（见 §5）。

**状态**：NaN 根因 **Verified-fixed**（两形态互证）；8 zone 门禁 **Partial**（residual fail 1.4 倍，aero/device-path pass）。
**不得声称 8 zone 通过、不得引用 8:1。**

**2026-12-29 性能探针轮（`of-perfprobe.sh`，OF_VIS_MODE=selfcheck|consume）**：
- `133175342`（selfcheck）：粘性 device kernel（`UNsVisFlux::CalcVisFluxHip`，显式
  `ONEFLOW_ENABLE_UNS_HIP_VISFLUX=1`，不在生产白名单）与 host 同态双算 + in-place 比对：
  64/64 摘要 `differing_faces=0、worst_rel=0`（**逐位一致**）。
- `133177700`（consume，binary `2b06b062`）：device 结果被消费，门禁三判据与 res.dat **逐位不变**；
  `rhs_viscous` 5030.64→859.07（8 步，**~5.9×**）；LU-SGS 分层 census：每 rank
  **96–116 层/方向**、中位 200–390 cell/层；8 zone host LU-SGS **782/791 ms/步**（两臂相同）。
- 地雷：`turblu.numberOfSweeps` 全仓库无赋值（=0），`UTurbLusgs::SweepHip` 守卫 `!= 1` 恒拒 ⇒
  **SA 设备扫从未运行**（`ONEFLOW_ENABLE_UTURB_HIP_LUSGS` 白名单是 no-op）；真实扫数是
  `SweepState::nSweeps`。另：旗舰 task 路径 `calc_time_step` 在 host（~151 ms/步）。

**下一步（B.5 性能主线，顺序执行）**：1) 粘性 200 步 1 zone 门禁 → 入
`HipProductionPolicy.h` 白名单 → paired 测速；2) **NS LU-SGS 设备扫**（共享
`codes/uns/include/SweepLevelSchedule.h` + SA 的 per-level launch 模式，5 方程块，先显式
`ONEFLOW_ENABLE_UNS_HIP_LUSGS` + in-place selfcheck，1 zone→8 zone 门禁）；3) SA 扫守卫修复
（`!= 1`→`> 1`，独立切片+门禁）；4) task 路径 `calc_time_step` 设备化评估。第二偏差邻域二分
（原设计见 Living TODO）为后续事项；**不要用 `ONEFLOW_UNS_STAGE_TRACE_FILE` 做 HIP 臂对比**。

**2026-12-30 白名单门禁阶梯（全部通过）**：`133286598`（1 zone 200 步：residual **2.202286e-20
pass**、aero 0、三判据 yes、无 hook decline；LU-SGS 扫 ~**2.9×**、rhs_viscous ~**6.8×**）；
`133309028`（CPU 五算例 normal/strict **5/5+5/5**）；`133319666`（HIP contract
preflight/config/build/test 全 0，**从新鲜解包目录运行**——见 §5 ParaStor 坑）。
`HipProductionPolicy.h` 已加 `ONEFLOW_ENABLE_UNS_HIP_LUSGS`/`ONEFLOW_ENABLE_UNS_HIP_VISFLUX`。
遗留：1 zone CPU 臂 ~31.5 s/步（历史 7.2，~4.4×，8 zone 每 cell 同样偏慢）需独立二分，
**端到端比值在定位前不更新**（阶段级 2.9×/6.8× 同作业可信）。

**2026-12-30 LU-SGS 设备扫首版（`133276462` selfcheck / `133277039` consume）**：
`LusgsSweepLevelKernel`（HipFluxBackend.hip，逐项转录 host）+ `UNsLusgs::SweepHip`（显式
`ONEFLOW_ENABLE_UNS_HIP_LUSGS`；host 循环提取为 `HostLower/UpperSweep` 供 selfcheck）。
selfcheck **128/128 逐位一致**（`LUSGS_SELFCHECK` 行在 `xb/hip.log`）；consume 门禁与 res.dat
**逐位不变**；扫 780.7→200.7 ms/步（**~3.9× 保守下限**，staging/launch/sync 未优化）。
构建教训见 §5（GCC 16 的前向声明 unique_ptr 坑）。

**2026-12-31 下午（B.5 续，`d06a67a5f` 构建口径修正 + 随后的流场更新设备化提交）——两件事**：
1. **流场更新设备化**（`ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS`，显式、未白名单）：`FlowFieldUpdateKernel`
   逐项转录 `NsUpdate::CalcFlowField`；selfcheck 160/160 逐位一致（`133409377`），consume 的 res.dat
   与改前逐字节相同；`lusgs_update_flowfield` 42.0→1.55 ms/步。时间步/更新两条设备路径在 Release
   host 构建下与 LUSGS/粘性 selfcheck 一并复验：LUSGS 320/320、TIMESTEP 480/480、UPDATE 160/160、
   粘性全 PASS，`worst_rel=0`（`133411999`）。
2. **「CPU 臂慢速异常」根因 = 工作区构建的 host 代码没有 -O**（见 §5「构建与测量口径」）。
   `-DCMAKE_BUILD_TYPE=Release` 后两臂 res.dat 与 -O0 构建**逐字节相同**，CPU 8 核 host 阶段快
   ~11×（`133410653`/`133411999`）。**此前所有 CPU 基线与 CPU/GPU 比值（8/16/32/64/128 核阶梯、
   8核1卡 5.6×、交叉点 96 核、32核 vs 1卡）全部作废**，只能引用 Release 口径的新数字。
   Release 口径 8 zone / 8 rank、100 步（`133413563`，per-rank 表）：HIP 臂（8 rank/1 卡，白名单前的
   时间步+更新设备路径）**~108 ms/步**（update_residuals 39、LU-SGS 两扫 57、接口等待 ≤16、时间步 6、
   post 4、边界 1.6、更新 2.2），墙钟 10.83 s；CPU 8 核 **555 ms/步**、墙钟 55.49 s ⇒ **5.1×**（去掉
   边界 straggler 的均衡计算 261 ms/步 ⇒ ~2.4×）。Release 口径 CPU 强扩展阶梯（同作业，8/128 核；Hygon C86 7185，32 物理核/节点，无 SMT）
   555 / 335 / 208 / 130 / 79 ms/步，**16 核以上每翻倍 2.0×（线性），8→16 只有 1.26×**（残差与 LU-SGS 的
   每 cell 成本在节点上活跃 rank 到 16 个时抬高后不再变化）；**1 张 DCU ≈ 90–110 核**（去掉 pow 伪影
   ≈ 35–45 核）。
   完整阶梯表与口径在 Living TODO「2026-12-31 下午重大修正」段。
   **straggler 已归因**：不是 zone 3 特有，而是 `FarFieldBc` 的 `pow`。远场面恰好只在 zone 2/3/4/5
   （6,144 面），`boundary_calc_face_bc` 的大项全在 `boundary_face_bc_farfield` 行，每面 ~161 µs；wall/symmetry/
   outflow/interface 每面 0.04–0.06 µs。实际调用是 **`pow(1 + 2⁻⁵², 2.5 + 1ulp)`**（自由来流密度精确到末位），
   **glibc 2.17（CentOS 7.6）的临界区多精度慢路径 153 µs/次**；同环境微基准 `pow(1+1e-9, 2.5)` 只要 63 ns，
   MXCSR/FTZ/DAZ 与 `hipInit` 都已排除（`evidence/probe/133422934`–`133424950`）⇒ **平台 libm 伪影**，不是算法。
   去伪影后 8 核 CPU ≈ 261 ms/步、每卡 ≈ 35–45 核。修复会动 host oracle 的浮点路径，**需显式评审后另起切片**。
   A/B 实测（`133426004`）：`exp(y*log x)` 与 pow 逐位相同但仍 29 µs/次，8 zone 100 步 55 s → 32.7 s（1.68×）；
   `x*x*sqrt(x)` 是纯算术但 100% 差 1 ulp；无慢路径的现代 pow 预期 ~26.5 s（≈2.1×，推算）。
   merged = max over ranks 的表曾把它显示成「只有 rank 3 慢」：归因必须看 per-rank 表。HIP 臂边界在设备上
   （1.6 ms/步），不受影响。

**2026-12-31 晚，白名单阶梯（`133420348`，`of-wlgate.sh`，stash 树 `af162cada`，binary `bd6ae4a3`，Release）**：
时间步谱 + LU-SGS 流场更新入 `HipProductionPolicy.h`（backend=HIP 默认启用，显式 `=0` 关闭）。两道门禁的
HIP 臂不带显式 enable 开关。四段全过：8 zone selfcheck（20 步）UPDATE 160/160、LUSGS 320/320、
TIMESTEP 480/480、粘性 160 PASS/0 FAIL，全部 `differing=0、worst_rel=0`；1 zone 200 步 residual
**2.202286e-20 pass**（与 12-30 同值）、aero 0、三判据 yes、0 hook decline，墙钟 772.71 vs 183.78 s
（**4.2×**，1 核 / 1 卡）；CPU 五算例 normal 5/5 + strict 5/5；HIP contract 全 0（15 tests）。
失败作业 `133419411` 只败在 run root 预建（见 §5）。`cross-backend.tsv` 的 `flow` 行自 `133286598` 起就是
`binary_byte_diff`：已知设计差异（HIP 的 restart dump 重建历史层，level1 两臂机器精度一致），不参与判负。

**⏸ 远场幂形式改动实验（`133428382`，`of-ffpow.sh`，stash 树 `157a83d2`，binary `34619add`，Release）——源码改动在
工作树未提交，等用户决策**：host `FarFieldPower` 与 device `BoundaryPower` 在粘性时也走 `x*x*sqrt(x)`（两边必须
同改）。实测：CPU 8 zone/100 步 55.49 → 29.03 s（555 → 290 ms/步，1.91×；远场行 246–298 → 0.15–0.21 ms/步），
1 zone/200 步 772.71 → 585.07 s，HIP 183.48 s 不变，8 核对 1 卡 2.7×；selfcheck 全清、跨后端 residual 仍
2.202286e-20；m6wing 的 res/turbres/aero 新旧逐位相同（20/100/200 步），重启场只有远场 ghost 值差 1 ulp 和
数值零量级的 w 动量字变（113,313/6,359,040 字，全部 ≤ 4.44e-16）；CPU 五算例 normal 5/5、**strict 4/5**：
`plateuns2dslau2_34950_35000` 从 0.0 变成 1.437e-15（能量残差 3.29e-8 正在舍入噪声底，续算首步即差 1.3e-10 相对）。
HIP contract 段未跑。教训进了 DEVELOPMENT_PRINCIPLES §9「舍入噪声底上的 strict 是逐位复现检查」。
本地留了安全引用 `git branch ffpow-form`（= 157a83d2）；要恢复干净的树：`git checkout -- codes/`。

**下一步（B.5，顺序）**：⓪ 先定远场幂形式：(a) 采纳——提交源码 + 重定 `plateuns2dslau2_34950_35000` 基线 +
补 `FarFieldPower` 契约单测 + 跑完 contract 段；(b) 回退到 `pow`，接受昆山 CPU 基线含 glibc 2.17 伪影；
(c) vendored 正确舍入 pow / glibc ≥ 2.28 容器（新切片，先验证逐位）。① LU-SGS 扫的 launch/staging（每 rank 每扫 ~110 次 tiny launch，8 zone 两扫 57 ms/步是
   HIP 臂最大项；1 zone 下两扫 426 ms/步 只比 CPU 快 2.4×）；② 粘性阶段 host 开销（`rhs_viscous` ~30 ms/步：
   host 温度梯度与 v_upload/v_download）；③ Release 口径「每卡 8 rank」的多卡数据（现有多卡数字都是 -O0）；
   ④ （已由上方实验回答「会变多少」，只差决策）；⑤ 第二偏差
   邻域二分（原设计保留）。**不得声称 8 zone 通过**（residual 仍是已知第二偏差）。

## 5. 已知坑与设计约束（只加有长期价值的）

### Device 路径与数值
- **双 opt-in**：`vismodel!=0` 时 `UNsInvFlux::UseHipBatchAdapter`（查 `ONEFLOW_ALLOW_VISCOUS_HIP_BATCH`）
  与 `UNsInvFlux::UseHipGradient`（查 `ONEFLOW_ALLOW_VISCOUS_HIP_GRADIENT`）各查一个独立开关；
  只开 batch 得「device flux + host 梯度」混合路径，`gradient_kernel=0`、`rhs_inviscid` 21→360 ms/step
  （`128983927`）。旗舰两个都要开。按函数名定位，不要记行号（本轮改动已让旧行号失效）。
- **多区 ghost 梯度不在 `CalcGradient` 里**：`CalcGradient` 只算 owner cell 的 Green-Gauss；
  cross-zone 的 ghost 切片由 `UNsGrad::CalcGradHip` 的 packed 交换（`UnpackGradientFacesFromDevice`/
  `UnpackGradientFacesFromHost`，`swap_download` 计时）写入，目标单元由 `CachedGradientEndpoints`
  按 `GetTId(iFace, ghostId+1)` 缓存。追多区梯度问题从这里开始，不要只看 kernel。
- **host 梯度新鲜度不是 8 zone 根因（2026-11-29 集群证伪）**：曾怀疑 `UNsVisFlux` 读整个 host
  梯度场、而多区 `downloadGradient && !packedExchange` 把它抑制成旧值。改成「粘性不走 packed」
  后集群跑 8 zone / 20 步（`129290670`），`download_gradient=1` 确认改动生效，residual 仍
  **1.4e-4 fail**——与早期强制下载被证伪同值。改动已回退。仍可复用的判据：先列清谁读 host 场、
  读哪些单元，再决定镜像集合；但不要用这个假设直接改代码。
- **三判据**：`DEVICE_FLUX_ON`（能力报告 `enabled=1`）、`DEVICE_GRADIENT_ON`（`gradient_kernel>0`）、
  `TIMING_USABLE`（两者皆 yes）。`rhs_inviscid` 仅参考，**禁止**单独判 device ON；
  `HIP kernel` 只计 launch，不含同步。工具：`ci/kunshan/parse-xb-device-path.py`（exit 0/2）。
- **LU-SGS 与 update_residuals 是兄弟阶段**：用 `lusgs / update_residuals` 算占比得 130%，
  分母错。单步顶层 = 残差 + LU-SGS 上下扫 + 边界 + 时间步 + 流场更新。
- **8 zone device 梯度**：见 §4 二分结论；这是当前唯一未解的数值问题。
- **单 zone aero 与多 zone aero 判据不同**：单 zone 可逐位比；8 zone 的 aero 受分区累加顺序影响，
  纯 host 两臂也差 3.6e-2，不能当 device 回归。
- **8 zone 的第 3 步 NaN 来自零态 host 接口 ghost，不是设备 NaN**：HIP 多区路径跳过 host 接口 MPI 交换
  （`HostInterfaceSkipped()`），但粘性算例下 `ComputeSkipHostFieldPack()` 恒 false，`DownloadInterfaceValue`
  仍把未交换的接收缓冲 unpack 进 host 接口 ghost（q/tempr/gama/visl/vist 全零）。host LU-SGS 上扫掠第一个
  访问 ghost 邻居，γ=0 ⇒ `c²=0` ⇒ `x1=0/0`，ρ=0 ⇒ Roe `p/ρ=0/0`。`-nan`/`0x7ff8` 位模式只是传播表象
  （x86 不定值 0xfff8 为 `-nan`，设备镜像回来的保持载荷），**不要按位模式推断 NaN 出生地**。
- **跳过 host 接口交换的前提是设备拥有*全部* halo**：`ExchangeHipInterfaceQ` 只接管 q，梯度 halo 在粘性算例仍
  走 host（`HipDeviceGradientInterfaceEnabled(true)` 恒 false）。`CUpdateInterface` 的跳过对整个 dataBook（state+grad）
  生效，所以不能「只跳过 state 字段」——F1 试过（`133090982`）：NaN 也消失，但 host ghost 梯度仍读未交换的缓冲，
  设计上不对；F2（保留）让粘性算例根本不跳过 host 交换。两种形态残差逐位相同，说明这个选择不影响第二偏差。
- **普查非有限值时也要数零**：γ=0/ρ=0 的 ghost 是“有限”的，census 显示全 0 却仍能算出 NaN；
  残差的注册名是 `res`（`FieldHome::GetResidualField()`），字面 `"rhs"` 不存在、`GetFieldPointer` 静默
  返回 nullptr，会让“没扫到”看起来像“有限”。
- **`ONEFLOW_TRACE_POINTS` 的默认探针 254656 是 1 zone 的 cell id**：分区网格上越界，GCC 16 的
  libstdc++ 默认断言 `vector::operator[]` → rc=134。8 zone 必设 `ONEFLOW_TRACE_PROBE_CELL`（如 1000）。
  本轮诊断入口：`UNsUpdate.cpp`（更新入口 census + 首病 cell，`ONEFLOW_TRACE_MAX_STEPS` 默认 16 步）、
  `NsRhs.cpp`（`TRACE_RHS` 逐项 + `NsTraceZeroGhostCensus`）、`UNsLusgs.cpp`（四点 census + `FACENAN`
  面行）；汇总用 `ci/kunshan/summarize-nan-trace.py`。
- **合并后 CPU oracle 的 8 zone 残差与 11-29 相差 ~1e-10 相对量级**（master 合并带入 geometry/CMake），
  两臂同作业比较不受影响，但不要跨合并线直接对比残差数字。

### 测量与工具链
- **工作区构建的 host 代码曾经没有 -O（2026-12-31 根因）**：`build-accel.sh` 不传
  `CMAKE_BUILD_TYPE`，CMake 对 host 代码不加任何 `-O`（GCC 默认 -O0），只有 HIP flags 被
  `OneFLOWAccelSDK.cmake` 补了 `-O3`。两臂 host 阶段因此慢 ~11×，被当成「CPU 慢速异常」追了两天。
  **规则**：configure 必须带 `--build-type Release`（`of-updprobe.sh`/`of-cpuscale.sh` 的
  `OF_BUILD_TYPE=Release`），引用任何时间前先看证据里的 `build-flags.txt`
  （`CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`）；Release 与 -O0 的 res.dat 两臂逐字节相同、
  设备 selfchecks 全 0，数值上可互换。`OneFLOWAccelSDK.cmake` 现在无论构建类型都加
  `-fno-fast-math -ffp-contract=off`，只把优化级别交给构建类型。
- **门禁的 per-rank stage 表**：默认 `<tag>-stage.tsv` 是最后一个 flush 的 rank 覆写的；
  `ONEFLOW_XB_STAGE_PER_RANK=1` 写 `<tag>-stage-<rank>.tsv` 并合并为 max-over-ranks。
  **merged 表的每一列可能来自不同的 rank，不能拿它做归因**：`133413563` 的 8 zone CPU 臂里，
  merged 表显示「边界 straggler 284（rank 3）+ 接口等待 294（其它 rank）」，看起来只有一个慢 zone；
  读 per-rank 表才发现 rank 2/3/4/5 各带 201–284 ms/步的边界、只有 rank 0/1/6/7 在等。任何
  「straggler / MPI 慢」的结论先过一遍 per-rank 表，再看各 rank 求和是否守恒（守恒 = 固定成本）。
- **OpenAPI `logs` 对大日志只返回文件头**：`hip.log` 里 selfcheck 行在作业内 `grep -c` 是 320，API 读回
  只有 48。计数、判负、最坏值一律由作业内脚本算好写到 stdout 或 verdict.txt，API 只读小文件。
- **昆山是 glibc 2.17，`pow` 在临界区要 153 µs**：`pow(1 + 2⁻⁵², 2.5 + 1ulp)`（底数离 1 只有 1 ulp）走
  多精度慢路径，而 `pow(1+1e-9, 2.5)` 只要 63 ns（glibc ≥ 2.28 无此慢路径）。`FarFieldBc` 每个远场面都踩中：
  6,144 面 ≈ 1.0 s/步，且与 -O 级别无关。CPU 臂的任何「固定成本」先怀疑库函数，用 `LD_PRELOAD` 计时并打印
  参数（`%a`）定位；别用「看起来差不多」的参数做微基准（`1+1e-9` 就漏了）。MXCSR/FTZ/DAZ 与 HIP 运行时
  已用同进程相位切换排除，不要再查。
- **`Time elapsed` 不是墙钟**：`TimeSpan::ShowTimeSpan` 打印的是 `clock()` 进程 CPU 时间、且是**距上一次调用
  的区间**（每次 field dump 调用一次）。门禁把 `nFieldSave=maxSteps`，所以一行 = 整个运行；`of-cpuscale.sh` /
  `of-wlgate.sh` 的「wall」都是这个数，且 `head -1` 取的是**最先打印的 rank**。单线程、CPU 忙的 rank（CPU 臂的
  慢 rank、HIP 自旋等待）CPU 时间 ≈ 墙钟；等待中的 rank 不计 MPI 等待。要真墙钟就在 `mpirun` 外用
  `date +%s.%N` 包一层（`of-powstep.sh` 的做法，`mpirun_wall_seconds`），别再拿复制来的 case 直接比区间。
- **`scnet.py wait` 最多等 600 s、全局 `--timeout` 上限 3600 s**：超限直接报错返回（不是作业结束），长作业用
  「`job` 查状态 + `sleep 60` 循环」放后台轮询；本轮两次误以为作业已结束。
- **20 字节头 + float64 的重启场比较只对单 rank 成立**：8 zone 的 `restart/flow.dat` 大小不是 20 mod 8 的余数
  对齐（83,931,552 B），`of-ffpow.sh` 的 `compare_against` 对多区文件只报 `payload_not_f64_multiple`，
  多区新旧对比要看 res/turbres/aero 行，或另写布局感知的读取。
- **strict 的 1e-15 是绝对容差**：`plateuns2dslau2_34950_35000` 在 35,000 步后残差 1e-10–3e-8，任何 1 ulp 的
  算术改动都会让它在 1e-15 量级失败（本轮 pow → `x*x*sqrt(x)`：0.0 → 1.437e-15）。这是逐位复现性失败，
  不是精度损失；处理方式只能是可以重定基线，不能悄悄放宽容差。
- **OpenAPI `logs` 对含非 UTF-8 字节的文件返回 0 行**（`total_lines: 0`，文件其实有内容；本轮
  `std.out.133426004`/`133426565` 中招）：改用 `download` 拉回本地，再 `LC_ALL=C iconv -c` 过滤后读。
  macOS 的 `cut` 遇到非法字节会直接 "Illegal byte sequence" 截断输出，别误判为文件为空。
- **cross-backend 门禁拒绝已存在的 run root**（`refusing to overwrite`，rc=2）：驱动脚本不要预先
  `mkdir -p` 运行根目录，只建父目录（`of-wlgate.sh` 首版为此白跑一次构建，`133419411`）。
- **cross-backend 的 `rel=|d|/max(1,|a|,|b|)`**：残差 ~1e-6 量级时分母是 1，所谓 1e-12
  门禁其实是绝对差 1e-12（≈1e-6 相对）；res.dat 里两臂 step 20 的相对差 ~3e-9 是同一件事。
- **每步残差/气动力输出毁掉多卡测量**：`nResSave=nForceSave=1` 时 `DumpFile()` 每步
  open/append/close，256 rank 时 `DUMP_RESIDUAL` 37.2 ms/步占 93%，随 rank 数增长。
  基准必须用 `prep-case.sh`（把三个 `*Save` 设 100000）。`sed` 改参数用 `[[:space:]]+` 并 grep 确认。
- **stage 分项表不是 GPU 时间**：host 计时器量的是入队+等待，`DEFER_SYNC` 开关能差 8 倍。
  `HipDrain` 每 rank 计数但 `hipDeviceSynchronize` 是设备级，8 rank 同卡时 per-rank
  `*_kernel` 横比无效（差 5.46 倍），要比较必须跑 `DEFER_SYNC=0` 对照。kernel 排期用设备侧计时，
  分项表只分 host 段。
- **GPU 占用率**：`/sys/class/drm/cardN/device/gpu_busy_percent`（`device/` 必须有），
  不能取全局最大值（会读到同节点其他租户）。`rocminfo` 不理会设备可见性变量，
  判断视图用 `hipGetDeviceCount` + `hipDeviceGetPCIBusId`。
- **rocprof 需要"module + 复制工具树 + 改一行"，且只给 dispatch 计时**（DTK 26.04）：
  `module load compiler/dtk/26.04` 让 `rocminfo` 正常（它设 `HYHAL_PATH`，`env.sh` 没有），
  但 `tblextr.py` 硬编码 `/opt/dtk-26.04/bin/rocminfo`，需把工具树复制到工作区后再改这一行。
  历史失败路径（不要再试）：`$DTK/rocprofiler/bin/rocprof` 直接跑（路径坏）；
  `rocprofv2 --kernel-trace` 小内存 OOM 且 `-d` 不落 CSV。补丁后的 v1 只提供 dispatch 计时，
  **仅有 kernel 时间不能证明接近 roofline**。
- **上游 `ProcessRunner.cpp` 曾假定 glibc ≥2.29**：昆山是 CentOS 7.6/glibc 2.17，
  已改版本判断；合并 upstream 后先在本集群编译 `OneFLOW_RuntimeObjects`。

### 集群作业
- **资源按节点算**：`max_cpus_per_node=32`、`max_dcus_per_node=4`、`--dcus` 每节点值、
  内存 ≤2 GB/core。`mpirun --host` 带槽位（`h1:32,h2:32`）。SSH 的 sbatch 脚本必须写
  `#SBATCH --gres=dcu:1` 且用 `--ntasks-per-node=8`（不是 `--cpus-per-task=8`）跑 8 rank。
- **SSH 密钥**：更换密钥后必须 `ssh-keygen -y -f <私钥> > <私钥>.pub` 重生成 `.pub`，
  否则 SSH offering 旧指纹→`Permission denied`。验证指纹用 `ssh-keygen -y -f` 管道，
  不要用 `ssh-keygen -lf <私钥>`（读 `.pub` 缓存，给假答案）。私钥权限 600。
  2026-11-27 那对密钥已于 **2026-12-27 到期**，且当前环境未装（`~/.ssh/config` 无
  `kseshell`/`zzeshell` 条目）；恢复 SSH 先重新换 KEY，再按本条指纹流程验证。
- **shell 续行**：`VAR=... \` 中间插 `#` 注释会终止续行，env 全部丢失（作业 `129044654`
  计时全 0）。注释写在整条命令上方。
- **门禁数值 fail 也要出报告**：`f2-main-solver-cross-backend-residual.sh` 捕获 `numeric_rc`
  后仍写 `device-path.txt`；`set -e` 下直接 `sys.exit(1)` 会把最有诊断价值的产物藏掉。
- **OpenAPI 500 时走 SSH**：SSH 后端 `submit` 只接受 `--remote-path`（现成 sbatch 脚本），
  不支持 `--command`；`jobs` 不支持，用 `exec "squeue ..."`。
- **并发提交会踩构建目录**：多个作业同时 `of-sync-src.sh` 删/建 `build/app` 导致 `.o.d` 缺失，
  二分实验串行提交。
- **`make OneFLOW/fast` 不会重编 `codes/`**：`<dir>/fast` 是 CMake 的"仅本目录"目标，只重链
  `main/src/OneFlow.cpp`。必须两步 `make OneFLOW_RuntimeObjects` 再 `make OneFLOW/fast`
  （`scripts/build-app.sh` 已封好）。验证：`strings bin/OneFLOW | grep -c <新符号>`，没有就是没编进去。
  **不要用 `strings | grep -q`**，在 `set -o pipefail` 下 grep 提前退出会让管道因 SIGPIPE 报失败，
  把好二进制误判成 stale（本轮 `129284864` 踩过）。
- **`of-sync-src.sh` 之后必须重新 configure**：它会删掉 `build/app`，直接 `build-app.sh` 报
  `No such file`。顺序是 `build-accel.sh --configure-only`（**没有 `--sdk` 参数**，SDK 类型自动推断）
  再 `build-app.sh`。`build-accel.sh` 不带 `--configure-only` 时只生成配置、不产出二进制，别只看 rc=0。
- **`system/` 符号链接**：二进制靠 `FindSystemRoot()` 从 `bin/` 逐级向上找
  `system/action/actionFileList.txt`；`build-accel.sh` 生成的 CMake 目录没有它，需在作业里
  `ln -s <src>/system <build>/app/system`，否则 `Could not locate OneFLOW system directory`。
- **能力报告默认不打印**：`HIP_BATCH_DIAGNOSTIC` / `HIP_STAGE_DIAGNOSTIC` 需要
  `ONEFLOW_UNS_HIP_STAGE_DIAGNOSTIC=1`；门禁用 `ONEFLOW_XB_HIP_EXTRA_ENVS` /
  `ONEFLOW_XB_CPU_EXTRA_ENVS`（分号分隔 `KEY=VALUE`）分别向两臂透传，不这样设备路径会显示
  `batch_decision_enabled=unknown`、无法判定 mixed。
- **OpenAPI 提交偶发超时 ≠ 作业没提交**：`submit`/`wait` 返回 `read operation timed out` 时，先
  `scnet.py --region 11250 jobs` 查是否已入队（本轮 `129291705` 就是超时后实际在跑）。盲目重投
  会造成重复作业。证据目录与作业名用 `<jobid>` 区分，不要手写实验名。
- **`git archive` 不含 untracked 文件**：本轮新脚本没进快照，导致作业里跑不到；打包后要解包补入
  再重打，或先 `git add -N`（注意与 `stash create` 冲突）。上传后核对本地/远端 sha256。
  2026-12-29 复踩一次（新头文件 `SweepLevelSchedule.h` 没进快照、集群构建报 `No such file`）：
  可行解法是**完整 `git add <file>`（非 `-N`）后再 `git stash create`**，并用
  `tar -tzf <tgz> | grep <file>` 验证后再上传。
- **头文件类里「前向声明嵌套 struct + `unique_ptr` 成员」在 GCC 16 下不安全**：每个只包含该头文件的
  TU 都会实例化 deleter（`invalid application of sizeof to incomplete type`），本地 clang 不报——
  这类错误**本地 CPU 语法检查测不出**。若该头文件里成员类型本就完整（如 `DeviceBuffer`），把嵌套
  struct **按值定义在头文件**即可（2026-12-30 `LusgsSweepStorage` 的修法）；否则走 SA 后端的
  「析构外置到 .hip」模式（HipTurbulenceBackend 的头不含 DeviceBuffer 才需要那样）。
- **ParaStor 换树后的计算节点可见性间歇（2026-12-30 大坑）**：`of-sync-src.sh` 的 rm+mv 整树换名后，
  **部分计算节点**对 `src/OneFLOW` 下文件随机 ENOENT——登录节点视图完好、sync 自己的 `find` 正常、
  同一作业紧随其后的 `ls` 却失败；直接 `tar -xzf` 同一快照到新目录则完全正常。受害场景：
  `euler-dcu-gtest.slurm` 内直接执行的 `dcu-preflight.sh`（bash 报 "No such file"）。**workaround**：
  ① 需要直接执行的脚本从**新鲜解包目录**跑（`EV=...; tar -xzf 快照 -C $EV; bash $EV/OneFLOW/...`，
  作业 `133319666` 的做法）；② 或把全部工作留在 sync 同一作业内（既有 gate 脚本模式）。
  与 module purge 无关（purge 前就不可见）；`/public` 是 parastor 挂载。
- **集群 QOS 硬性限制 cpu:dcu ≤ 8:1**（2026-12-31 实测：8 核+1 DCU 可提交，9 核+1 DCU 即被
  「Requested node configuration is not available」拒绝；无 DCU 作业也被 QOSMinGRES 拒）。
  **要 32 核必须申请 4 DCU**；测「N 核 vs 1 卡」不要再把 N 个 rank 钉到一张卡上比墙钟
  （`133385503` 的做法，且那次是 -O0 口径已作废）：单卡在 Release 口径下从 16 rank/卡起就是纯争用
  （g16 815 ms/步、g32 7,303 ms/步，per-rank 表里各 rank 在 `interface_host_mpi`/`interface_unpack`
  互相等），**1 卡的合理 rank 数就是 8**。「几核对 1 卡」用 CPU 阶梯对 8 rank/1 卡的 ms/步做内插。
- **OpenAPI 的 `--cpus`/`--dcus` 是每节点值**（scnet.py submit 帮助文字与 GAP_NPROC=cpus×nodes）：
  多节点作业要写 `--nodes N --cpus 32 --dcus 4`（总 32N 核 4N 卡）；写成 `--nodes 4 --cpus 128
  --dcus 16` 会被「node configuration not available」拒（每节点 16 卡超 4 上限）。
  4 节点 128 逻辑核阶梯的 Release 口径（`133413563`，`of-cpuscale.sh`）：CPU 8/16/32/64/128 核 =
  555/335/208/130/79 ms/步（100 步、zone=rank、manifest 全过）；8 rank/1 卡 = 108 ms/步 ⇒
  1 卡 ≈ 90–110 核（含 CPU 臂的 pow 伪影）；同一作业 HIP 臂在 16–32 rank/卡 时 730–1,026 s/100 步，是共卡争用数据。
  （`133387400` 的 2501/…/269 是 -O0 口径，只作历史记录。）
- **`f2-main-solver-cross-backend-residual.sh` 的 `ONEFLOW_XB_RANK_VERIFIER` 是死参数**：脚本只在
  定义处做 `test -r`，从未调用；`verify-rank-utilization.py` 期望按 rank 分文件的 `*-<N>.tsv`，
  而该门禁只写单个 `<tag>-stage.tsv`。「无空转」目前靠结构证据（nTZones=N、N 个 rank 绑定、zone
  均衡、每步全局集合通信跑满 100 步且 mpirun exit 0——有空转/死 rank 会挂在集合通信上）。修好前
  不要引用「rank verifier 已过」。
- **`wait --wait-timeout` 上限 600 s**：超过会以 "must be between 1 and 600" 被拒并平静返回 0，
  看起来像作业结束；长作业用多轮 `wait` 循环并读 `state` 字段判终态。
- **`jobs` 列表有滞后**：终态作业可能仍显示 active（`COMPLETED`/`NonZeroExitCode`）、刚提交的可能
  暂缺；**状态以 `job <id>` 为准**。一个作业终态后再提交下一个，避免并发踩 `build/app`。
- **HIP 臂一旦 NaN 会 rc=1**：`ResidualTask` 的 `NotANumber` Fatal 终止 mpirun，门禁脚本 `set -e`
  直接退出，不写 `cross-backend.tsv`/`device-path.txt`。诊断作业要自行先把 `trace-lines.txt` 落盘
  （`of-nantrace.slurm` 的做法），并把二进制新鲜度绑定到新 trace 字符串（如 `TRACE_UPD_POST`）。
- **`trace-lines.txt` 的 grep 白名单不含 `TRACE_QSUM`/新标记**：`of-nantrace.slurm` 只收集
  `TRACE_UPD|TRACE_RHS|TRACE_LUSGS|TRACE_ZEROGHOST|non-physical state`。新增 trace 标记时要么改
  集群脚本的 grep，要么直接从 `evidence/gate/<jobid>/xb/cpu.log` / `xb/hip.log` 提取（OpenAPI
  `download` 可拉回）；判断二进制新鲜度时以日志里实际出现新字符串为准。
- **快照携带 `.git_commit`**（`git stash create` 的树 sha + HEAD），`of-sync-src.sh` 会写进 `src/REVISION`，
  证据里就能对上未经提交的诊断树。

### 文档
- **文档根改名连带目录级路径**：`doc/`→`docs/` 时除 markdown 链接外还要改 CI 的 `cd`、
  `.readthedocs.yaml`、`docs/Makefile`、`tools/verification/contracts/**` 的 `references`；
  `scripts/check-doc-paths.py` 覆盖两类错误。
- **Living TODO 是活的 handoff**，phase plan 是长期计划，AI_CONTEXT 只做导航与当前状态；
  不要逐日堆积 slice 记录，证据放 `evidence/`，可复用经验放 `DEVELOPMENT_PRINCIPLES.md`。

### bash 与协作
- **bash `local` 同一语句内不能引用刚声明的变量**：`set -u` 下
  `local tag="$1" dir="$EV/case-$tag"` 会报 `tag: unbound variable`——同一条 `local` 的多个赋值
  是**同时求值**，必须分行写；互不引用的 `local a=$1 b=$2` 安全。后果不只报错：若这段在计时之后
  执行，作业状态 FAILED 但数据已落盘且有效，先看 `summary.tsv` 是否完整再决定是否丢弃。
  排查：`grep -n 'local .*=.*\$' script.sh`。
- **作业脚本里 `mpirun ./rank.sh` 要求 `rank.sh` 与 cwd 同目录**：`rank.sh` 在 `$SCRIPTS` 下，
  但 `mpirun` 的相对路径按**当前工作目录**解析，必须
  `cp "$SCRIPTS/rank.sh" "$EV/rank.sh"; chmod +x` 后再 `cd "$EV"` 执行。漏了只在 mpirun
  那一步失败（`could not access an executable: ./rank.sh`），前面的检查全过，容易误判为环境问题。
- **多个 agent 共享工作树时不要用 `git add -A`**：会把别人未提交的改动扫进自己的提交。
  提交前 `git status --short` 逐个确认归属，只 `git add <具体路径>`。已推送且混入时不要重写历史，
  改用说明性提交澄清。

## 6. 本文维护规则

- **不新建 dated handoff**：每次会话结束就地更新 §4（任务指针）和 §5（新坑）。
- §1/§2 只在环境或固定路径变化时改，并同步 `runbook` 与 本文 §1。
- 能力边界、性能数字、Phase A–F 进度不写进本文，避免与 todo 双份维护。
- 坑按主题分组（Device 路径 / 测量与工具链 / 集群作业 / 文档 / bash 与协作），
  不再用连续编号；旧的「坑 12 / 19 / 31」等引用已全部改写成主题名。

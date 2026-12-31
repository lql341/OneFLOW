# OneFLOW Living TODO

本页跟踪 [Phase Plan](oneflow-development-plan.md) 的当前切片。父项和子项沿用计划编号；更细的执行步骤记在对应子项下。当前验收完成后移出本页，将复验结论和证据索引留在计划或对应报告。

## 当前状态（2026-12-30 第六轮：NS LU-SGS 设备扫建成，kernel 与 host 逐位一致，~3.9×）

分支 `dev`，基线是 F2 修复（`f9956f68c`，NaN 根因与修复证据见 L4 小节）。2026-12-29 判别实验
（作业 `133159661`：HEAD + `TRACE_QSUM` 诊断，stash 树 `40d30556`，binary `b42f6a09`，b13r4n17，
8 rank / 1 DCU / 8 步两臂 trace）回答了上一轮设计的问题，答案是**不同**：step 1 host 更新后的 q
校验和（每方程 `sum/abs/max`，owned cells、同一 host 串行归约、无 D2H）在 **8/8 rank 全部不同**，
64/64 个 (step, rank) 对有差异、首个差异就在 step 1。eq3（w 动量）8/8 rank：rank 0/1/6/7 的
`|sum diff|` 达 4.6e-9–4.0e-8，rank 2–5 在 1e-17 量级（这些 zone 的 w 场本身 ~1e-16，是抵消噪声）；
rank 0/1 另有 eq0/eq2/eq4（eq0 `|sum diff|` 1.5e-11–3.6e-11，相对 ~1e-15），rank 7 的 eq0/eq4 仅 max
不同。同一作业的探针行免改动地补充了链路位置：step 1 两臂 `timestep` 逐位相同；`TRACE_RHS AFTER_INV`
探针值 8/8 rank 已不同；`AFTER_VIS` 在其上新增差异方程；`AFTER_SRC`≈`AFTER_VIS`。res.dat：step 1 只有
res4 差 8.738e-14（res1/2/5 逐位相同），step 2 起 res2/res5 线性漂移，step 8 residual 1.406e-12 fail、
aero 0、device-path usable（NaN 修复保持）。**结论：第二偏差在 step 1 的 RHS 链（无粘残差项或其设备
梯度输入）就有真实差，不是范数口径；eq3 先可见，eq0/eq4 经块 LU-SGS 耦合进入。1 zone 逐位通过
（3.2e-20）⇒ 偏差是分区路径特有、roundoff 量级，嫌疑集中在接口邻域的设备梯度/无粘通量，而不是宏观逻辑错。**
**8 zone 仍未通过，不得声称 8 zone 通过、不得引用 8:1。当前 SHA 以 `git rev-parse --short HEAD` 为准。**

**2026-12-29 主线切换（用户决定）**：核心问题定为「3D 算例 HIP 太慢」。加速器主线从第二偏差定位切到
**B.5 性能线：LU-SGS（HIP 侧 ~53%）与 `rhs_viscous`（~19.5%）一起设备化**。上方的第二偏差判别结论
保留为已记录事实；其邻域二分降级为后续/并行事项，8 zone 门禁在最终收口前仍必须过。性能开发以
1 zone（L1–L3 逐位基线）为主验证场，1 zone / 8 zone 两个口径测速。

**性能探针（2026-12-29，集群侧 `of-perfprobe.sh`，`OF_VIS_MODE=selfcheck|consume` 两轮）**：
- `133175342`（selfcheck）：HIP 臂显式开 `ONEFLOW_ENABLE_UNS_HIP_VISFLUX=1` + selfcheck，device 与
  host 在同一状态上各算一遍粘性通量并 in-place 比对——64/64 个 (step,rank) 摘要
  `differing_faces=0、worst_rel=0、nonfinite=0`（**逐位一致**）；host 结果被消费，门禁三判据与基线相同。
- `133177700`（consume，b14r3n19，binary `2b06b062`）：device 结果被真实消费——门禁三判据**逐位不变**
  （residual 1.406153e-12、aero 0、res.dat 与判别轮逐字节相同）；stage 计时（8 步累计）
  `rhs_viscous` 5030.64→859.07（**~5.9×**）。粘性 device kernel 本已存在（`UNsVisFlux::CalcVisFluxHip`），
  但不在 `HipProductionPolicy.h` 生产白名单（显式 `=1` 才启用）——这就是它一直走 host 的原因。
- **LU-SGS 分层 census（`UNsLusgs::Init` 只读打印，同作业）**：每 rank 36,864 cell，**96–116 层/方向**，
  中位 200–390 cell/层、最大 ~940；与历史 1 zone「221 层、~1300 cell/层」按 O(n^(1/3)) 自洽。
  launch 预算 ≈ 8 rank × 2 扫 × ~110 层 ≈ 1.8k 次/步，相对 host 扫 ~790 ms/步可忽略。
  **B.5.1 立项判定：GO（按层并行设备化，复用 `SweepLevelSchedule.h` 的 CSR+分层）。**
- 8 zone LU-SGS host 实测（本作业）：lower+upper 两臂几乎相同（6260 vs 6325 ms/8 步 ≈ **782/791 ms/步**），
  零设备代码；`calc_time_step` 也在 host（~151 ms/步，两臂相同，白名单里的 resident time-step 只覆盖
  macro-step 路径）；`lusgs_update_flowfield` ~100 ms/步（host）。
- **两个新发现的地雷**：
  1. **SA 设备扫是死代码**：`turblu.numberOfSweeps` 全仓库无任何赋值（全局零初始化 = 0），而
     `UTurbLusgs::SweepHip` 的守卫是 `!= 1` ⇒ 恒拒。白名单里的 `ONEFLOW_ENABLE_UTURB_HIP_LUSGS`
     实际从未生效；B.4.2 的「LU-SGS 接线」需把守卫改成 `> 1` 才拒绝、重新过门禁（独立切片）。
     真实扫数来自 `SweepState::nSweeps`（TimeIntegral.cpp:54，=1）。
  2. 探针第一版把层数打印放在 `SweepHip` 的 schedule 构建里，正因上面的死守卫从未执行——已移到
     `UNsLusgs::Init()`（每步必经）。

**下一步（2026-12-31 下午改写；1、2、4 已完成，见下）**：
1. ~~粘性门禁阶梯 → 白名单~~（已完成，`133286598`/`133309028`/`133319666`）。
2. ~~LU-SGS 设备化主构建~~（已完成，见下方两段）。
3. SA 扫守卫修复（`!= 1` → `> 1`）：**降级**。参考价值已兑现（NS 扫的 per-level launch 模式来自它）；
   移植价值目前为零——旗舰 `TimeIntegral::Lusgs()` 任务链里**没有 SOL_TURB**，SA 方程在这条链上
   根本不解（tasks.tsv 无 SOL_TURB），点亮它也不会影响任何生产路径。等有算例在 LU-SGS 链上解 SA 再做。
4. ~~`calc_time_step` 设备化~~（已完成：`ONEFLOW_ENABLE_UNS_HIP_TIME_STEP_LUSGS`，480/480 逐位）。
5. **流场更新设备化**（已完成：`ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS`，160/160 逐位）。
6. ~~Release 口径收口：时间步 + 更新两条设备路径走标准阶梯后入白名单~~（已完成，`133420348`，见下方
   「2026-12-31 白名单阶梯」；Release 口径阶梯表已填）。
7. **LU-SGS 扫的 launch/staging**：每 rank 每扫 ~110 层 = 110 次 tiny launch（中位 200–390 cell/层），
   8 rank 共卡后两扫 54 ms/步是 HIP 臂最大项；候选：持久 kernel + 设备内全局 barrier（grid 必须按
   occupancy 定尺寸，否则死锁）或 HIP graph 一次 launch 回放整条层链（拓扑固定、参数持久）。
   每次扫的 q/dq/rhs 上传（~5.7 MB/rank/扫）可改绑常驻 q/双向 level 缓存。
8. 粘性阶段 host 开销 ~28 ms/步：host 温度梯度 `ut_grad`（~12 ms，可直接复用 device Green-Gauss，
   nEqu=1 跑 tempr）、`v_upload/v_download` + `flux_assembly`（~10 ms，面通量留在设备上直接累加进 residual）。
9. ~~CPU 臂边界 BC 固定成本 ~0.97 s/步的归因~~（已完成，见下方「边界 BC 归因」）：全部是 `FarFieldBc` 的
   `pow(1+2⁻⁵², 2.5+ulp)` 落在 glibc 2.17 的临界区慢路径，~155 µs/次——**平台 libm 伪影**，不是算法。
   8 核 CPU 基线因此是「含伪影 555 / 去伪影 ~261 ms/步」两个口径；修复（换 libm / vendored 正确舍入 pow /
   改 `FarFieldBc` 算术）会动 host oracle 的浮点路径，**需显式评审后另起切片**。

**2026-12-30 LU-SGS 设备扫首版（HEAD `932aa5ced` + 新 kernel，作业 `133276462`/`133277039`）**：
按上面第 2 条建成——`NsLusgsSweepView`（AccelViews.h）+ `LusgsSweepLevelKernel`（HipFluxBackend.hip，
逐项转录 host 走法并注释源函数）+ `HipFluxBackend::CalcLusgsSweep`（拓扑/几何缓存 + 每步上传）+
`UNsLusgs::SweepHip`（显式 `ONEFLOW_ENABLE_UNS_HIP_LUSGS`，host 循环提取成 `HostLower/UpperSweep`
供 selfcheck 复用）。守卫吸取 SA 地雷教训用 `numberOfSweeps > 1`（运行时 0 仍是单扫）。
- **selfcheck（`133276462`，OF_LUSGS_MODE=selfcheck，binary `610dfbb8`）**：128/128 个
  （2 扫 × 8 步 × 8 rank）`LUSGS_SELFCHECK` 摘要 `differing=0、worst_abs=0、worst_rel=0`——
  **kernel 与 host 扫逐位一致**；host 结果被消费，门禁三判据不变。
- **consume（`133277039`，binary `26fb830`）**：device 扫结果被真实消费，门禁三判据与 res.dat 仍
  **逐位一致**（residual 1.406153e-12、aero 0）；stage（8 步累计）：LU-SGS 上下扫 CPU 6245.7 →
  HIP 1605.4（**~3.9×**，780.7→200.7 ms/步）；HIP 臂顶层 ~1167 → ~576 ms/步（对 visflux-only 轮再快
  ~2×，对 CPU 臂 ~2641 ms/步约 **4.6×**）。口径注意：8 rank/1 DCU 下 `hipDeviceSynchronize` 是设备级
  （两扫 1121/484 ms 的不对称含跨 rank 等待），per-call staging（q/dq/rhs 等平面 + 每方向 level 重传）
  与 ~110 launch/扫/rank 都还没优化——3.9× 是**保守下限**。
- 构建教训：**头文件类里的前向声明 + `unique_ptr` 成员在 GCC 16 下会在每个只包含头文件的 TU 实例化
  deleter**（本地 clang 不报）；修复 = 既然 `DeviceBuffer` 在 `HipFluxBackend.h` 已是完整类型，就把
  storage 结构**按值定义在头文件**（SA 后端用前向声明+析构外置的模式是因为其头文件不含 DeviceBuffer）。

**2026-12-30 门禁阶梯完成（两项 device 路径已全部过审入白名单）**：
- **1 zone 200 步 full-dev 门禁（`133286598`，b13r1n04，binary `12dc9c7d`）**：residual
  **2.202286e-20 PASS**（行 167 场 6）、aero `0`、device-path 三判据 yes、无 hook decline。
  stage（200 步累计）：LU-SGS 扫 1,388,058→472,441 ms（**~2.9×**）、`rhs_viscous` 970,892→142,887
  （**~6.8×**）；CPU 臂 ~105 分钟 vs HIP 臂 ~28 分钟（**~3.7×**，但见下方 CPU 臂异常）。
- **CPU 五算例（`133309028`）**：normal **5/5 PASS** + strict **5/5 PASS**（构建自同一快照、
  `ONEFLOW_ACCEL_BACKEND=CPU`）。
- **HIP contract test（`133319666`，从新鲜解包目录运行）**：`preflight=0 config=0 build=0 test=0`，
  含 GoogleTest PASSED 校验。
- **白名单已入**（`HipProductionPolicy.h`）：`ONEFLOW_ENABLE_UNS_HIP_LUSGS` 与
  `ONEFLOW_ENABLE_UNS_HIP_VISFLUX`——backend=HIP 即默认启用，显式 `=0` 仍可单独关闭；
  per-hook 守卫（nEqu==5、VIS_STD、单扫、面压模式 0/1）继续兜底回退 host。
- **新异常（待独立二分）**：1 zone CPU 臂今天 **~31.5 s/步**（历史 7.2 s/步，~4.4×），8 zone CPU 臂
  每 cell 也一致偏慢 ~4×；嫌疑：2026-12-28 合并带入的 host flags（`-fopenacc -foffload=disable`）/
  geometry 改动或节点类差异。**端到端 ~3.7× 含此异常（CPU 臂偏慢会高估比值）；阶段级 2.9×/6.8× 是
  同作业同节点数据，可信。** CPU 臂慢因未定位前，不更新 2.42× 的对外结论。
- **ParaStor 坑（本轮大量时间花在这）**：`of-sync-src.sh` 的整树换名（rm+mv）后，**部分计算节点**对
  `src/OneFLOW` 下文件报 ENOENT（登录节点视图完好；sync 自己的 find 正常、同作业随后 ls 失败；
  直接解包同一 tarball 到新目录则一切正常）。表现为 `euler-dcu-gtest.slurm` 内直接执行的
  `dcu-preflight.sh` "No such file"。**workaround**：需要直接执行的脚本从新鲜解包目录跑
  （`133319666` 的做法），或把全部工作放在 sync 同一作业内（既有 gate 脚本模式）。

（这里原有的三条「下一步」已被页首「下一步（2026-12-31 下午改写）」取代：CPU 臂慢因已定位为 -O0 构建，
`calc_time_step` 已设备化并过白名单，SA 扫守卫修复已降级。）

**2026-12-31 多卡 + 时间步设备化（commit `42bb0d077`，作业 `133399190`/`133403113`/`133404071`）**：

**多卡（`133399190`，4 节点 128 核 16 DCU，每卡 8 rank，rank 按 local rank % 4 撒到本节点 4 卡）**：
32-zone/4 卡、64-zone/8 卡、128-zone/16 卡，各 100 步，zone=rank 且 manifest 全过。
| 配置 | CPU ms/步 | HIP ms/步 | CPU/HIP |
|---|---:|---:|---:|
| 32 rank / 4 卡 | 1,017.4 | **390.0** | 2.61× |
| 64 rank / 8 卡 | 518.8 | **206.4** | 2.51× |
| 128 rank / 16 卡 | 266.5 | **113.8** | 2.34× |
对照单卡阶梯：32 rank 单卡 793.7 → 4 卡 390.0（**2.04×，卡数近线性**）；128 rank 4 卡
(32 rank/卡) 328.2 → 16 卡(8 rank/卡) **113.8**（2.88×）——**卡间扩展在 8 rank/卡 配对下近线性**。
同样 294k cell，16 卡 113.8 vs 1 卡 8-zone 444.5（**3.9×**）。新发现：64-zone aero fail
（1e-6，32/128-zone 均过——64 zone 分区特异，待查）；residual fail 3e-11 为已知第二偏差。

**时间步设备化（`133403113`/`133404071`，显式 `ONEFLOW_ENABLE_UNS_HIP_TIME_STEP_LUSGS`）**：
per-cell kernel 逐项转录 host per-face 谱循环（visSRModel 2/3，model 1 因 host 读 stale
nscom.gama 刻意不转录、走 host 回退）。selfcheck **480/480 逐位一致**（invsr/vissr/timestep
全 0）；consume 门禁与改前 20 步**逐位一致**（residual 4.485883e-12 同值）；`calc_time_step`
**151.0 → 7.8 ms/步（~19×）**，HIP 臂顶层 ~444 → **~318 ms/步**；8c/1d 比值 5.6× → **~7.8×**。
坑：**纯输出 DeviceBuffer 也要在 launch 前 Resize**——首版漏了导致 kernel VMFault（`133401947`）。
**已于 2026-12-31 入白名单**（`133420348`，见下）。

**流场更新设备化（`133409377`，显式 `ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS`，`UPDATE_FLOWFIELD_LUSGS`
专用）**：`FlowFieldUpdateKernel` 按 host 运算顺序逐项转录 `NsUpdate::CalcFlowField`
（`PrimToQ`→`+= dq`→`QToPrim`，含 host 对 `tempr` 的空操作与 `density<=0||pressure<=0` 非物理守卫：
守卫触发时 kernel 只置 status、不回写，入口返回 false、host 走原路径做 probe/fix）。
selfcheck **160/160 逐位一致**（20 步 × 8 rank，`differing=0、worst_rel=0`）；consume 的
res.dat 与改前（`133404071`）**逐字节相同**；`lusgs_update_flowfield` **42.0 → 1.55 ms/步（27×）**
（upload 1.0 / kernel 0.05 / download 0.35）。守卫：5 方程、`nBEqu==nEqu`（`PrimToQ` 的额外方程
分支无转录）、`nTModel==1`、`chemModel==0`、单网格层；trace 开启时走 host。
**已于 2026-12-31 入白名单**（`133420348`，见下）。

**2026-12-31 32核 vs 1卡实测（`133385503`，b14r1n13，HEAD `103226075`，20 步两臂同作业）**：
回答"32 核对 1 卡是多少"。**集群 QOS 硬性限制 cpu:dcu ≤ 8:1**（8 核+1 卡可提交、9 核即拒——
这就是「1 DCU 槽 = 8 核」的底层规则），因此按规则申请 32 核+4 卡、HIP 臂用
`HIP_VISIBLE_DEVICES=0` 把全部 rank 钉到其中 1 张卡，其余 3 张闲置。32-zone fixture 按
runbook §1b 现做并过校验（`MULTIZONE_FIXTURE_PASS`，32 zone/73,434 接口面）。
- **32核 vs 1卡 ≈ 1.12×**（CPU 32 核 21,329 ms vs HIP 32 rank/单卡 19,094 ms，20 步阶段合计）。
  **两臂都在慢速节点上**：32 核 CPU 臂 ~1,066 ms/步仍带 ~2.8× 异常水分，修正后干净 CPU 约
  380 ms/步 vs HIP 955 ms/步 ⇒ **干净值约 0.4×（CPU 反超 ~2.5 倍）**。
- **CPU 8→32 核扩展 2.33×**（次线性：8 核 2,486 → 32 核 1,066 ms/步，同作业同节点）。
- **HIP 32 rank 挤 1 卡反而慢 2.1×**（451 → 955 ms/步）：`gradient_mirror` 38→4,330 ms、
  `calc_boundary` 76→4,894 ms 爆炸——**设备共享争用是 1 卡扩展的硬瓶颈**，8 rank/卡是甜点，
  与集群 8:1 槽位设计自洽。
- 8核/1卡同作业对照：CPU 2,486 vs HIP 451 ms/步 ≈ 5.5×（同样带 CPU 臂水分；干净估计 ~2×）。
**结论：32 核对 1 卡无优势（修正后 CPU 反超）；32 核的公平对手是 4 卡（D 线多卡，未做）。**
同作业 residual fail 4.2e-12（已知 8/32 zone 第二偏差，与测量无关）、aero 0、device-path yes。

**2026-12-31 CPU 强扩展阶梯（`133387400`，e05r1n11–14 四节点 128 核 16 DCU，HEAD `103226075`，
每档 100 步、zone 数=rank 数、manifest 全过）**——**-O0 host 口径，绝对值已作废，见下方「重大修正」；
只保留形状作参考**：8/16/32/64/128 zone 全部按 runbook §1b 现做
（接口面 52,946/73,434/101,882/135,786），每 rank 恰一 zone、零空转。注意 OpenAPI 的
`--cpus/--dcus` 是**每节点**值：4 节点 128 核 16 卡要写 `--nodes 4 --cpus 32 --dcus 4`。

| 核数 | CPU ms/步 | HIP ms/步（每节点 dev0） | CPU/HIP |
|---:|---:|---:|---:|
| 8 | 2,501.0 | **444.5** | 5.63× |
| 16 | 2,008.8 | 937.2 | 2.14× |
| 32 | 1,019.1 | 793.7 | 1.28× |
| 64 | 513.8 | 195.5（2 卡×32 rank） | 2.63× |
| 128 | **269.3** | 328.2（4 卡×32 rank） | 0.82×（CPU 反超） |

- **8 核 1 卡 = 444.5 ms/步**（同作业 100 步）；**交叉点：1 张 DCU（含其 8 核 host）≈ 64–128 核
  纯 CPU 之间**（444.5 落在 513.8 与 269.3 之间，约 96 核等价）。128 核纯 CPU 比 8核1卡快 1.65×。
- CPU 扩展形状：8→16 仅 **1.25×**（16-zone 拐点，18,432 cell/zone），16→32 1.97×，32→64 **1.98×**，
  64→128 **1.91×**——32 核以上**接近线性**；8→128 合计 9.29×/16×（58% 效率）。
  修正之前的判断：**“CPU 8→32 次线性后不再涨”不成立**，32→128 依然近线性。
- HIP 臂（附带）：单卡上 16/32 rank 劣化（937/794 vs 8 rank 的 444.5）；跨节点后 64 rank
  （2 卡×32 rank）195.5、128 rank（4 卡×32 rank）328.2——**每卡 32 rank 反而比每卡 16 rank 好**，
  设备争用画像与单节点测试不一致，待 D 线系统研究，暂不引申。
- 口径：CPU 臂慢速异常仍未二分（e05 与 b13/b14 节点的 8 核 CPU 均为 ~2,500 ms/步，跨节点一致
  ⇒ 更像代码侧而非节点侧）；阶梯**内部**同节点同作业，形状与交叉点可信，绝对值对外引用仍等二分。

**2026-12-31 下午重大修正：「CPU 臂慢速异常」= 工作区构建的 host 代码没有 -O。上面整张阶梯表
与所有 CPU/GPU 比值作废（只能作为 -O0 口径的历史记录引用）。**
根因：`build-accel.sh` 从不传 `CMAKE_BUILD_TYPE`，CMake 对 host 代码不加任何 `-O`（GCC -O0），
只有 HIP flags 被 `OneFLOWAccelSDK.cmake` 补了 `-O3`（`evidence/gate/133404071/configure.log`：
`CMAKE_CXX_FLAGS = -fopenacc -foffload=disable`、无 RELEASE flags）。CI 脚本都传
`-DCMAKE_BUILD_TYPE=Release`，工作区流程把它丢了。已修：`build-accel.sh --build-type`（新选项）、
`OneFLOWAccelSDK.cmake` 无论构建类型都加 `-fno-fast-math -ffp-contract=off`（原来只在无构建类型时
连带加，一旦设 Release 就会丢掉这两个设备 FP 安全 flag）。**数值等价证据**（`133410653`/`133411999`）：
Release 下两臂 res.dat 与 -O0 构建**逐字节相同**；LUSGS 320/320、TIMESTEP 480/480、UPDATE 160/160、
粘性全 PASS，`worst_rel=0`。经验已写入 `DEVELOPMENT_PRINCIPLES.md` §9。
- **Release 口径 8 zone / 8 rank（20 步，`133411999`，HIP 臂消费时间步+更新两条设备路径）**：
  HIP 臂顶层 ~139 ms/步（update_residuals 40.5、LU-SGS 两扫 54.4、接口等待 18.0、时间步 6.4、
  post 5.6、更新 2.1、边界 1.7），墙钟 2.23 s；CPU 8 核 ~566 ms/步、墙钟 11.47 s ⇒ **~4.1×/步、
  5.1× 墙钟**（100 步复测 `133413563`：墙钟 55.49 vs 10.83 s，~5.1×）。
- **CPU 臂的真 straggler：不是单个 zone，而是一类总量固定的边界面**（per-rank stage 表，`133413563`
  五档全部核对）。`boundary_calc_face_bc` 的大项出现在**一半的 zone** 上：g8 的 rank 2/3/4/5 =
  242/284/238/201 ms/步，rank 0/1/6/7 ≈ 0.3 ms/步并在 `interface_host_mpi` 等 283–294 ms/步（rank 3
  的接口等待 ≈ 0.3，它就是被等的那个）。各档 per-rank 求和恒为 **967–976 ms/步**，与 1 zone/200 步 CPU 臂的
  965 ms/步（`133286598`，-O0）一致 ⇒ 这是整张网格的固定成本，**与分区数、与 -O 级别都无关**（-O0 与 -O3
  同值 ⇒ 不是能被编译器优化的算术；归因见下方「边界 BC 归因」：`FarFieldBc` 的 `pow` 落在 glibc 2.17 临界区
  慢路径）。慢 zone 只有 1.3k–1.8k 个远场面，每面 ~161 µs；wall / symmetry / outflow / interface 每面 0.04–0.06 µs。
  merged = max over ranks 的表会把不同 rank 的大项并排显示，造成「只有 rank 3 慢」的错觉：**边界/接口等待的
  归因必须看 per-rank 表**。HIP 臂边界在设备上（1.6 ms/步），不受影响。
- **Release 口径阶梯（`133413563`，4 节点 128 核 16 DCU，`build-flags.txt` = `Release` /
  `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`；每档 100 步、zone=rank、manifest 全过；HIP 臂消费时间步+更新设备路径。
  HIP 每卡 ≥16 rank，只有 g8 是生产口径）**：

  | 核数 | CPU 墙钟 s/100 步 | CPU ms/步 | CPU 均衡计算 ms/步 | CPU 边界 straggler ms/步 | CPU 接口等待 ms/步 | HIP 墙钟 s/100 步 | HIP ms/步 |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | 8 | 55.49 | 555 | 261 | 284 | 294 | 10.83（8 rank/1 卡） | 108 |
  | 16 | 33.50 | 335 | 207 | 143 | 139 | 81.49（16 rank/1 卡，共卡退化） | 815 |
  | 32 | 20.78 | 208 | 104 | 113 | 117 | 730.29（32 rank/1 卡，共卡退化） | 7,303 |
  | 64 | 13.00 | 130 | 50 | 73 | 80 | 1,025.83（2 卡×32 rank，共卡退化） | 10,258 |
  | 128 | 7.86 | 79 | 25 | 45 | 51 | 940.73（4 卡×32 rank，共卡退化） | 9,407 |

  口径：CPU ms/步 = 墙钟/100（含 ~2 s 初始化）；「均衡计算」= update_residuals + LU-SGS 两扫 + 时间步 + 更新 +
  zero_dq，去掉边界 BC 大项后的 max over ranks；straggler/等待 = `boundary_calc_face_bc`/`interface_host_mpi`
  的 max over ranks。g64 的 aero 1e-6 fail 是已知的 64-zone 特异项，residual ~3e-11 fail 是已知的第二偏差，
  都与计时无关。
- **CPU 加速比分两段**。墙钟 8→16→32→64→128 = **1.66× / 1.61× / 1.60× / 1.65×**，8→128 合计 7.06×（16 核，
  44%）。去掉 straggler 的均衡计算 = 261 → 207 → 104 → 50 → 25 ms/步：**16 核以上每次翻倍 2.00× / 2.07× /
  1.99×，线性**；只有 8→16 是 1.26×——`update_residuals` 每 cell 从 3.7 涨到 6.5 µs（1.74×）、LU-SGS 从 2.75
  到 3.5 µs，而时间步每 cell 持平（0.33–0.36 µs），16 核以上每 cell 成本不再变化 ⇒ 是节点内活跃 rank 从 8
  到 16 时的资源争用（带宽/缓存），不是 MPI；g8 的数字占了半个节点的空闲资源。墙钟层次 ~1.6×/翻倍则全是
  straggler：均衡计算每翻倍减半，最慢 zone 的边界份额只按 1.99× / 1.26× / 1.54× / 1.63× 降
  （284→143→113→73→45），各档其余 rank 的接口等待恰好等于这份差值。
- **几核对 1 卡**：g8 HIP（8 rank/1 卡）= 108 ms/步（顶层阶段和 106，per-rank 109–112），落在 CPU 64 核（130）
  与 128 核（79）之间，内插 **≈ 90–110 核 ≈ 1 张 DCU**；若 CPU 臂没有边界 straggler，同一曲线给出 ≈ 35–45 核。
  8 核 CPU 对 8 rank/1 卡 = **5.1×**（墙钟 55.49 vs 10.83 s；阶段和 547 vs 106 = 5.2×），去掉 straggler ≈ 2.4×。
  粘性远场改走 `x*x*sqrt(x)` 的实验（`133428382`）实测 29.03 s/100 步 = 290 ms/步，对 1 卡 **2.7×**（见
  下方「远场幂形式改动实验」）。
  阶段级（g8，同作业两臂）：update_residuals 141→39（3.6×）、LU-SGS 两扫 105→57（1.85×）、时间步 14.6→6.0
  （2.4×）、更新 2.4→2.2、边界 284（straggler）→1.6。≥16 rank/卡的 HIP 档（730–1,026 s/100 步）是共卡争用数据，
  不能当多卡结论；**Release 口径的「每卡 8 rank」多卡数据尚未测**（`133399190` 是 -O0）。

**2026-12-31 白名单阶梯（`133420348`，b13r2n04，集群侧 `of-wlgate.sh`，HEAD `af57aee60` + 白名单改动，
stash 树 `af162cada`，binary `bd6ae4a3`，`build-flags.txt`：Release / `-O3 -DNDEBUG`）**：时间步谱
（`ONEFLOW_ENABLE_UNS_HIP_TIME_STEP_LUSGS`）与 LU-SGS 流场更新（`ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS`）
入 `HipProductionPolicy.h`——两道门禁的 HIP 臂**不带任何 `ONEFLOW_ENABLE_UNS_HIP_*` 显式开关**，仅凭白名单启用。
四段全过，任一段失败即停：
- **8 zone selfcheck（20 步）**：UPDATE 160/160、LUSGS 320/320、TIMESTEP 480/480，全部 `differing=0、
  worst_rel=0`；粘性 `SELFCHECK result=PASS` 160 / FAIL 0；阶段表 `lusgs_update_kernel`、`v_kernel` 与
  时间步设备行非零，`HIP_HOOK_DECLINED` 0 行；residual 4.485883e-12（与 `133411999` 同值）、aero 0。
- **1 zone / 200 步 full-dev**：residual **2.202286e-20 pass**（最坏在第 167 行第 6 列，与 12-30 白名单门禁
  `133286598` 逐位同值 ⇒ 新入两条路径不改变结果）、aero 0、device-path 三判据 yes、0 hook decline。
  墙钟 CPU 772.71 s vs HIP 183.78 s（**4.2×**，1 核 / 1 卡）；阶段级 ms/步：残差 1681→459（3.7×）、
  LU-SGS 两扫 1019→426（2.4×）、时间步 90→8.1（11×）、更新 22→6.4（3.5×）、边界 1018→27（37×）。
  CPU 臂边界 1018 ms/步 再次坐实「固定成本与 -O 无关」。注意：`cross-backend.tsv` 的 `flow` 行是
  `binary_byte_diff`，从 `133286598` 起一直如此且不参与判负——这是已知的设计差异（HIP 在 restart dump 时把
  历史层重建成当前场，CPU 保留上一步历史；续算用的 level1 两臂机器精度一致），见
  [device-residency 设计页「flow.dat level2 差异定论」](../architecture/oneflow-3d-device-residency-design.md)。
- **CPU 五算例**：normal **5/5** + strict **5/5**（同一 Release 构建，约 3 min）。
- **HIP contract**（快照新鲜解包目录）：preflight/config/build/test 全 0，`DCU_PREFLIGHT_PASS expected_arch=gfx906`，
  15 tests PASSED。

首个作业 `133419411` 因脚本预建 run root 被门禁拒绝（build 正常），不是数值失败。至此 **1 核 / 1 卡 = 4.2×**、
**8 核 / 1 卡 = 5.1×**（均 Release 口径、含 CPU 臂边界固定成本）。节点拓扑实测（b13 系列）：Hygon C86 7185，
32 核 / 节点、无 SMT、1 socket、4 NUMA 节点——阶梯里的「核」就是物理核；8→16 时每 cell 成本抬高的具体资源
（带宽/缓存/NUMA 绑定）未归因。

**边界 BC 归因（2026-12-31 晚，`of-bcprobe.sh` / `of-fpenv.sh`，stash 树 `5d2f4ffb`，binary `5b600105`，Release，
8 zone / 20 步）**：`boundary_calc_face_bc` 按 BC family 分项（新 stage 行 `boundary_face_bc_<family>`）+
`BC_REGION_CENSUS` 面数普查（CPU 臂，两次作业同值）：

  | zone | 远场面 | farfield ms/步 | 每面 µs | 其它 family 合计 ms/步 |
  |---:|---:|---:|---:|---:|
  | 2 | 1,524 | 246–252 | 163 | 0.3 |
  | 3 | 1,827 | 296–298 | 162 | 0.2 |
  | 4 | 1,504 | 243–249 | 163 | 0.3 |
  | 5 | 1,289 | 208–210 | 162 | 0.2 |
  | 0 / 1 / 6 / 7 | 0（只有 wall + symmetry；7 还有 outflow） | 0 | — | 0.3–0.4 |

- 远场面**恰好只在 zone 2/3/4/5**，与四个「慢 zone」逐一对应。HIP 臂各 family 行全 0（边界全在设备上）。
- `LD_PRELOAD` pow 计时（`133423802`，res.dat 与不带 shim 的 CPU 臂逐字节相同）：四个带远场面的 rank 每步
  ~1,400–2,300 次 `pow`，**105–158 µs/次**，20 步合计 20.2 s ≈ 1.0 s/步，与边界计时逐 rank 吻合；provider
  `/lib64/libm.so.6`；同环境微基准 `pow(1+1e-9, 2.5)` 等只要 **63–77 ns**。
- 排除浮点控制状态（`133424633`）：MXCSR 在 loader 时 0x1fa0、首次 pow 时 0x1fa1（无 FTZ/DAZ），同进程内
  「原样 → 默认 → FTZ|DAZ」切换时每次 pow 都还是 154–168 µs；`hipInit(0)` 前后的微基准都是 ~65 ns。
- **参数级定位（`133424950`）**：`FarFieldBc` 实际调的是 **`pow(1 + 2⁻⁵², 2.5 + 1ulp)`**（自由来流密度精确到
  末位，结果 `1 + 3·2⁻⁵²`），**同一组参数重复 2000 次仍是 153 µs/次** ⇒ glibc 2.17（CentOS 7.6）`pow` 的临界区
  （x 离 1 仅 1 ulp）多精度慢路径；`x = 1+1e-9` 不进临界区所以只要 63 ns；glibc ≥ 2.28 的 pow 没有慢路径。
- **结论**：CPU 臂阶梯里的边界成本是**昆山平台老 glibc 的 libm 伪影**，不是求解器算法或分区问题（wall /
  symmetry 每 ~1k 面只要 0.08 ms/步）。去伪影后 8 核 CPU ≈ 均衡计算 261 ms/步、每卡等价 ≈ 35–45 核。
  修复会改 host oracle 的浮点路径（换 libm / vendored 正确舍入 pow / 改 `FarFieldBc` 算术），需显式评审后
  另起切片；在此之前 CPU 数字一律注明「含 glibc 2.17 pow 伪影：8 核最慢 zone ~0.29 s/步」。
- **替代形式与端到端 A/B（`133426004` paired-ab，`133426565` 按步探针，均不重建、仅 `LD_PRELOAD` shim，
  8 zone / 8 rank / 100 步，Release）**：
  - 伪影**不随步数消失**：`133426565` 每 ~1,845 次调用一个块，100 步的全部块都是 153–158 µs/次、
    x 始终 `1+2⁻⁵²`。plain 8 zone 100 步 mpirun 墙钟 64.6 s（含启动），首个打印 rank 的 5 个
    20 步区间各 10.96–11.30 s。
  - 候选形式在真实调用流上与 glibc 2.17 `pow` 的逐位比较（20 步，129,024 次 y≈2.5 + ~31k 次 y≈1.4）：
    `x*x*sqrt(x)` **100% 差 1 ulp**（最低位，`1+3ε → 1+2ε`）；`exp(y*log(x))` **100% 逐位相同**，且 100 步
    plain vs `exp(y*log(x))` 的 res.dat 全部 100 行 `worst_rel=0`。
  - 但 glibc 2.17 的 `exp` 对极小参数也有临界区慢路径：`exp(y*log(x))` 在此 **29 µs/次**（比 pow 快 5.2×，
    不是真快）。端到端：**55 s → 32.7 s / 100 步（1.68×）**，其中剩下 pow 5.4 s + 均衡计算 ~26.5 s。
  - 推算（非直接实测）：若 pow ≤0.2 µs/次，8 核 CPU ≈ 26.5–27 s / 100 步（≈ 270 ms/步，≈ 2.1×）；阶梯变成
    ~270 / 215 / 112 / 58 / 33 ms/步；8 核对 1 卡 5.1× → ~2.4×，1 核对 1 卡 4.2× → ~3.1×（1 zone 3.86 → ~2.84 s/步）。
    HIP 臂不变（设备 pow，108 ms/步）。
  - `x*x*sqrt(x)` 虽然是纯算术（会最快），但它改动物 oracle 的每一位远场值；真正干净的做法是**没有慢路径的现代
    libm pow**（glibc ≥ 2.28 / CORE-MATH 式正确舍入实现），预期逐位相同但 glibc 2.17 的 pow 并非 100% 正确舍入
    （最大 0.523 ulp），要过标准阶梯和 strict 1e-15 基线才能确认——都未实测。
- **远场幂形式改动实验：粘性路径也走 `x*x*sqrt(x)`（2026-12-31 晚，`133428382`，`of-ffpow.sh`，快照 stash 树
  `157a83d2`，binary `34619add`，Release：host `-O3`、HIP `-fno-fast-math -ffp-contract=off`；**源码改动未提交**，
  等基线决策）**：host `FarFieldPower` 去掉 `vismodel == INVISCID` 守卫，device `BoundaryPower` 去掉 `inviscid`
  参数（三处调用点同步）——两边必须同改，否则重演 B.4.1 的「两臂差 1 ulp」。阶梯 selfcheck 8 zone/20 步 →
  scale 8 zone/100 步 → gate 1 zone/200 步 → cpureg，每站把新两臂与旧两臂逐值对比（`oldnew-<tag>.tsv`：
  res/turbres/aero 文本逐值，`restart/flow.dat` 按 float64 字）。
  - **性能（实测）**：CPU 臂 8 zone/100 步 `Time elapsed` 55.49 → 29.03 s（**555 → 290 ms/步，1.91×**）；
    `boundary_face_bc_farfield` 在 zone 2–5 由 246–298 ms/步降到 0.15–0.21 ms/步，`calc_boundary` 每 rank
    3.2–4.2 ms/步；1 zone/200 步 772.71 → 585.07 s（3,864 → 2,925 ms/步，远场行 940 → 0.74 ms/步）。
    HIP 臂不变（183.48 s）。8 核对 1 卡 5.1× → **2.7×**。
  - **一致性（实测）**：selfcheck UPDATE 160 / LUSGS 320 / TIMESTEP 480 全部 `differing=0、worst_rel=0`，粘性
    160 PASS/0 FAIL，0 `HIP_HOOK_DECLINED`；1 zone/200 步跨后端 residual 2.202286e-20（row 167/field 6）、
    aero 0——与改动前同一个两臂差，host/device 对齐保持。
  - **与原形式的数值差异（实测，两臂同幅）**：m6wing 1 zone/200 步的 res（1200 值）、turbres（400）、aero（2800）
    **逐位相同**；8 zone 20 步与 100 步的 res、aero 同样逐位相同。重启场 `restart/flow.dat`（20 数组 × 317,952 字）
    113,313 字不同（1.78%），全部 ≤ 4.44e-16 绝对：ρ 与 ρE 的 6,144 个远场 ghost 值各差恰好 1 ulp（直接效应），
    ρu/ρv ghost 值 24/309 个差 ≤ 4 ulp，其余约 83k 字是内部单元里量级 < 1e-15 的 w 动量（自由流「数值零」）。
    **没有任何 ≥ 1e-12 量级的内部值改变**（新 HIP 臂 vs 旧 HIP 臂 113,716 字，同一最大差）。
  - **CPU 五算例（实测）**：normal 5/5；strict **4/5**——`plateuns2dslau2_34950_35000` 从 0.0（与基线逐位相同）
    变成 max_abs 1.437e-15（容差是绝对 1e-15）。新旧 res.dat 直接对比：该例能量残差 res5 = 3.29e-8，处在
    35,000 步后的舍入噪声底，续算第一步相对就差 1.3e-10，随后在 4e-18–1.4e-15 之间抖动，不是逐步放大。其余
    四例新旧最大绝对差 5.2e-18（plate）、6.0e-19（rae2822）、3.2e-17（turbplate）、5.4e-20（m6wing），都过 strict。
  - HIP contract 段因 cpureg 失败未跑（首败即停）；device 代码已编译并通过 200 步 full-dev 门禁。
  - **结论**：精度量级不变（两形式与精确 x^2.5 都相差 ≤ 1 ulp），但 oracle 的位变了；失败的那一例是处在
    舍入噪声底的续算，strict 对它本质是逐位可复现性检查（见 DEVELOPMENT_PRINCIPLES §9）。**采纳与否、是否
    重定该例基线由用户决策**；「快且逐位不变」只剩 vendored 正确舍入 pow 或 glibc ≥ 2.28 运行环境，均未做。
    若采纳：同一提交补 `FarFieldPower` 契约单测（γ=1.4 返回 `x*x*sqrt(x)`；与精确 x^2.5 相差 ≤ 1 ulp），
    并把 HIP contract 段跑完。

**第二偏差邻域二分（降级为后续，原设计保留）**：把 TRACE_QSUM 的 owned-cell 校验和推广到 `TRACE_RHS`
的 `AFTER_INV`/`AFTER_VIS` 点与梯度场，按内部 / 接口邻接 owned / 边界邻接 owned 分别归约，8 步 trace 比两臂
step 1。坑：`of-nantrace.slurm` 的 trace-lines.txt grep 白名单不含新标记，新行要从 `xb/cpu.log`/`xb/hip.log`
原始日志提取。**不要用 `ONEFLOW_UNS_STAGE_TRACE_FILE` 做 HIP 臂对比**（额外 D2H 镜像刷新，可能复现
`b8c5748c7` 之前的 host 覆盖问题）。

**合并后的两点事实（本轮首次在合并后 HEAD 上重建时测得）**：(1) 全量构建通过（sync 3 min +
configure/build 4 min），`codes/accel|ns|uns|residual|implicit` 与 11-29 完全相同；
(2) **CPU oracle 的 8 zone 残差与 `129295049` 相比不再逐位相同**（step 3：res1 差 1.4e-12 相对、res4 差
2.7e-9 相对，方程而异），来源是合并带入的 `codes/geometry`（101 文件）或
`codes/CMakeLists.txt`（host CXX flags 现为 `-fopenacc -foffload=disable`）。门禁两臂在同一作业同一二进制上比较，
不受影响；**但跨合并线的残差数字不可直接对比**。

**集群接入（2026-12-28 实测）**：OpenAPI（`--region 11250`）可用、队列空；SSH 后端在当前
环境不可用——本机 `~/.ssh/config` 无 `kseshell`/`zzeshell` 条目、无对应密钥，文档记录的
2026-11-27 那对密钥已于 **2026-12-27 到期**。日志查看改走 OpenAPI `logs --path`，或先重装
密钥再恢复 SSH 交互诊断（备份说明见 handoff §1）。本轮补充：`wait --wait-timeout` 上限 **600 s**
（超过被拒、静默返回），长作业用多轮 `wait`；`jobs` 列表有滞后（终态作业仍显示 active、
新作业可能暂缺），**状态以 `job <id>` 为准**。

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

**当前焦点**：B.4.1 的 L1–L3（1 zone / 1 rank）已全过；8 zone / 8 rank full-dev 的第 3 步 `-nan`
**已修复**（F2：粘性多区算例保留完整 host 接口交换），residual 从 `-nan` 降到 **1.406e-12**，距 1e-12 门禁
还差 1.4 倍。第二偏差已判别（`133159661`）：step 1 更新后两臂 q 已不同，差异从无粘残差链进场（见 L4）。
2026-12-29 起主线按用户决定切到 **B.5 性能（LU-SGS+粘性设备化）**，第二偏差邻域二分降级为后续
（状态块有完整设计）。2026-12-30：NS LU-SGS 设备扫与粘性 device 路径过标准门禁阶梯并入白名单；2026-12-31：时间步谱与
LU-SGS 流场更新同样过阶梯入白名单（`133420348`），`HipProductionPolicy.h` 现在随 backend=HIP 默认启用
全部四条 B.5 设备路径。8 zone 仍不过 residual 1e-12 门禁（200 步 1.406e-12、100 步 ~3e-11），是已知的
第二偏差，**不得声称 8 zone 通过**。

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
  - [ ] **L4 8 zone / 8 rank（未通过；第 3 步 NaN 已修复为 2026-12-28 的 F2，residual 1.406e-12 距 1e-12 门禁差 1.4 倍；2026-12-29 判别：第二偏差在 step 1 RHS 链进场，待按邻域二分）**：上述 L1–L3 都是 **1 zone / 1 rank**。8 zone 的 flagship full-dev 数值 fail。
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
  - **2026-12-28 诊断轮（昆山 8 rank / 1 DCU，HEAD `adcccbe96` + 诊断输出，数值逻辑零改动）——
    第 3 步 `-nan` 已定位到单一根因**，证据 `evidence/gate/<jobid>/`，`trace-lines.txt` 用
    `ci/kunshan/summarize-nan-trace.py` 汇总：

    | 作业 | 改动 / 目的 | 结果 |
    |---|---|---|
    | `133080823` | 第一版 trace（仅放开步数限制） | CPU 臂 **SIGABRT rc=134**：既有 `TRACE_INVF` 等读固定探针 254656，8 zone 每 rank 场长 ~4.4e4，**GCC 16 libstdc++ 默认对 `vector::operator[]` 断言**。给 `Grad.cpp`/`UNsInvFlux.cpp`/`UNsVisFlux.cpp` 6 处加范围守卫 |
    | `133082409` | 守卫 + 更新入口 census | step 2 更新入口：`q/gama/timestep` 有限，**`dq` 全 NaN（184320 = 36864×5，rank 4 为 7476 cell）**，位模式 `0x7ff8…`；但残差用了错名 `"rhs"`（注册名是 `res`）→ `nf_rhs=0` 是假阴性 |
    | `133084154` | 正确残差名 + 全部 LU-SGS 输入 + `TRACE_RHS` 逐项 | step 2：`res`（INV/VIS/SRC 三处）、梯度、`visl/vist`、`invsr/vissr/impsr` **全部有限**，仍只有 `dq` NaN |
    | `133084948` | LU-SGS 序列四个 census + 写时刻首病 cell | `LOWER_END` 干净、`UPPER_INIT` 干净、**`UPPER_END` 才 NaN**；首个 NaN 写在 **上扫掠第一个 cell（36863）**，其 `rhs/impsr/邻居 dq` 全有限 → NaN 来自 face 级量 |
    | `133085783` | 面循环末 `rhs0` 非有限时打印该面全部输入 | **8/8 rank 首病面的 ghost 邻居 `gama_rc=0`、`visl_rc=vist_rc=0`；4 个 rank 该 ghost `q` 也全零**。γ=0 ⇒ `c²=0` ⇒ Roe 权重 `x1=0/0`；ρ=0 ⇒ Roe 平均 `p/ρ=0/0`。**NaN 是 host 算出来的**（`-nan`/0xfff8 为 x86 不定值），step 3 的 `0x7ff8` 只是 NaN 上传设备再镜像回来的载荷 |
    | `133087153` | 零态 ghost census，四个时点 | `CALC_BOUNDARY_END`(step 1) 全好 → **`LUSGS_LOWER_INIT`(step 2) 接口 ghost 段被清零**（rank 0 γ0=4785；rank 5 γ0=ρ0=**3796 = 该 zone 的 nIFaces**）；`UPDATE_PRE` 时 `NsRefreshHostStateMirror`+`NsCalcGamaT(F_GHOST)` 已把 γ 刷回 1.4，粘性仍 0；`CalcBoundary` 末再重建 |

    **根因（Verified：五级 census + 代码路径）**：HIP 多区路径里 `CUpdateInterface::SwapInterfaceData`
    按 `HostInterfaceSkipped()`（`HipSkipHostInterfaceExchange()`，HIP 后端默认真）**跳过了填
    `INTERFACE_DATA` 接收 dataBook 的 host MPI 交换**；但 `UploadInterfaceData`/`DownloadInterfaceData`
    的逐字段 pack/unpack 只看 `ComputeSkipHostFieldPack()`，它对粘性算例**一律 false**，于是
    `DownloadInterfaceValue` 仍把**本轮从未被交换填充的接收缓冲 scatter 进 host 接口 ghost**
    （`inter.txt` 的 `q/tempr/gama/visl/vist`，与被清零集合严丝合缝）。设备侧
    `ExchangeHipInterfaceQ` 只修复**设备** ghost q，不修复 host 的 γ/visl/vist。host LU-SGS 是
    上扫掠第一个访问 ghost 邻居的阶段，于是 `0/0` 从 cell `nCells-1` 开始灌满 `dq` → `q` → 残差。
    1 zone 没有接口、不触发交换，所以 200 步全过。旧的「stale 梯度→gamma」假设**证伪**（γ 不来自梯度，是零填充）。

  - **2026-12-28 修复轮（HEAD `a2ef4ccd8` + 一处修复，昆山 8 rank / 1 DCU，8 步带 trace）**：

    | 作业 | 修复形态 | 零态 ghost | NaN | aero | device-path | residual（8 步） |
    |---|---|---|---|---|---|---|
    | `133090982` | **F1**：`InterfaceTaskReg.cpp` 的 host 状态字段 pack/unpack 在 `HostInterfaceSkipped()` 下跳过，ghost 交给设备交换 + 镜像链 | 全 0（264 条 census） | 无 | 0 pass | usable | **1.405e-12 fail** |
    | `133092223` | **F2（保留）**：`InterfaceTask.cpp::HostInterfaceSkipped()` 改为 `HipDeviceGradientInterfaceEnabled(vismodel!=0)`——只在设备拥有全部 halo 时跳过 host 交换；粘性算例保留完整 host 交换（state + 梯度） | 全 0 | 无 | 0 pass | usable | **1.406e-12 fail** |

    - 两种形态下 HIP 臂都跑完 8 步 rc=0，门禁首次完整写出 `cross-backend.tsv` 与 `device-path.txt`。
    - **保留 F2 的理由**：粘性算例的梯度 halo 没有设备路径（`HipDeviceGradientInterfaceEnabled(true)` 恒 false），
      F1 会让 host ghost 梯度继续读未交换的缓冲；F2 让粘性路径回到与 CPU 同一套 host 交换语义，且 resident
      账本（`trackResidentHalo`/`MarkLocalHostGhostsModified`/`SyncLocalResidentGhostStates`）自洽。
    - **第二偏差（Partial，未定位）**：F1 与 F2 的残差偏差曲线**逐位相同**（3 位有效数字）⇒ 与 ghost 所有权无关。
      step 1：res1/2/3/5 逐位一致，只有 res4（w 动量，1.3e-7）差 8.7e-14（相对 6.9e-7）；step 2 起
      eq2/eq5 **线性漂移 +1.5e-13/步**，step 8 为 1.4e-12；按斜率 200 步约 3e-11 仍 fail。1 zone 200 步是
      3.2e-20，**多区特有**，此前被 NaN 盖住。注意门禁 `rel=|a-b|/max(1,|a|,|b|)` 在残差量级 1e-5~1e-7
      等于绝对差，所以 1e-12 对 res4 实际是 ~1e-5 相对、对 res2 是 ~1e-7 相对。
  - **可复用诊断（已入库）**：`ONEFLOW_TRACE_POINTS` 现在覆盖 NaN 首现步（`ONEFLOW_TRACE_MAX_STEPS`，
    默认 16），打印 `q/dq/res/gama/timestep` 探针行 + 全输入非有限 census + 首病 cell 行；
    `TRACE_RHS` 逐项、`TRACE_LUSGS` 四点、`FACENAN` 面行、`TRACE_ZEROGHOST` 零态 ghost；`NsUpdate::CalcFlowField()`
    的非物理分支报出 cell/field/value（含 NaN——原守卫 `<= 0` 对 NaN 恒假、从不触发）。**8 zone 必设
    `ONEFLOW_TRACE_PROBE_CELL`**（默认 254656 是 1 zone 的 cell id）。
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

- [ ] **B.5.1 LU-SGS 设备化（2026-12-29 用户拍板立项，GO）**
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
  - **立项判定（2026-12-29 探针 `133177700`）**：分层 census 实测每 rank 36,864 cell 为
    **96–116 层/方向**（中位 200–390 cell/层、最大 ~940），与历史 1 zone「221 层、~1300 cell/层」
    按 O(n^(1/3)) 自洽——**不是上千层，按层并行的 launch 开销（~1.8k 次/步）可忽略**，「设备更慢」
    的担忧被数据否掉。设计：复用 `codes/uns/include/SweepLevelSchedule.h`（CSR+双向分层，
    从 UTurbLusgs 抽出的同一实现）+ SA 设备扫的 per-level launch 流式串行模式，NS 侧做 5 方程块
    cell solve；先显式 `ONEFLOW_ENABLE_UNS_HIP_LUSGS`、in-place 扫 selfcheck，再过 1 zone/8 zone 门禁。
  - **实现状态（2026-12-30）**：上述设计**已落地**——kernel 与 host 扫 8 zone 旗舰**逐位一致**
    （`133276462` selfcheck 128/128），consume 模式门禁逐位不变且扫 **~3.9×**（`133277039`）。
    标准门禁阶梯已过并已入白名单（`133286598`/`133309028`/`133319666`，2026-12-30）；剩余是 staging/launch
    优化（持久缓冲、persistent kernel 或 HIP graph，见页首第 7 项）。
  - **粘性（与 LU-SGS 同一主线，2026-12-29 探针两轮）**：`UNsVisFlux::CalcVisFluxHip` 已存在但不在
    生产白名单。selfcheck 轮（`133175342`）证明 kernel 与 host **逐位一致**（64/64 摘要
    differing_faces=0、worst_rel=0）；consume 轮（`133177700`）device 结果被消费后门禁三判据**逐位不变**，
    `rhs_viscous` **~5.9×**。已于 2026-12-30 过 200 步 1 zone 门禁后入白名单。
  - 8 zone host LU-SGS 实测：**782/791 ms/步**（两臂相同，零设备代码）；`calc_time_step` host
    ~151 ms/步、`lusgs_update_flowfield` ~100 ms/步——LU-SGS 之后这两个是下一个性能项。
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
- **B.4.1 L4 NaN 诊断轮（2026-12-28，HEAD `adcccbe96` + 诊断输出）**：`evidence/gate/133082409`（step 2 `dq` 全 NaN）、`133084154`（LU-SGS 全部输入有限）、`133084948`（上扫掠首 cell）、`133085783`（面行：γ=0 ghost）、`133087153`（零态 ghost 时序）；`133080823` 是探针越界 abort 的反例。
- **B.4.1 L4 修复轮（2026-12-28，HEAD `a2ef4ccd8` + F2）**：`evidence/gate/133090982`（F1：NaN 消失，residual 1.405e-12）、`133092223`（F2，保留：NaN 消失，residual 1.406e-12，aero 0，device-path usable）；两作业都含完整 `cross-backend.tsv`/`device-path.txt`/`trace-lines.txt`。
- **B.4.1 L4 第二偏差判别轮（2026-12-29，HEAD `f9956f68c` + TRACE_QSUM）**：`evidence/gate/133159661`
  （stash 树 `40d30556`，binary `b42f6a09`）：residual 1.406e-12 fail / aero 0 / device-path usable 保持；
  step 1 更新后 q 校验和 8/8 rank 不同（eq3 全员、eq0/eq4 部分），`TRACE_RHS AFTER_INV` 探针 8/8 rank
  已不同、timestep 逐位相同。`TRACE_QSUM` 行在 `xb/cpu.log`/`xb/hip.log`，不在 `trace-lines.txt`。
- **B.5 性能探针轮（2026-12-29，HEAD `70fc69c8d` + 层 census / visflux probe）**：
  `evidence/gate/133175342`（selfcheck：粘性 device vs host 64/64 逐位一致）；
  `evidence/gate/133177700`（consume：门禁逐位不变 + `rhs_viscous` ~5.9× + LU-SGS 分层 census
  96–116 层/rank/方向 + 8 zone host LU-SGS 782/791 ms/步）。两臂 stage.tsv 在 `xb/` 下。
- **B.5.1 LU-SGS 设备扫首版（2026-12-30，HEAD `932aa5ced` + 新 kernel）**：
  `evidence/gate/133276462`（selfcheck：128/128 逐位一致，binary `610dfbb8`）；
  `evidence/gate/133277039`（consume：门禁逐位不变，LU-SGS 扫 ~3.9×（780.7→200.7 ms/步），
  HIP 顶层 ~576 ms/步 vs CPU ~2641（~4.6×），binary `26fb830`）。`LUSGS_SELFCHECK` 行在
  `xb/hip.log`/`trace-lines.txt`。
- **B.5 白名单门禁阶梯（2026-12-30，HEAD `7cd68753d`）**：`evidence/gate/133286598`
  （1 zone 200 步：residual 2.2e-20 pass、LU-SGS ~2.9×、粘性 ~6.8×、HIP/CPU 臂墙钟 ~3.7×）；
  `evidence/cpu-regression/133309028`（五算例 normal/strict 5/5+5/5）；HIP contract
  `133319666`（preflight/config/build/test 全 0，从新鲜解包目录运行）。
- **B.5 流场更新设备化 + 构建口径修正（2026-12-31 下午）**：`evidence/gate/133409377`（-O0 host：
  UPDATE_SELFCHECK 160/160 逐位、consume res.dat 与 `133404071` 逐字节相同、42.0→1.55 ms/步；
  `build-flags.txt` 此时还没有，configure.log 可见无 -O）；`evidence/gate/133410653`（首个 Release：
  `build-flags.txt` 有 `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG`，两臂 res.dat 与 -O0 逐字节相同，
  CPU 8 核 update_residuals 1583→131 ms/步；注意该作业 consume 模式误带了 LUSGS/粘性 selfcheck，
  HIP 臂扫/粘性数字不可用）；`evidence/gate/133411999`（Release + 时间步/更新设备路径消费，
  selfcheck 模式四项全 0；per-rank stage 表；HIP ~139 ms/步 vs CPU ~566）；`evidence/gate/133413563`
  （Release 口径 CPU 强扩展阶梯 8/16/32/64/128，每档 100 步：墙钟在 `logs/std.out.133413563`，
  per-rank 表 `g<N>/xb/{cpu,hip}-stage-<rank>.tsv`，merged 表 `g<N>/xb/*-stage.tsv`，`build-flags.txt`）。
- **pow 伪影的替代形式 A/B（2026-12-31 晚，binary `5b600105`）**：`evidence/paired-ab/133426004`（trace 段：
  逐位比较；ab8 段：plain vs `exp(y*log x)` 的 20 步区间与 res.dat 比较）、`evidence/probe/133426565`
  （按步 pow 成本与参数，`POWSTEP` 行在 `run.log`，墙钟在 `logs/std.out.133426565`）。
- **远场幂形式改动实验（2026-12-31 晚，stash 树 `157a83d2`）**：`evidence/gate/133428382`（`xb-selfcheck/`、
  `xb-scale/`、`xb-gate/` 各带两臂 case 目录与 per-rank 阶段表，`oldnew-{selfcheck,scale,gate}.tsv` 新旧逐值对比，
  `cpureg.log`、`build-flags.txt`）；`evidence/cpu-regression/133428382/{strict,normal}.log` 与
  `work/cpu-strict/cfd/*/results/res.dat`（新旧直接对比的另一端在 `133420348` 同路径）；1 zone 两臂旧/新
  `restart/flow.dat` 的逐数组分析（20 字节头 + 20×317,952 个 float64）只在本机做过，脚本在 `of-ffpow.sh` 的
  `compare_against` 里。对照：`evidence/gate/133420348`（selfcheck/gate 旧两臂）、`133413563/g8/xb`（scale 旧两臂）。
- **边界 BC 归因（2026-12-31 晚，stash 树 `5d2f4ffb`）**：`evidence/probe/133422934`（family 分项 + 面数普查；
  pow 段因脚本路径笔误未跑）、`evidence/probe/133423802`（完整三段：family / pow / micro）、
  `evidence/probe/133424633`（MXCSR 相位）、`evidence/probe/133424950`（参数级 `POWSLOW` 行在 `run-shim.log`）。
- **B.5 白名单阶梯第二轮（2026-12-31 晚，stash 树 `af162cada`）**：`evidence/gate/133420348`
  （`xb-selfcheck/`、`xb-gate/`、`cpureg.log`、`contract-result.txt`、`build-flags.txt`、节点拓扑在
  `logs/std.out.133420348`）；`evidence/gate/133419411` 是 run root 冲突的失败作业（只有构建证据）。
- **混合路径反例（勿当基线）**：`evidence/gate/128983927-b41sym`，只设 batch allow，`gradient_kernel=0`
- **SA 全链路**：`128693499-saport`（首版，b13r2n04）、`128694886-saport`（去无用上传后，b13r3n03）
- 早期粘性：`xb-*` 历史作业（§5 早期记录已随 2026-11-28 文档收口删除，见下方历史快照链接）；H1/H2 与网格阶梯同理

## 接手第一条命令

集群作业脚本在集群侧 `<workspace>/scripts/`（不入库）。本轮已备好可直接复用的工具：
`of-gradfix.slurm`（sync→configure→build→8 zone 门禁全流程）、`of-nantrace.slurm`（同流程，8 步、两臂
开 `ONEFLOW_TRACE_POINTS`，产出 `trace-lines.txt`）、`of-nanfix-gate.slurm`（同流程，不开 trace，
`OF_STEPS` 默认 200，exit 码跟 residual verdict），`f2-gradient-viscous-multizone-gate.sh`
（仓库内可复现门禁）、`compare_state_trace.py`（两臂 q 场比对）、`summarize-nan-trace.py`（trace 行汇总表）。路径用 runbook 的 `<workspace>`
约定，仓库里不写账号与绝对路径。
B.5 性能线新增 `of-perfprobe.sh`（同流程，8 步两臂 + `OF_VIS_MODE=selfcheck|consume` 控制 HIP 臂
`ONEFLOW_ENABLE_UNS_HIP_VISFLUX`/selfcheck，产出层 census、SELFCHECK 摘要、两臂 stage.tsv 摘录）。
**2026-12-31 起的两个通用探针**（集群侧 `scripts/`，不入库）：`of-updprobe.sh`（一次构建 + selfcheck/
consume 两次 8 zone 门禁；`OF_BUILD_TYPE=Release` **必设**、`OF_SNAPSHOT`、`OF_STEPS`、`OF_MODES`、
`OF_HIP_ENVS_BOTH`/`OF_HIP_ENVS_CHECK`（HIP 臂全程/仅 selfcheck 模式的 `KEY=VALUE;...`）、
`OF_STAGE_PER_RANK=1`；产出 `build-flags.txt`、`xb-<mode>/`、per-rank stage 表）；
`of-cpuscale.sh`（4 节点阶梯，`OF_BUILD_TYPE=Release` 默认、`OF_HIP_ENVS_BOTH`、`OF_STAGE_PER_RANK=1`，
汇总已含 `interface_host_mpi`/post 并打印两臂墙钟）；**晚间接手后新增**：`of-wlgate.sh`（白名单四段阶梯：
`OF_STAGES="selfcheck gate cpureg contract"`，默认 Release、HIP 臂不传显式 enable 开关，证据在
`evidence/gate/<jobid>/` + `evidence/cpu-regression/<jobid>/`，每段 verdict 进 `verdict.txt`，首段失败即停）、
`of-ffpow.sh`（远场幂形式改动阶梯：selfcheck → scale（8 zone 100 步）→ gate → cpureg → contract，每站
新旧两臂逐值对比，`OF_OLD_WL`/`OF_OLD_LD` 指定旧证据根）、
`of-bcprobe.sh`（边界 BC 归因探针：按 BC family 分项 + 面数普查 + `LD_PRELOAD` pow 计时 + pow 微基准，
`OF_STAGES="family pow micro"`，证据在 `evidence/probe/<jobid>/`）、`of-fpenv.sh`（host 浮点环境探针：MXCSR
相位切换、`POWSLOW` 参数级采样、FTZ/DAZ 与 `hipInit` 后的 pow 微基准；**不重建**，复用 `build/app`，
`OF_SNAP_JOB` 指定从哪个作业的 `xb-family/case-cpu` 复制算例）。这些脚本都先打印节点拓扑并核对 `build-flags.txt`。
提交模板：`--nodes N --cpus 32 --dcus 4 --memory 64G --walltime 01:30:00`（每节点值；8 核 1 卡用
`--nodes 1 --cpus 8 --dcus 1 --memory 27G`，白名单阶梯用 `--walltime 02:00:00`），
`--command "bash <scripts>/of-wlgate.sh" --stdout <ws>/logs/std.out.%j --stderr <ws>/logs/std.err.%j`
（快照名用脚本默认 `OF_SNAPSHOT`，或 `--command $'#!/bin/bash\nOF_SNAPSHOT=<tgz> ...'`）。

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
- **`ONEFLOW_TRACE_POINTS` 的默认探针 254656 是 1 zone 的 cell id**：分区网格上越界，GCC 16 的 libstdc++
  默认断言 `vector::operator[]` → SIGABRT rc=134（`133080823`）。8 zone 必设 `ONEFLOW_TRACE_PROBE_CELL`
  （如 1000）；既有 6 处读点已加范围守卫。
- **NS 残差的注册名是 `res`，不是 `rhs`**（`system/ns/alloc/unsteady.txt`）。`GetFieldPointer(grid,"rhs")`
  静默返回 nullptr，任何“残差非有限计数 = 0”都可能是没扫到；用 `FieldHome::GetResidualField()`。改普查
  非有限值时**也要数零**：γ=0/ρ=0 的 ghost 是有限值，却能算出 `0/0`。
- **HIP 臂一旦 NaN，`ResidualTask` 的 `NotANumber` Fatal 让 rc=1**，门禁脚本 `set -e` 直接退出，
  不写 `cross-backend.tsv`/`device-path.txt`——诊断作业要自己先把 `trace-lines.txt` 落盘（`of-nantrace.slurm` 已这样做）。

[历史 Living TODO 快照](https://github.com/lql341/OneFLOW/blob/1eee55499a69e6b9bc7dadf28188f484af0fc983/docs/plans/oneflow-development-todo.md)保留原章节、测量口径和证据位置。

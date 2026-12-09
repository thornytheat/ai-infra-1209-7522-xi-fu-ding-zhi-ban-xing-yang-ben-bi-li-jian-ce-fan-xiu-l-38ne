# 西服定制版型推荐正交实验分流与返修率熔断引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：纯 Python 3.11 标准库实现的在线实验分流裁决、成衣返修护栏熔断与 SQLite WAL 状态管理引擎，支持 CLI 与 HTTP API 独立运行。
- 目标场景：定制门店量体师在为客户选择西服版型母版（Savile Row、Neapolitan、Milanese 等）时，系统在多正交实验层与互斥实验域间输出确定性分流裁决单，并在返修率越界或遭遇分布外罕见体型样本时自动熔断回切基线版型。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `bespoke_req_router` | 脏量体文本清洗、胸腰差/肩斜解析、UTC 半开窗校验与盐值分桶 | `CLI assign` / `POST /api/tailor/route/assign` | `src/tailor_fit_ab/bespoke_req_router/service.py` | `tests/test_bespoke_req_router.py` |
| `block_ortho_matrix` | 正交层与互斥域实验冲突仲裁（输入序无关）及配置缓存 | `POST /api/tailor/layers/arbitrate` | `src/tailor_fit_ab/block_ortho_matrix/service.py` | `tests/test_block_ortho_matrix.py` |
| `fit_srm_watchdog` | Pearson 卡方 SRM 检测与 Welford 在线返修均值方差归约 | `POST /api/tailor/srm/inspect` | `src/tailor_fit_ab/fit_srm_watchdog/service.py` | `tests/test_fit_srm_watchdog.py` |
| `alter_fault_breaker` | 返修越界熔断、平移 LogSumExp/Softmax 与自由能 OOD 拒判 | `CLI breaker` / `POST /api/tailor/breaker/evaluate` | `src/tailor_fit_ab/alter_fault_breaker/service.py` | `tests/test_alter_fault_breaker.py` |
| `tailor_uplift_eval` | 处理组 vs 对照组返修升降、Welch Z、ECE/Brier 与空集保护 | `CLI eval` / `POST /api/tailor/uplift/score` | `src/tailor_fit_ab/tailor_uplift_eval/service.py` | `tests/test_tailor_uplift_eval.py` |
| `suit_exp_registry` | WAL 乐观锁实验状态流转与下游三模块缓存失效广播 | `POST /api/tailor/registry/mutate` | `src/tailor_fit_ab/suit_exp_registry/service.py` | `tests/test_suit_exp_registry.py` |
| `bespoke_ab_ledger` | SHA-256 哈希链裁决/熔断流水与 `fsync + os.replace` 原子导出 | `GET /api/tailor/ledger/records` / `POST /api/tailor/ledger/snapshot` | `src/tailor_fit_ab/bespoke_ab_ledger/service.py` | `tests/test_bespoke_ab_ledger.py` |
| `tailor_ab_probe` | 分桶均匀性、置换不变性、精度对账与 OOD 敏感度探针 | `POST /api/tailor/probe/audit` | `src/tailor_fit_ab/tailor_ab_probe/service.py` | `tests/test_tailor_ab_probe.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 互斥域候选列表输入顺序随机变化 | 胜出实验随请求序列化顺序漂移 | 统一按 `(-priority_rank, -layer_weight, exp_id)` 全序排列并生成序无关签名 | `src/tailor_fit_ab/block_ortho_matrix/service.py` | `tests/test_block_ortho_matrix.py::TestBlockOrthoMatrix::test_arbitration_order_invariant` |
| 混合时区与实验窗口起止边界 | 闭区间双计边界或过期实验接流 | 统一归一至 UTC 整数秒，严格判定 `[start_utc, end_utc)` 并标记同域重叠窗 | `src/tailor_fit_ab/bespoke_req_router/contracts.py` | `tests/test_bespoke_req_router.py::TestBespokeReqRouter::test_utc_half_open_window_and_overlap` |
| 并发提交携带过期版本号或不可写数据库路径 | 后到请求覆盖新态或磁盘阻塞中断服务 | SQLite WAL `BEGIN IMMEDIATE` 校验 `expected_rev` 拒陈旧提交；遇阻塞文件自动降级临时库 | `src/tailor_fit_ab/suit_wal_store.py` | `tests/test_suit_exp_registry.py::TestSuitExpRegistry::test_optimistic_lock_and_blocker_path_fallback` |
| 极端风险 Logits 达到 `±500` | `exp()` 上溢或下溢造成 `NaN` | 计算温度缩放后减去最大分量再求指数与对数和 | `src/tailor_fit_ab/alter_fault_breaker/service.py` | `tests/test_alter_fault_breaker.py::TestAlterFaultBreaker::test_shifted_logsumexp_extreme_logits_vs_decimal` |
| 遥测带 `1e5` 基线偏移或零方差常数队列 | 朴素二阶矩抵消得负方差或除零异常 | 单趟 Welford 在线更新并用 `sqrt(variance + eps)` 防除零 | `src/tailor_fit_ab/fit_srm_watchdog/service.py` | `tests/test_fit_srm_watchdog.py::TestFitSrmWatchdog::test_welford_large_offset_and_zero_variance` |
| 离线评测遇到空队列或全返修负例桶 | 分母为零崩溃或虚高正提升误导上线 | 显式返回 `EMPTY_COHORT` 与 `ALL_NEGATIVE_BUCKET` 状态码并安全置零分母敏感指标 | `src/tailor_fit_ab/tailor_uplift_eval/service.py` | `tests/test_tailor_uplift_eval.py::TestTailorUpliftEval::test_empty_and_all_negative_cohort_guards` |
| 分布外稀缺体型与平坦不确定 Logits | 高置信错派试验版型推高成衣返修率 | 采用 Helmholtz 自由能与遥测 Z 范数双门限拒判并自动回切 `baseline_bespoke_block` | `src/tailor_fit_ab/alter_fault_breaker/service.py` | `tests/test_alter_fault_breaker.py::TestAlterFaultBreaker::test_helmholtz_free_energy_and_znorm_ood_trip` |
| 实验发版/熔断/回滚后缓存未同步更新 | 下游仲裁、熔断与台账继续读取陈旧配置 | 注册中心更新 `config_hash` 后同步失效 `block_ortho_matrix`、`alter_fault_breaker`、`bespoke_ab_ledger` 缓存 | `src/tailor_fit_ab/suit_exp_registry/service.py` | `tests/test_suit_exp_registry.py::TestSuitExpRegistry::test_transition_invalidates_downstream_caches` |
| 评估拆批、乱序、夹空片 | 分批结果与整批漂移，熔断翻转 | 整数定点可合并聚合（计数/校准直方图），按样本加权结算整批 | `src/tailor_fit_ab/tailor_uplift_eval/service.py`、`src/tailor_fit_ab/alter_fault_breaker/service.py` | `tests/test_tailor_uplift_eval.py`、`tests/test_batched_breaker_voucher.py` |
| 十万单批次内存膨胀 | 额外峰值内存超限 | 聚合仅保留常数计数器与 `O(num_bins)` 直方图，流式消费 | 同上 | `tests/test_batched_breaker_voucher.py::TestBatchedBreaker::test_100k_orders_extra_peak_memory_under_16mb` |
| 版型回滚后旧版晚到返修 | 旧版返修误触告警/误熔断现用版型 | `observed_rev`/`observed_config_hash` 版本围栏，过期证据仅记账不回切 | `src/tailor_fit_ab/alter_fault_breaker/service.py`、`src/tailor_fit_ab/pipeline.py` | `tests/test_batch_workflows_e2e.py` |
| 同批超时重试重复记账 | 台账重复帧、凭证漂移 | `voucher` 幂等重放首条台账记录，不追加重复帧 | `src/tailor_fit_ab/suit_wal_store.py`、`src/tailor_fit_ab/bespoke_ab_ledger/service.py` | `tests/test_batched_breaker_voucher.py::TestVoucherIdempotency` |
| 小店对照样本不足 / 借店样本掩盖尖峰 | 错失裁衣或掩盖本地返修尖峰 | 门店级裁决：本地尖峰优先、小店立即裁决、借店样本仅作佐证 | `src/tailor_fit_ab/suit_rollback_adjudicator/service.py` | `tests/test_suit_rollback_adjudicator.py` |

## 4. 核心一致性与工程不变式
- **版本单调与缓存一致性**：每次实验状态变迁在单事务内递增 `rev_no` 并重算 `config_hash`，提交后立即失效下游三个配置缓存，消除跨阶段配置错位。
- **确定性分流与幂等重放**：相同 `order_id`/`fitter_id`、layer salt 与激活实验集合下，SHA-256 盐值分桶与仲裁胜出结果完全可复现。
- **台账哈希链与原子导出**：每条台账记录通过 `prev_hash` 锚定前驱摘要，导出采用同目录临时文件写入、`flush`、`os.fsync` 与 `os.replace` 原子替换。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库实现，零第三方运行时依赖，离线自足运行，兼容 `linux/arm64` 与 `linux/amd64` 容器环境。
- 已知非目标范围：不包含门店 POS 收银对接、CAD 纸样 DXF 图形渲染与外部消息队列推送，聚焦分流裁决、监控护栏与状态台账核心计算。

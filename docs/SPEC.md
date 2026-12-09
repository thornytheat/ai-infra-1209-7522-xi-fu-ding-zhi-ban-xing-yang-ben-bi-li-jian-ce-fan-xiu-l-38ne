# tailor_fit_ab 技术规格与数据结构契约

## 1. 核心数据契约

### 1.1 量体与分流契约 (`bespoke_req_router.contracts`)
- `FitMeasurement`
  - `chest_cm: float` — 净胸围（合法区间 `[70.0, 160.0]`）
  - `waist_cm: float` — 净腰围（合法区间 `[55.0, 150.0]`）
  - `drop_cm: float` — 胸腰差，恒等于 `round(chest_cm - waist_cm, 2)`
  - `shoulder_slope_deg: float` — 肩斜度（合法区间 `[-10.0, 12.0]`）
  - `posture_code: str` — 体型姿态枚举：`ERECT` | `STANDARD` | `STOOPED`
  - `garment_cut: str` — 剪裁体系：`SAVILE_ROW` | `NEAPOLITAN` | `MILANESE` | `STRUCTURED_BRITISH`
  - `canvas_grade: str` — 衬布等级：`FULL_CANVAS` | `HALF_CANVAS` | `UNCONSTRUCTED`
- `FlightWindow`
  - 时间区间按 UTC 整数秒归约，采用左闭右开语义 `[start_epoch, end_epoch)`：当且仅当 `start_epoch <= request_epoch < end_epoch` 时窗口生效。
  - 同 `layer_id` 或同 `exclusivity_domain` 内两窗口满足 `max(a.start, b.start) < min(a.end, b.end)` 即判定为区间重叠。

### 1.2 正交与互斥仲裁契约 (`block_ortho_matrix.contracts`)
- `LayerCandidate`：`exp_id`, `layer_id`, `exclusivity_domain`, `pattern_block`, `priority_rank: int`, `layer_weight: float`, `config_hash: str`, `is_orthogonal: bool`
- 仲裁排序全序键：`(-priority_rank, -layer_weight, exp_id)`，保证候选输入列表任意重排后胜出实验与 `order_invariant_digest` 严格一致。

### 1.3 SRM 与 Welford 遥测契约 (`fit_srm_watchdog.contracts`)
- Pearson 卡方统计量：
  $$\chi^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}, \quad E_i = N \cdot \frac{r_i}{\sum_j r_j}$$
- Welford 单趟在线归约：
  - 递推均值 $\mu_n = \mu_{n-1} + \frac{x_n - \mu_{n-1}}{n}$
  - 平方和累计 $S_n = S_{n-1} + (x_n - \mu_{n-1})(x_n - \mu_n)$，总体方差 $\sigma^2 = \max(0, S_n / n)$
  - 标准残差 $z = \frac{\mu_n - \text{target}}{\sqrt{\sigma^2 + \varepsilon}}$（$\varepsilon = 10^{-12}$ 置入根号内，避免零方差队列除零）

### 1.4 熔断器与自由能 OOD 契约 (`alter_fault_breaker.contracts`)
- 平移稳定对数指数和（`temperature = T > 0`）：
  $$\text{LogSumExp}_T(x) = m + \ln \sum_{j} \exp\left(\frac{x_j}{T} - m\right), \quad m = \max_j \frac{x_j}{T}$$
- Helmholtz 自由能：
  $$E_{\text{free}}(x; T) = -T \cdot \text{LogSumExp}_T(x)$$
  - 当 $E_{\text{free}} > E_{\max}$（默认 `-2.5`）或 $|\text{z\_norm}| > z_{\max}$（默认 `3.5`）或返修率 `alteration_rate > max_alteration_rate`（默认 `0.085`）时，熔断器触发并回切至 `baseline_bespoke_block`。
- 数值误差容限：在 `±500` 极端 Logits 输入下，`shifted_logsumexp` 相对 50 位 `Decimal` 参考实现最大绝对误差 `< 1e-6`。

### 1.5 实验注册与台账契约 (`suit_exp_registry` & `bespoke_ab_ledger`)
- SQLite WAL 事务使用 `BEGIN IMMEDIATE` 校验 `rev_no == expected_rev`，版本不匹配抛出 `RevisionConflictError`。
- 每次状态变更重算全局 `config_hash` 并同步清理 `block_ortho_matrix`、`alter_fault_breaker`、`bespoke_ab_ledger` 的配置缓存。
- 退化原因码表：
  - `EMPTY_COHORT`：对照组或实验组样本数为 0
  - `ALL_NEGATIVE_BUCKET`：两组均无成功合身成交或全部发生返修
  - `ALTERATION_RATE_BREACH`：成衣返修率超出护栏阈值
  - `HELMHOLTZ_OOD_REJECT`：模型输出自由能过高，判定为分布外罕见样本
  - `TELEMETRY_ZNORM_OOD`：Welford 标准化偏移超限
  - `STALE_REVISION_CONFLICT`：乐观锁版本号过期
  - `DEGRADED_STORAGE_FALLBACK`：主库路径被阻塞或不可写，已自动切换至临时目录 SQLite 库
  - `STALE_VERSION_EVIDENCE_FENCED`：旧版晚到评估/证据被版本围栏隔离，不得叫停现用版型

### 1.6 分批一致性与凭证幂等契约
- **分批等价**：`TailorUpliftEvaluator.evaluate_sharded` 与 `AlterFaultBreaker.evaluate_batch` 的聚合原语满足结合律与交换律；任意拆批、乱序或夹入空片均与整批结算逐位一致。
  - 计数与校准使用整数定点累加（`CALIBRATION_SCALE = 1e6`），避免浮点累积漂移。
  - 返修率按样本加权聚合：`Σ(rate_i · n_i) / Σ n_i`，不在单笔层面判定整批熔断。
- **版本围栏**：评估携带 `observed_rev`/`observed_config_hash`，低于现用版本或哈希不一致时被围栏（`stale_fenced=True`），不触发告警、不回切现用版型；批内过期样本计入 `ignored_stale_orders` 后忽略。
- **凭证幂等**：同批超时重试复用 `voucher`（`compute_voucher_id(batch_id, order_id, event_type)`）时返回首条台账记录（相同 `seq_no`/`entry_hash`，`idempotent_replay=True`），不追加重复帧。
- **内存上限**：聚合状态为固定大小（常数计数器 + `O(num_bins)` 直方图），十万单额外峰值内存 < 16 MB。

### 1.7 门店回切裁决契约 (`suit_rollback_adjudicator`)
- 裁决优先级（先命中先返回）：
  1. 版本围栏：过期修订证据 → `FENCED_STALE`，不参与回切。
  2. 本地尖峰优先：本地返修率超阈值 → `ROLLBACK`，借店/合并样本**不得掩盖**本地尖峰。
  3. 小店立即裁决：本地对照样本不足时不等待 → `CONTINUE_LOCAL_CAUTIOUS`（借店样本仅作佐证时为 `CONTINUE_POOLED_CORROBORATED`）。
  4. 样本充足：超阈值回切，否则继续。

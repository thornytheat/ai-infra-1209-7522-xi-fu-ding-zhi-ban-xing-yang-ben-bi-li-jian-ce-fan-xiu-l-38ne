> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# tailor_fit_ab — 西服定制版型推荐正交实验分流与返修率熔断引擎

`tailor_fit_ab` 面向西服定制门店量体师的版型推荐场景，提供纯 Python 3.11 标准库实现的正交实验分流、互斥域优先级仲裁、SRM 流量偏差与 Welford 返修监控、Helmholtz 自由能 OOD 拒判与自动熔断回切、SQLite WAL 乐观锁实验台账，以及哈希链审计导出能力。

## 目录结构

- `src/tailor_fit_ab/bespoke_req_router/`：量体请求清洗、胸腰差/肩斜度解析、UTC 半开区间实验窗与 SHA-256 盐值正交分桶
- `src/tailor_fit_ab/block_ortho_matrix/`：正交层与互斥域版型实验冲突优先级仲裁（输入顺序无关）及配置摘要缓存
- `src/tailor_fit_ab/fit_srm_watchdog/`：Pearson 卡方 SRM 监控与单趟 Welford 成衣返修遥测归约
- `src/tailor_fit_ab/alter_fault_breaker/`：返修率护栏熔断器、平移稳定 LogSumExp/Softmax、Helmholtz 自由能与 Z 范数 OOD 拒判，以及整车/整批可合并的流式熔断结算与版本围栏
- `src/tailor_fit_ab/tailor_uplift_eval/`：处理组 vs 对照组改衣返修升降评测（含空队列与全负例安全隔离），并提供**可合并、与拆批顺序无关**的 O(1) 内存分批聚合
- `src/tailor_fit_ab/suit_rollback_adjudicator/`：门店级版型回切裁决（小店立即裁决、借店样本仅作佐证、本地返修尖峰优先）
- `src/tailor_fit_ab/suit_exp_registry/`：基于 SQLite WAL `BEGIN IMMEDIATE` 乐观锁的实验发版/熔断/回滚注册中心与下游缓存失效广播
- `src/tailor_fit_ab/bespoke_ab_ledger/`：SHA-256 哈希链分流与熔断流水台账及 `fsync + os.replace` 原子 JSON 快照导出（凭证幂等重放）
- `src/tailor_fit_ab/tailor_ab_probe/`：离线分桶均匀性校准、置换不变性、极端 Logits 精度对账与 OOD 敏感度探针
- `src/tailor_fit_ab/suit_wal_store.py`：SQLite WAL 事务存储与阻塞路径降级容错层
- `src/tailor_fit_ab/pipeline.py`：端到端编排器
- `src/tailor_fit_ab/cli.py`：结构化 JSON 命令行入口
- `src/tailor_fit_ab/server.py`：标准库 `ThreadingHTTPServer` HTTP API 服务

## 快速运行

```bash
# 运行全部单元测试（Python 3.11 纯标准库）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# CLI 结构化演示与子命令
PYTHONPATH=src python3 -m tailor_fit_ab.cli demo
PYTHONPATH=src python3 -m tailor_fit_ab.cli degraded
PYTHONPATH=src python3 -m tailor_fit_ab.cli assign --order-id ORD-901 --fitter-id FTR-12 --chest-cm 102.0 --waist-cm 86.0
PYTHONPATH=src python3 -m tailor_fit_ab.cli breaker --order-id ORD-901 --alteration-rate 0.145
PYTHONPATH=src python3 -m tailor_fit_ab.cli eval
PYTHONPATH=src python3 -m tailor_fit_ab.cli uplift-sharded --input-json sample_data/uplift_shards.json
PYTHONPATH=src python3 -m tailor_fit_ab.cli breaker-batch --batch-id BATCH-001 --voucher VOUCHER-001
PYTHONPATH=src python3 -m tailor_fit_ab.cli adjudicate --input-json sample_data/atelier_rollback_evidence.json

# 启动 HTTP API 服务（默认 8000，Compose 映射 20022:8000）
PYTHONPATH=src python3 -m tailor_fit_ab.server --host 0.0.0.0 --port 8000
```

## HTTP 接口概览

- `GET /healthz`：健康检查与当前配置摘要
- `GET /routes`：可用路由清单
- `POST /api/tailor/route/assign`：量体请求解析与正交分流裁决
- `POST /api/tailor/layers/arbitrate`：互斥版型实验冲突仲裁
- `POST /api/tailor/srm/inspect`：SRM 卡方检验与 Welford 返修遥测分析
- `POST /api/tailor/breaker/evaluate`：返修率护栏与 OOD 熔断评估（支持 `observed_rev`/`observed_config_hash` 版本围栏）
- `POST /api/tailor/breaker/batch`：整批返修结算，超时重试复用 `voucher`/`batch_id` 仅生效一次
- `POST /api/tailor/uplift/score`：实验组与对照组返修升降及校准评测
- `POST /api/tailor/uplift/sharded`：乱序/夹空片的分批队列评测，结果与整批逐位一致
- `POST /api/tailor/rollback/adjudicate`：门店级版型回切裁决（本地尖峰优先，借店样本不得掩盖）
- `POST /api/tailor/registry/mutate`：实验发版/熔断/回滚状态流转（乐观版本锁）
- `GET /api/tailor/ledger/records`：查询哈希链审计记录与完整性校验
- `POST /api/tailor/ledger/snapshot`：原子导出 JSON 审计快照
- `POST /api/tailor/probe/audit`：执行离线敏感度与校准探针
- `POST /api/tailor/pipeline/run`：串联分流、仲裁、熔断与记账的完整推荐流水线

# 给后续分析者的回传包索引

先收齐一个 `RETURN_COMPLETE_FULL_*.zip` 和发送方给出的 SHA-256。完整性校验使用本次输入包内的 `verify_return.py`。它检查 ZIP 内每个文件的哈希、阶段数、配对组规模、关键回放记录和输入包版本，不解压权重，不执行返回包内的代码。

~~~bash
python3 -B verify_return.py /path/to/RETURN_COMPLETE_FULL_example.zip --expect full
~~~

若收到 `PARTIAL`，只在加 `--allow-partial` 后检查文件完整性。任何部分包都要读取 `progress.csv` 和失败日志。不要把缺失行算成训练未达标，也不能只挑成功项估计通过率。外层 SHA-256 用于比对传输前后是否一致，不能替代可信来源确认。

## 第一遍阅读

| 路径 | 回答的问题 |
|---|---|
| `REPORT.md`、`summary.json` | 运行范围、状态、通过分母、原校准差异和序列化对照 |
| `progress.csv`、`run_state.json`、`plan.json`、`events.jsonl` | 执行命令、先后关系、时间、重试、程序异常和阻塞原因。若启动前即失败，可能尚无事件文件 |
| `analysis/Server10_arms.csv` | 每个 A 方法的实际分母、异色、三维可行、预算错配、B1 与 B2 通过数 |
| `analysis/Server10_handoff.csv` | 按每个来源把 A 的角色、B 的全域结果和 E8c 的最小已测面板比特放在同一行。未过线的位数留空 |
| `analysis/C2_*.csv`、`artifacts/C1/summary.json` | 仅复跑校准。不能与 Server10 合并分母 |
| `artifacts/comparison/` | 与原 C1、C2 的七张 CSV 比较。逐字节是否相同与指定字段差异分别记录 |
| `artifacts/E8c/finite/paired_budgets.csv`、`artifacts/E8c/frozen/paired_budgets.csv` | 两种任务各自的配对比特和字节。空值与零必须区分 |
| `artifacts/legacy/fresh_audit/` | 336 项新训的逐次最大误差、通过情况和权重哈希。历史记录另见回放日志 |

## 复核证据

1. 有限证书在 `logs/E8a.*.json`、`logs/Z1.*.json` 和 `logs/S_*.json`。S 的两树参照在 `S_matrix`，迁移在 `S_transfer`。有重试时以 `run_state.json` 的当前日志名为准。
2. `artifacts/Server10/results/` 和 `artifacts/C2/results/` 分区。各自的 `a`、`b1`、`b2`、`b2_extra`、`link`、`precision` 保留锁定配置、清单、数据、检查点、训练轨迹、证书和可复算结果。`replay_receipts` 收集重放及数值诊断，`figures/C2.html` 是该分区的离线图表，页面标题明确所属分区。相应 `runtime/` 保存此次实际执行的源码、协议和主机探针。
3. `a/final.csv` 与 `a/handoff/` 按 `arm_seed` 对应，`link/links.json` 中的 `origin` 指向源头，`unit` 关联规范化划分和相同种子的独立重训。重名等价头共享一次下游拟合，不能把共享记录算成多份独立样本。`a/summary.json` 包含预先指定的配对四格表。
4. 有限目录组含 `costs.csv`、`query_errors.csv`、输入和请求全集、全部不同的原始帧流、码本、最坏样例与单点两两分离证书。案例中 `lo`、`hi` 是公共分母 `200^(2 sum W)` 下的整数分子。
5. 五维组的 `costs.csv` 按 `index` 对齐 `packet_samples.jsonl` 和 `query_maxima.npz` 第一维。`worst_relative`、`oracle_relative` 为比例，`worst_input` 为从零起算的输入行号，每个测点有 21 × 5 个请求。CSV 的 `*_pct` 字段是百分数。`profiles/` 保存实际公开设置。五维组保存全批字节流哈希、最坏样本原始帧及逐块码字，整批帧可从回传的权重、输入和协议重新生成。未重复存储每个量化位宽的全量相同数据。
6. `artifacts/legacy/e1` 和 `e2` 含新算表格，`exact` 含独立复算。`archived_tables` 只反映旧数据。`fresh/<family>/<mode>_<width>_<seed>/` 的 `metrics.json`、`state.pt`、`test.npz`、`history.csv` 属于新训。E3/E4 的 `maximum` 等字段使用比例。原验证集选择规则保留。
7. `source/` 保存提交代码和原输入的 SHA-256 清单。为避免重复传输，不再打入本地已有的原校准 ZIP 和早期只读数据。`prior_attempts/` 如存在则保留中断的 CPU 阶段旧产物。权重只从可信流程中用安全模式载入。

**可交给本地分析 Agent 的指令**

> 先对照原始运行包验证这个结果 ZIP。检查缺失、重复、跨平台差异、分母和匿名性。把 C1/C2 复跑与 Server10 新种子分开。按方法和配对种子回答异色能否达标、角色可行后编码与读出各在哪一步受限、A3 是否找到了可用分工。分别审查有限目录与五维量化后的位数和实际字节，说明证据能支持哪些论文表述。保留所有负结果和未完成项，先给分析，不直接修改论文。

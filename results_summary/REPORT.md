# 图摘要实验回传报告

**COMPLETE**　70 / 70 个阶段通过工程验收。

运行编号 `20261228T151321Z_34c8ded9`。含十个独立优化种子的服务器评估。已请求重新训练 E3/E4 的 336 项。

工程验收通过只表示流程和证据完整。精度达标按未舍入的最大相对误差 ≤ 1% 判定，训练失败或无收益都保留。

## E8a 与结构校准

五点双星 ABC 一比特误差从 1.201879% 变为 1.068065%。两者在 1% 下仍需 2 比特。精确分数和见证在 logs/E8a.*.json。

两棵树的深度与角色预算共核对 18 格，整数覆盖与实测传输分别报告。

## C1 原种子复跑

A 头 15，B1 重训 39，B2 消息组 48。详见 [C1](artifacts/C1/summary.json)。

## C2 校准复跑

配对种子为 82021, 82022, 82023。各方法共享配对种子。复跑不增加独立样本数。

B1 全域通过 11/48。B2 面板通过 32/117，全域通过 18/117，其中 14 项只在面板通过。

A 共 54 个末步头，全部进入交接。按种子和重命名后划分去重后有 35 次独立下游拟合。

[逐头交接](analysis/C2_handoff.csv) · [逐组分母](analysis/C2_arms.csv) · [配对表](artifacts/C2/results/a/summary.json) · [曲线及明细](artifacts/C2/results/figures/C2.html)

| 方法 | 有效 | 完全异色 | 三维可行 | B1 联合过线 | 重拟合仿射过线 | 重拟合 ReLU 过线 |
|---|---:|---:|---:|---:|---:|---:|
| A1_raw_gnn | 3 | 2 | 0 | 0 | 0 | 0 |
| A1_raw_table | 3 | 0 | 0 | 0 | 0 | 0 |
| A1_gnn | 3 | 3 | 0 | 0 | 0 | 0 |
| A1_table | 3 | 3 | 0 | 0 | 0 | 0 |
| A1_soft_gnn | 3 | 3 | 0 | 0 | 0 | 0 |
| A2_gnn | 3 | 0 | 0 | 0 | 0 | 0 |
| A2_cycle_gnn | 3 | 0 | 0 | 0 | 0 | 0 |
| A2_table | 3 | 1 | 0 | 0 | 0 | 0 |
| A2_cycle_table | 3 | 1 | 1 | 1 | 0 | 0 |
| A3_raw_gnn | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_raw_table | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_gnn | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_table | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_noise | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_diverse | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_both | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_table_both | 3 | 0 | 0 | 0 | 0 | 0 |
| A3_sample | 3 | 0 | 0 | 0 | 0 | 0 |

固定图的异色监督、结构监督、任务损失和直接查表分列。三维可行描述角色允许达到的最优值，实际读出另判。

## Server10 固定图新种子评估

配对种子为 93101, 93102, 93103, 93104, 93105, 93106, 93107, 93108, 93109, 93110。各方法共享配对种子。复跑不增加独立样本数。

B1 全域通过 33/160。B2 面板通过 98/390，全域通过 58/390，其中 40 项只在面板通过。

A 共 180 个末步头，全部进入交接。按种子和重命名后划分去重后有 110 次独立下游拟合。

[逐头交接](analysis/Server10_handoff.csv) · [逐组分母](analysis/Server10_arms.csv) · [配对表](artifacts/Server10/results/a/summary.json) · [曲线及明细](artifacts/Server10/results/figures/C2.html)

| 方法 | 有效 | 完全异色 | 三维可行 | B1 联合过线 | 重拟合仿射过线 | 重拟合 ReLU 过线 |
|---|---:|---:|---:|---:|---:|---:|
| A1_raw_gnn | 10 | 3 | 0 | 0 | 0 | 0 |
| A1_raw_table | 10 | 2 | 0 | 0 | 0 | 0 |
| A1_gnn | 10 | 10 | 0 | 0 | 0 | 0 |
| A1_table | 10 | 10 | 0 | 0 | 0 | 0 |
| A1_soft_gnn | 10 | 10 | 0 | 0 | 0 | 0 |
| A2_gnn | 10 | 0 | 0 | 0 | 0 | 0 |
| A2_cycle_gnn | 10 | 0 | 0 | 0 | 0 | 0 |
| A2_table | 10 | 0 | 0 | 0 | 0 | 0 |
| A2_cycle_table | 10 | 1 | 0 | 0 | 0 | 0 |
| A3_raw_gnn | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_raw_table | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_gnn | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_table | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_noise | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_diverse | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_both | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_table_both | 10 | 0 | 0 | 0 | 0 | 0 |
| A3_sample | 10 | 0 | 0 | 0 | 0 | 0 |

固定图的异色监督、结构监督、任务损失和直接查表分列。三维可行描述角色允许达到的最优值，实际读出另判。

## 与历史校准逐表比较

共 7 张表，0 张与旧档逐字节一致。指定判定与标识字段有 402 处差异。

[字段与原表校验值](artifacts/comparison/comparison.json) · [差异明细](artifacts/comparison/differences.csv)

## E8c 固定长度实传

有限目录有 114 个条件。五维聚合以 Server10 为来源，共 16016 条曲线测点。实际传输在字节缓冲区中进行。每图 8 字节报头，公开设置另按实际 JSON 序列化成本计一次。

| 图与目录 | 对照 | 每块比特 | 每图节省字节 | 含设置的整批节省字节 |
|---|---|---:|---:|---:|
| P3 ABC | shared → center | 2 → 1 | 0 | -23478 |
| P3 ABCE | shared → center | 2 → 2 | 0 | 0 |
| star5 ABC | L0 → L1 | 2 → 2 | 0 | 0 |
| star5 ABCE | L0 → L1 | 2 → 2 | 0 | 0 |
| T_A ABCE | L2K3 → L3K3 | 2 → 2 | 0 | 0 |
| T_A ABCE | L2K4 → L3K4 | 2 → 2 | 0 | 0 |
| T_A ABCE | L2K5 → L3K5 | 2 → 2 | 0 | 0 |
| T_B ABCE | L2K3 → L3K3 | 2 → 2 | 0 | 0 |
| T_B ABCE | L2K4 → L3K4 | 2 → 2 | 0 | 0 |
| T_B ABCE | L2K5 → L3K5 | 2 → 2 | 0 | 0 |

两棵 21 点树各实测 1,954 组输入和 231 个查询。ABCE 单点分离见证与两比特索引的适用范围见 [精确证书](artifacts/E8c/finite/single_site_certificates.json)。没有枚举完整的四元目录直积。

[有限逐查询](artifacts/E8c/finite/query_errors.csv) · [五维测点](artifacts/E8c/frozen/costs.csv) · [同精度预算](artifacts/E8c/frozen/paired_budgets.csv)

五维已训练权重只报告量化后测试面板。固定投影另给理想算术界。跨宽度比较只对预定候选成立。两侧未同时达标的差值留空。

## 早期实验

E1/E2 重新生成并独立验算。表格逐文件比较见 [核对记录](artifacts/legacy/exact/compare.json)。

历史 E3/E4 回放 336 项。它们只用于复核。

本次 GPU 新训 E3/E4 通过 0/336。最佳最大相对误差 10.59116%。[新训逐项记录](artifacts/legacy/fresh_audit/runs.csv)

[进度和错误](progress.csv) · [结构化汇总](summary.json) · [执行清单](plan.json) · [逐文件校验](SHA256SUMS)

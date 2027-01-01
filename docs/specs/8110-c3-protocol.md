# C3 · 在统一可行集上复评策略

Artifact-Version: 1
Status: Approved
Base: fc3e05dcc7c4c2e5326a0ad85151c99f8690ca64

## Intent
在统一可行集上复评策略

## Contract
实跑需逐条验转角、边界、航程、样本数与噪声种子，超过 45° 次数为 0，缺失须列原因；未实跑不通过。

提交 rerun.csv（42 个部署逐条列组/时段、转角/边界/航程/样本数/噪声种子/版本/运行状态）和 protocol.md（共同可行集、路径与噪声分种子、开发冻结、测试集修正敏感性）；实跑 >45° 必须为 0，未实跑不得提交。
episode=21/52/335，period=D21/D52/D335，policy 为 Random、Max-gradient、Max-variance、agent_only、human_agent。run_status=complete；route_length_km 为三艇总航程。另附 scores.csv（episode,policy,path_seed,base_blind_rmse,new_blind_rmse,gain_pct）。

## Plan
① 分版本隔离缓存。② 各组共享可行航向和边界预判，在可行集合中随机，禁止碰墙直接掉头。③ 路径与噪声分开设种子。④ 先在开发期验收运动学，冻结后统一重评三期。⑤ 记录看过原测试集后的修正属于敏感性分析。

## Verification
`rerun.csv`、`protocol.md`、实跑附补丁、版本与日志。

实跑需逐条验转角、边界、航程、样本数与噪声种子，超过 45° 次数为 0，缺失须列原因；未实跑不通过。

## Evidence
See the [iteration ledger](../iterations/README.md) for submission receipts.

# A3 · 检验带宽与种子混杂

Artifact-Version: 1
Status: Approved
Base: fc3e05dcc7c4c2e5326a0ad85151c99f8690ca64

## Intent
检验带宽与种子混杂

## Contract
计划 168 个扫描拟合，直接评估另列；实跑须可追到每一项，未跑不得过审，不能将旧曲线当作配对实验。注明 LE 不是事前可用真值。

提交 seed-grid.csv（2×2×14×3 共 168 个唯一计划/实跑格点，sigma 各有 seed 0/1/2，状态与损失分开）和 qg-note.md（固定象限/掩膜、失败项、直接评估、LE 限制及双语可替换段）；必须实跑且提供直接评估。
family=L；mask/参数为 rand/0.05 或 track/100；sigma_index=0…13；status=complete；附 direct.csv（rd_km,mask,seed,model,loss），model 为 min 或 geo，每组分别用种子 0/1/2。

## Plan
① 固定象限 0，抽取 5% 随机、100 km 轨迹。② 预写 2×2×14×3 运行矩阵，每个 σ 都用种子 0/1/2。③ 每个格点先平均三个损失再找谷底；另直接评估 geo/min 预测。④ 比较排序与原结果，记录失败训练。

## Verification
`seed-grid.csv`、`qg-note.md`，实跑附脚本补丁及直接评估结果。

计划 168 个扫描拟合，直接评估另列；实跑须可追到每一项，未跑不得过审，不能将旧曲线当作配对实验。注明 LE 不是事前可用真值。

## Evidence
See the [iteration ledger](../iterations/README.md) for submission receipts.

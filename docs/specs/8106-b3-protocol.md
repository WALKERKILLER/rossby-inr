# B3 · 设计能区分机制的低频对照

Artifact-Version: 1
Status: Approved
Base: fc3e05dcc7c4c2e5326a0ad85151c99f8690ca64

## Intent
设计能区分机制的低频对照

## Contract
3 区×4 臂×3 种子，明确哪些是计划；常量不能误用 0.01 代替 MID 低值。缺任一臂不得通过；删除“重访是唯一原因”。

提交 controls.csv（3 区×4 臂×3 seed 共 36 个唯一单元，固定低频值、mask、迭代数、版本/状态、NRMSE/lambda/vorticity/激活分支）和 transfer.md；区分计划与实跑，固定 MID 低 sigma_t 不得写成 0.01，缺少实跑记录不予通过。
region 使用 LOW_16N、MID_37N、HIGH_54N；arm 为 local_cap、fixed_mid_low、no_cap、fixed_ff；status=complete。填写每个格点的实测结果。

## Plan
① 在副本统一 UTC 轨道与评分网格。② 固定每区 σx、同一 mask、种子 0/1/2 和迭代数。③ 对比本区上限、固定 MID 低 σt、无上限，另列固定 FF。④ 分区列 NRMSE、λ、涡度相关、激活分支。⑤ 不用目标区真值挑常量。

## Verification
`controls.csv`、`transfer.md`、若实跑附命令与差异补丁。

3 区×4 臂×3 种子，明确哪些是计划；常量不能误用 0.01 代替 MID 低值。缺任一臂不得通过；删除“重访是唯一原因”。

## Evidence
See the [iteration ledger](../iterations/README.md) for submission receipts.

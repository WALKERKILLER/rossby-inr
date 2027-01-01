# C2 · 修正格距并隔离未来信息

Artifact-Version: 1
Status: Approved
Base: fc3e05dcc7c4c2e5326a0ad85151c99f8690ca64

## Intent
修正格距并隔离未来信息

## Contract
dx≈4.381、dy≈5.560 km；梯度 (2,3)，二阶 (xx,xy,yy)=(2,1,−2)。D21 最大梯度与 D335 人机组偏移约 458/289 km，说明不是得分改善。

提交 tests.csv（解析斜面及二次场的一/二阶导数、未来 SSH 扰动前后特征/奖励/路径）和 geometry.md（dx/dy、单位、测试向量、D21/D335 位移解释及代码/日志证据）；数值须符合 dx≈4.381、dy≈5.560 km、梯度(2,3)、二阶(2,1,-2)、位移≈458/289 km。
case 至少有 plane、quadratic、future_perturbation。各行均给数值；扰动前后 reward 和 path 分别填摘要指纹，必须相等。

## Plan
① 按投影算 dx、dy。② 对 η=2x+3y 和 η=x²+xy−y² 验证一二阶差分内部点。③ 仅改梯度重放，比较新旧起点集合。④ 保留未来轨道，替换未来 SSH 后检验部署特征，速度只用历史。

## Verification
`geometry.md`、`tests.csv`，有实现则交 `.patch` 和执行日志。

dx≈4.381、dy≈5.560 km；梯度 (2,3)，二阶 (xx,xy,yy)=(2,1,−2)。D21 最大梯度与 D335 人机组偏移约 458/289 km，说明不是得分改善。

## Evidence
See the [iteration ledger](../iterations/README.md) for submission receipts.

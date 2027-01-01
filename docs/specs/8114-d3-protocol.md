# D3 · 合并两版报告并记录取舍

Artifact-Version: 1
Status: Approved
Base: fc3e05dcc7c4c2e5326a0ad85151c99f8690ca64

## Intent
合并两版报告并记录取舍

## Contract
18 个意见 ID 均有处理结论、核验证据及页码；P0 有修正证据或明确撤回，三处摘要一致，PDF 能打开且无未解析引用。缺任一 PDF 不通过。

提交 candidate.zip，包内平铺文件（可打开的 EN/ZH PDF、源码差异、decisions.csv、编译摘要、待核事项）；decisions.csv 覆盖 18 个唯一意见 ID 且每项含决定/依据/页码，P0 有证据或撤回，摘要一致且无未解析引用。两个 PDF 均必需。
平铺上传两份不同的 PDF、相对基线的 .patch 或 .diff 及表格和说明。

## Plan
① 建立问题到页码清单，先核对修正记录。② 按样本、标定、迁移、负结果重排，区分历史协议与修正版。③ 同步三处摘要、两版正文、脚注和附录。④ 编译两版，检查引用和版面。

## Verification
`candidate.zip` 含 EN/ZH PDF、源码差异、`decisions.csv`、编译摘要和待核事项。

18 个意见 ID 均有处理结论、核验证据及页码；P0 有修正证据或明确撤回，三处摘要一致，PDF 能打开且无未解析引用。缺任一 PDF 不通过。

## Evidence
See the [iteration ledger](../iterations/README.md) for submission receipts.

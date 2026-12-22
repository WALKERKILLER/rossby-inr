# 选题四合理性调研与校验（2026-12-22）

本文记录对 `docs/plan.md` 选题四（Rossby 变形半径约束的 INR 稀疏海洋场重构）的文献核查结论，
以及据此对原方案所做的修订。所有修订已落实到代码与报告中。

## 1. 结论摘要

| 原方案要点 | 核查结论 | 处理 |
|---|---|---|
| INR 重构 SSH 是活跃方向 | 成立：Johnson et al. (2022, arXiv:2211.10444) 用 SIREN/FFN/MFN 做 SSH 插值，结论是“与 OI 相当且可扩展”；Li et al. (2026, GMD 19, 7349) 用 SIREN + 梯度正则在湾流 OSSE 上重构 SSH。 | 保留，作为相关工作与基线（SIREN）。 |
| 带宽 σ 普遍被当作超参数网格搜索 | 成立：FF-PINN 文献（Wang et al. 2021, CMAME）明确指出“尺度选择需要关于解的频率分布的先验知识”，未给出与物理长度的解析关系；海洋 INR 工作也均为调参。 | 这是本项目的切入缺口。 |
| σ 与 R_d 直接绑定 | **需修正**：Chelton et al. (2011) 观测到中高纬涡旋半径为 R_d 的 2–3 倍以上；Held & Larichev (1996) 给出 L_e ~ ξ R_d（ξ 为超临界度）。因此“携能尺度/R_d”随纬度变化，σ ∝ 1/R_d 不一定是唯一正确的物理尺度。 | RQ1 同时检验 σ*·R_d 与 σ*·L_E 两种塌缩；QG 实验中让 ξ 随纬度增加以复现该现象。 |
| 观测采样截断（Δobs） | **必须**：Ballarotta et al. (2019) 表明 DUACS 有效分辨率在高纬约 100 km、中纬约 200 km、赤道 800 km，远大于 R_d；轨道间距常大于 R_d。 | 采用双包络 σ = min(α/R_d, β/Δobs)，并在 Phase 1 中拟合、锁定常数。 |
| 时间带宽 σ_t = γ_t U_rms/R_d | 可行但多一个待定常数 γ_t。 | 改为无额外常数的色散关系：σ_t = σ_x · sqrt(U_rms² + c_R²)，c_R = βR_d² 为长 Rossby 波速（Chelton 2011 观测到涡旋以约 c_R 西传），U_rms 由沿轨 SSH 斜率估计，不使用真值。 |
| Chelton (1998) vs LaCasce (2020) R_d | 成立：两套数据均已下载（OSU 文本表；Figshare `WOA18_Ld.mat`，单位 m，HDF5/v7.3）。表面模态 R_d 普遍更大（本项目三个盒子：69/83、32/42、11/19 km）。 | 作为消融项。 |
| CMEMS GLORYS12V1 | 需要注册账号，本环境无凭据。 | 替换为同为 1/12° 的 HYCOM GOFS 3.1 再分析（GLBv0.08/expt_53.X，THREDDS NCSS 免账号），3 个 1000 km 盒子 × 58 天。 |
| Ocean Data Challenge 2020a | 成立：数据可下（观测 437 MB，真值 11 GB，经 7890 代理约 3 MB/s）。排行榜：DUACS 4 nadir λx=1.42°，4DVarNet v2022 0.83°。 | 作为 Phase 3 的外部对标与滑翔机 OSSE 平台。 |
| pyqg | 只有 2022 年 Cython sdist，与 numpy 2 兼容性存疑。 | 自写 PyTorch 两层 QG 伪谱求解器（与 pyqg 方程/滤波/AB3 一致），用能量守恒与解析斜压不稳定增长率测试验证。 |

## 2. 人机协作的定位

原方案要求避免“把网格搜索包装成 Agent”。本项目中：
- **人类先验（预注册于 plan.md，由课题作者给出）**：R_d 尺度律、Okubo–Weiss 锋面/涡旋判据、
  滑翔机航速 0.3 m/s 的运动学约束、盲区优先原则。
- **Agent（Claude，执行与归因）**：读取 verifier JSON，提出并编程实现候选策略，执行实验，
  记录每轮假设与被裁判打回的原因（`logs/human_agent_trace.jsonl`）。
- 对照组“纯 Agent”只能使用通用不确定度/梯度特征与标量反馈，不使用上述物理先验。
- 限制：真实的人类介入只在方案设计层面（plan.md）发生，实验期间由 Agent 依据预注册先验执行；
  报告中如实说明。

## 3. 参考链接

- Johnson et al. 2022: https://arxiv.org/abs/2211.10444 ; 代码 https://github.com/jejjohnson/ml4ssh
- Li et al. 2026 (GMD): https://gmd.copernicus.org/articles/19/7349/2026/
- Wang, Wang & Perdikaris 2021: https://arxiv.org/abs/2012.10047
- Chelton et al. 2011 / 1998；数据 https://ceoas.oregonstate.edu/rossby_radius
- LaCasce & Groeskamp 2020；数据 https://doi.org/10.6084/m9.figshare.14336759
- Ballarotta et al. 2019: https://os.copernicus.org/articles/15/1091/2019/
- Held & Larichev 1996；Thompson & Young 2006/2007
- Ocean Data Challenge 2020a: https://github.com/ocean-data-challenges/2020a_SSH_mapping_NATL60
- HYCOM GOFS 3.1 expt_53.X: https://tds.hycom.org/thredds/catalogs/GLBv0.08/expt_53.X.html

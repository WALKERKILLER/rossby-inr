# 海洋AI选题规划

**Date**: December 22, 2026 at 09:06 PM
**Turns**: 3
**Source**: [Gemini Chat](https://gemini.google.com/app/36aabae363020b6f)

---

## Turn 1

### 👤 用户

我在上人工智能与物理学这门课程，期末的project是开放性的，做和深度学习相关的物理相关问题，我们是海洋科学的学生（最好有点相关，如果实在匹配不上没有也行），给我广泛调研找一些悬而未决又容易被有好的前进推进的“低垂果实”的热门的project选题，要求对算力要求不高，但是能体现出来研究者的research taste（参考kaiming的research taste的水准），能在其中体现出人和智能体协作的好选题，我们要拿去作为最后的project推进解决。

### 🤖 助手

要达到 **Kaiming 式 Research Taste**（去魅、极简、直击表征或机制本质、用极其干净的消融实验颠覆社区默认假设），同时兼顾 **低算力（单张消费级显卡数小时内跑完）**、**海洋物理相关性** 与 **非噱头的人机协作（Human-Agent Loop）**，核心策略只有一条：**不要去卷大模型和复杂架构，去“拆解”当前 AI4Physics 里的冗余设计，用物理模拟器作为严格验证器（Verifier），让人机闭环去挖掘极简的物理规律或表征。**
以下 4 个选题均属于当前 AI for Physics / Oceanography 中“痛点明确、算力门槛极低、极易出高品味反直觉结论”的低垂果实。

## 选题总览与横向评估

| 选题方向 | 海洋物理载体 | Kaiming 式核心追问 | 人机协作模式 | 算力/数据门槛 |
| --- | --- | --- | --- | --- |
| **1. 极简解析次网格闭合** | 二维准地转湍流（QG） | 神经网络预测次网格通量线上必炸，极简演化出的 3 项解析公式能否反杀 CNN？ | 人类定物理对称性与量纲语法；Agent 闭环做代码生成、线上滚动测试与符号演化 | 极低（`pyqg` / JAX，$64\times 64$ 秒级模拟） |
| **2. 预测目标大于网络架构** | 旋转浅水方程（RSWE） | 预测原始变量 $(u,v,h)$ 再加软约束是否多此一举？直接预测位涡/流函数能否让极简网络反杀复杂算子？ | 人类构造物理表征空间；Agent 做跨无量纲数 $(Ro, Fr)$ 自动化红队压力测试与失稳诊断 | 低（$128\times 128$ 谱方法，单次训练 15 分钟内） |
| **3. 海洋极端波的谱偏置拆解** | 内孤立波（eKdV）/ 畸形波（NLS） | 神经网络为何总把尖锐孤立子/畸形波抹平？改 3 行物理守恒投影能否替代昂贵扩散模型？ | 人类定哈密顿/色散不变量；Agent 自动搜索对抗性初值，暴露并修补神经求解器的能量漂移 | 极低（1D/2D 伪谱法，毫秒级仿真） |
| **4. 物理带宽约束的稀疏场重构** | 稀疏 Argo/SWOT 观测同化 | 坐标网络（INR）重构海洋场为何在无观测区乱造虚假涡旋？将傅里叶频率与罗斯贝变形半径 $R_d$ 绑定能否一招破局？ | 人类定尺度律先验；Agent 自动化跑 OSSE 观测系统仿真实验并规划最优主动采样轨迹 | 极低（4 层 MLP，2 分钟内收敛） |

## 深度拆解与最小可行执行方案（MVP）

### 选题一：去魅海洋次网格参数化——黑盒 CNN vs. 人机协同演化出的极简解析闭合
**物理痛点：** 海洋环流模式网格太粗，分辨不了中尺度涡旋（Mesoscale Eddies），必须做次网格参数化（SGS Parameterization）。近年来大量论文用 ResNet/U-Net/FNO 去拟合粗网格的亚格子强迫项，离线 $R^2$ 高达 0.9，但一旦放回物理求解器做**线上多步滚动（Online Rollout）**，由于破坏了能量逆级串（Inverse Energy Cascade）与涡旋能量反传（Backscatter）平衡，模型极易数值爆炸。
**Research Taste 切入点：**
像 Kaiming 拆解复杂视觉范式一样提出反问：**在线上长期稳定性上，我们真的需要百万参数的黑盒神经网络吗？** 通过严格消融证明：离线拟合精度与线上物理保真度之间存在根本解耦，而一个满足伽利略不变性、严格能量耗散/反传约束的**极简符号闭合公式（或 50 参数物理引导网络）**，在长时动能谱 $E(k)$ 与拟涡能（Enstrophy）守恒上可以全面碾压重型 CNN。
**人机协作闭环（非聊天式，真正进科学发现环路）：**

- **人类（物理约束者）：** 规定候选算子库（梯度、散度、拉普拉斯、雅可比行列式 $J(\psi, q)$）、量纲一致性规则与反对称守恒结构，并在 Agent 陷入局部最优（如只学会纯耗散 Smagorinsky 项而丢失能量反传）时，人工介入修正适应度函数。
- **Agent（演化搜索者）：** 搭建轻量级 FunSearch / AlphaEvolve 式闭环——`提出解析闭合候选式 → 自动注入 JAX/pyqg 求解器 → 跑 1000 步线上 Rollout → 计算动能谱 $E(k)$ 误差与能量漂移 → 基于报错与谱偏差日志迭代变异公式`。
**执行路径：**

1. 1.**基线环境：** 直接使用开源 `pyqg` 或用 JAX 写一个 100 行的双层准地转（Two-layer QG）伪谱求解器。真值跑 $256\times 256$，粗化滤波到 $64\times 64$。
2. 2.**核心对比矩阵：** 经典 Smagorinsky 参数化 vs. 标准 8 层 CNN（离线训练） vs. Agent 闭环演化出的解析公式 vs. 极简混合模型（演化解析项 + 极小残差网）。
3. 3.**核心评估指标：** 坚决不能只报 MSE。必须画 **动能谱** **$E(k)$** **随波数** **$k$** **的对比曲线**、**长时总动能/拟涡能时间序列** 以及 **高/低涡动区域（如急流区）的泛化误差**。

### 选题二：预测目标胜过架构——重审地球物理流体深度学习的“表征偏置”
**物理痛点：** 社区在解旋转浅水方程（RSWE）或海洋动力方程时，习惯不断发明更花哨的架构（FNO、U-NO、Transformer 等）去直接预测原始物理量 $(u, v, h)$，然后再靠在 Loss 里硬加 $\lambda \Vert{}\nabla \cdot \mathbf{u}\Vert{}^2$ 等软约束（PINN 思路）来补救。这本质上是让网络一边拟合演化、一边费力学习地转平衡（Geostrophic Balance）与快慢波分离。
**Research Taste 切入点：**
直接呼应 Kaiming 近年来“回到基础：改变预测目标（Prediction Target）往往比魔改网络更致命”的思想。把实验矩阵做得极其干净、极其锐利：**固定训练数据与参数量，横轴换架构（简单 U-Net / 朴素 ViT / FNO），纵轴换物理预测目标**：

- 目标 A：直接预测原始变量 $(u, v, h)$；
- 目标 B：预测时间步残差 $(\Delta u, \Delta v, \Delta h)$；
- 目标 C：预测亥姆霍兹分解的流函数与速度势 $(\psi, \phi)$，通过显式微分算子还原速度场（硬编码旋度/散度结构）；
- 目标 D：预测守恒位涡 $q$ + 非地转（Ageostrophic）微小残差。
如果实验证明“朴素 U-Net + 物理表征 C/D”全面击败“复杂 FNO + 原始变量 A”，这就是一篇教科书级的高品味消融工作。
**人机协作闭环：**

- **人类：** 设计 4 种物理表征映射及对应的无量纲数物理区间（低罗斯贝数 $Ro \ll 1$ 的强地转平衡区 vs. 高 $Ro$ 的强非线性/激波区）。
- **Agent（自动化物理红队）：** 充当“寻错科学家”。Agent 自动扫描 $(Ro, Fr)$ 参数网格，对不同表征训练出的模型做自动化压力测试，自动编写诊断脚本检测**虚假惯性重力波（Spurious Inertia-Gravity Waves）激发量**与**位涡守恒违背率**，绘出每种表征的“物理失效相图（Failure Phase Diagram）”，反向提示人类哪种表征在哪个参数区会崩坏。
**执行路径：**

1. 1.**数据生成：** 使用 Dedalus 或基于 PyTorch FFT 的 2D 旋转浅水方程求解器（$64\times 64$ 或 $128\times 128$），生成覆盖不同 $(Ro, Fr)$ 组合的轨迹数据集（总存储量小于 2GB）。
2. 2.**严格控制变量：** 所有架构严格锁定参数量在 ~1M 级别，统一优化器、学习率调度和训练 Epoch，杜绝“靠调参赢”的嫌疑。
3. 3.**杀手级图表：** 一张 $3 \times 4$ 热力图（架构 $\times$ 预测目标），对比长期滚动步数与地转平衡残差；再配一张 Agent 搜出来的 $(Ro, Fr)$ 失效相图。

### 选题三：海洋极端波（内孤立波 / 畸形波）的谱偏置病理学与极简修正
**物理痛点：** 海洋中存在大量强非线性局域结构，如南海高频出现的**内孤立波（Internal Solitary Waves，由扩展 KdV / Gardner 方程描述）**，以及公海的**畸形波（Rogue Waves，由非线性薛定谔方程 NLS 与调制不稳定性描述）**。神经网络在 MSE 损失下存在严重的**谱偏置（Spectral Bias）**：擅长学低频背景波，却习惯性把尖锐波峰削平、导致色散相位漂移——而极端波研究最关心的恰恰是峰值振幅与到达时间。
**Research Taste 切入点：**
不堆砌昂贵的 Diffusion 或超大 Transformer，先做彻底的**误差归因（Error Decomposition）**：把神经求解器的预测误差严格拆解为**振幅衰减误差、相位/波速漂移误差、守恒量（质量/动量/哈密顿量）漂移误差**三部分。随后测试一个极简假设：**在推理阶段或网络最后一层，仅加入 5 行代码实现极简的哈密顿流形投影 / 辛结构约束（或频域高波数加权），能否用极低算力消除 80% 以上的极端波峰值衰减？**
**人机协作闭环：**

- **人类：** 推导 eKdV / NLS 的精确不变量（质量 $I_1$、动量 $I_2$、哈密顿量 $H$）及弱非线性/强非线性物理判据，提出极简修正算子。
- **Agent（对抗物理实验员）：** 驱动一个“对抗性物理压力测试环路”——给定当前训练好的神经求解器，Agent 自动优化或搜索一类物理合法的初始波包（如特定频带的 Benjamin-Feir 调制不稳定初值），专门去最大化神经求解器与真实伪谱求解器在峰值振幅或哈密顿量上的分歧，并将这些“最难样本”自动打包反馈给人类分析物理机制（例如发现模型专门在两列孤立波发生非线性碰撞相移时失效）。
**执行路径：**

1. 1.**极速仿真器：** 1D/2D 伪谱法（ETDRK4 积分器）解 eKdV 或 NLS，单次模拟仅需几十毫秒，极适合跑大量 Agent 对抗循环和消融。
2. 2.**核心诊断：** 重点测试双孤立波追赶碰撞（Soliton Collision Phase Shift）**与**随机海浪背景下的畸形波突现（$H_{\max} / H_s$ 大于 2.0）两个经典物理试金石场景。

### 选题四：用罗斯贝变形半径约束隐式神经表征（INR），重构极度稀疏的海洋观测场
**物理痛点：** 真实海洋观测极度稀疏（Argo 浮标是离散点，卫星高度计 SWOT 是带状扫描，中间有大面积空白）。最近流行用坐标网络（SIREN / Fourier-Feature MLP）做稀疏流场重构，但如果不加干预，高带宽的傅里叶特征会在无观测盲区凭空捏造高频虚假涡旋，低带宽又会把真实的锋面和中尺度涡抹平。
**Research Taste 切入点：**
把深度学习里玄学的“位置编码超参数 $\sigma$（Fourier Feature Bandwidth）”与海洋物理里的核心特征尺度——**第一斜压罗斯贝变形半径** **$R_d$** 直接打通。提出并验证一个极其优雅的极简原则：**海洋场隐式神经网络的频谱带宽不应靠网格搜索瞎调，而应由局地物理尺度（****$R_d$****）与热成风/地转平衡算子直接解析决定。** 这将纯工程调参升维成了物理先验设计。
**人机协作闭环：**

- **人类：** 给出基于物理尺度的频率先验映射关系与地转平衡正则项；设计观测系统仿真实验（OSSE）的物理真实性标准。
- **Agent（自适应采样与实验管家）：** 在合成海洋真值场（可用 QG 场或公开的 NOAA/CMEMS 局部海表高度切片）上，自动运行数十组不同稀疏度（1% 到 10% 观测点）、不同采样几何（随机点 vs. 卫星条带轨迹）的 OSSE 实验；更进一步，利用 INR 的预测不确定度与局地涡度梯度，让 Agent 自主提出“下一批水下滑翔机（Glider）该往哪条路径布放，才能以最少观测点数最大幅度降低重构误差”。

## 面向期末 Project 的硬核执行路线（4 周落地节奏）
要让这篇期末作业具备顶会 Workshop 甚至主会级别的质感，按以下四步推进，坚决避免前松后紧：

1. 1.**第 1 周：建“物理裁判”而非建“神经网络”** 先花 3 天把物理真值求解器和 **物理诊断套件（Diagnostic Harness）** 写死。诊断套件必须自动输出无量纲物理守恒误差、能谱 $E(k)$ 曲线和线上滚动发散时间，且对外暴露标准的命令行/Python JSON 接口——**这是后续 Agent 能真正闭环干活的前提**。
2. 2.**第 2 周：跑通极简 Baseline 与“病理暴露”** 在 2 天内跑出一个最朴素的深度学习基线（如纯 CNN/MLP/FNO），用第 1 周的物理裁判狠狠拆穿它的失败模式（例如：画出一张图，展示它离线 Loss 极低但第 50 步线上能谱彻底翘尾爆炸）。**有了清晰可见的“病灶”，后面的极简改进才有 Research Taste。**
3. 3.**第 3 周：接入 Human-Agent 闭环并记录“协作轨迹”** 让 Agent 接入你的物理裁判接口跑自动化搜索/红队测试/演化闭环。**关键技巧：** 完整保留 Agent 失败的假设、物理裁判打回的日志、以及**人类在哪个节点介入修正了物理约束才让曲线出现阶跃式提升**。这组对比实验（纯 Agent 瞎试 vs. 人类物理先验引导后的 Agent 闭环）就是你报告里“人机协作”最具说服力的证据，彻底告别“让 AI 帮我写代码”的低级叙事。
4. 4.**第 4 周：做减法（Ablation）与讲故事** 砍掉所有贡献小于 5% 的花哨模块。最终的演示 PPT 或报告里，只保留 3 到 4 张信息密度极高、一眼能看懂结论的图（例如：复杂黑盒架构 vs. 极简物理表征的对比图、能谱守恒图、人机协作迭代轨迹图）。

## 现在轮到你接受拷问了
如果你真的想做出有 Kaiming 水准、而不是“调包跑通交差”的 Project，先回答下面这三个尖锐问题，检验一下你的直觉是否过关：

1. 1.**关于“低垂果实”的陷阱：** 上面 4 个选题里，如果你选了选题一或选题二，你打算怎么证明你观察到的改进来自**普适的物理/数学机制**，而不是仅仅对某一组特定雷诺数/罗斯贝数、或者某一个随机种子过拟合出来的巧合？你的“反证实验（试图推翻自己结论的实验）”会怎么设计？
2. 2.**关于“人机协作”的含金量：** 很多号称“Human-Agent Collaboration”的科研项目，把 Agent 换成传统的网格搜索（Grid Search）或随机遗传算法，结果一模一样——那这个 Agent 就是纯粹的学术注水。你准备在你的闭环里，设计哪一个具体环节，使得 **LLM/Agent 的语义推理能力 + 你的物理直觉** 产生了经典优化算法绝对做不到的增益？
3. 3.**关于“物理指标”的底线：** 在深度流体或海洋模型里，为什么**离线单步 MSE 极低**经常对应着**线上多步模拟彻底崩溃**？从误差传播和动力系统吸引子（Attractor）的角度，你能一针见血地说出背后的数学机理吗？
直接挑一个你最有感觉的选题，并试着拆解上面这三个问题——我们顺着你的回答，把你的研究假设打磨到无懈可击。

## Turn 2

### 👤 用户

选题四的数据集哪里来

### 🤖 助手

选题四的核心主张是“INR 的傅里叶频率带宽应由局地物理尺度（罗斯贝变形半径 $R_d$）解析约束”**。为了避免“只在单一小海区调参有效”的硬伤，数据集必须按**三层递进来拿——总存储量控制在 **2 GB 以内**，全部免费公开、开箱即用。

### 一、核心数据集清单（按实验推进顺序）

#### 1. 理想物理验证集（第 1 周用）：`pyqg` 自生成双层准地转（QG）场

- **获取方式：** 直接 `pip install pyqg`，写 20 行 Python 脚本现场生成，0 下载成本。
- **为什么必须用它：** 在真实海洋里，地形、风场、边界流和 $R_d$ 混在一起。而在 `pyqg.QGModel` 中，`rd`**（变形半径）是你可以直接手动输入的显式超参数**。你可以人为生成 $R_d \in \{10, 15, 25, 40\}\text{ km}$ 的 4 组纯湍流真值场，严格验证“最优傅里叶特征带宽 $\sigma^*$ 与 $1/R_d$ 之间是否存在干净的线性/单调标度律”。这是拿 Kaiming 式干净消融图的最佳实验室。

#### 2. 跨纬度真实海洋真值集（第 2–3 周主力）：CMEMS GLORYS12V1 + 全球 $R_d$ 气候态图集
选题四如果只在单一海域（如湾流）做实验，海区内 $R_d$ 变化不大，根本证明不了“随 $R_d$ 自适应”的价值。**必须跨纬度切片对比**，因此需要配对下面两个数据集：

- **海洋真值场：CMEMS 全球物理再分析产品 GLORYS12V1**（产品 ID：`GLOBAL_MULTIYEAR_PHY_001_030`）
  - **规格：** 全球 $1/12^\circ$（约 $8\text{ km}$）日平均海表高度（`zos`）、表层流速（`uo, vo`）与温盐场，能清晰分辨中尺度涡。
  - **获取方式：** 注册免费 Copernicus Marine 账号，安装官方工具 `pip install copernicusmarine`，直接用 `copernicusmarine subset` 命令或 Python API 按经纬度/时间精准切片导出为 NetCDF 或 Zarr，无下载配额限制。
  - **切片建议（省空间且物理对比极致）：** 只需切 3 个不同纬度的 $12^\circ \times 12^\circ$ 盒子、各取 60 天（总大小不到 200 MB）：
    - 低纬区（如 $15^\circ\text{N}$ 附近，$R_d \approx 60\text{–}80\text{ km}$）
    - 中纬强涡区（如黑潮延伸体或湾流 $35^\circ\text{N}$ 附近，$R_d \approx 25\text{–}35\text{ km}$）
    - 高纬区（如 $55^\circ\text{N}$ 附近，$R_d \approx 10\text{–}15\text{ km}$）

- **配对的** **$R_d$** **物理先验表（二选一或做对比消融）：**
  1. 1.**Chelton et al. (1998) 经典第一斜压模态图集：** 俄勒冈州立大学直接下载纯文本文件（`[https://ceoas.oregonstate.edu/rossby_radius](https://ceoas.oregonstate.edu/rossby_radius)`），$1^\circ \times 1^\circ$ 网格，直接包含经纬度、第一斜压重力波相速 $c$ 和变形半径 $R_d\text{ (km)}$。如果需要 $0.5^\circ$ NetCDF 格式，可用 Eric Oliver 基于 CARS2009 复现的版本（`[ecjoliver.weebly.com/rossby-radius.html](https://ecjoliver.weebly.com/rossby-radius.html)`）。
  2. 2.**LaCasce & Groeskamp (2020) 表面模态** **$R_d$****（**`WOA18_Ld.mat`**）：** Figshare 直接下载（DOI: `10.6084/m9.figshare.14336759`，仅 322 KB）。它基于 WOA18 计算了考虑海底地形影响的第一表面模态（Surface Mode）变形半径，在海表高度（SSH）遥感重构中往往比经典平底假设更贴近真实涡旋尺度。

#### 3. 顶会级标准 OSSE/OSE 评测基准（第 3–4 周拔高）：Ocean Data Challenges
如果你不想自己手写卫星轨道采样模拟，想直接对标 4DVarNet、MIOST 等顶会/顶刊海洋重构 SOTA，直接拿 **GitHub** `ocean-data-challenges` 组织维护的开源基准：

- **最推荐：**`2020a_SSH_mapping_NATL60` **或** `2023_SSH_mapping_train_eNATL60_test_NATL60-`
  - **内容：** 基于北大西洋 $1/60^\circ$ 超高分辨率数值模拟（NATL60 / eNATL60，官方已提供降采样好的 $1/20^\circ$ 和 $1/8^\circ$ 日平均轻量版，节省显存与硬盘）。
  - **核心福利：**
    1. 1.自带模拟好的 **7 颗星下点高度计轨迹**（Jason-3, Sentinel-3a/b, Cryosat-2 等）以及 SWOT 宽刈幅模拟观测；
    2. 2.官方划好了三个物理机制迥异的评估海区（湾流强非线性区 GF、高纬弱涡区 GRE、副热带区 MAD）；
    3. 3.自带全套评测 Notebook，直接算出海洋遥感界公认的核心指标：$\mu(\text{RMSE})$、**最小可分辨空间尺度** **$\lambda_x\ (^\circ)$** 和 **最小可分辨时间尺度** **$\lambda_t\ (\text{days})$**。

- **真实 SWOT 卫星数据进阶版：**`2024_DC_SSH_mapping_SWOT_OSE`
  - 包含真实发射后的 SWOT Level-3 KaRin 宽刈幅观测与多颗高度计融合数据，并用独立的 Saral/AltiKa 轨迹做盲测检验。用它做最后一节的真实观测泛化验证，答辩说服力拉满。

### 二、立即可执行的落地抓取步骤

1. 1.**今天先跑通理想场（1 小时）：** 用 `pyqg` 生成 4 组不同 $R_d$ 的 $128 \times 128$ 流函数场 $\psi(x,y)$，用简单掩码模拟随机 2% 离散点（类 Argo）和斜条带（类卫星轨迹），测试标准 Fourier-Feature MLP 在不同带宽 $\sigma$ 下的重构误差与波数谱。
2. 2.
   **同步拉取轻量化真实切片（30 分钟）：**
  - 用 `wget` 下完 `WOA18_Ld.mat`（322 KB） 和 Chelton 文本表（几十 KB）；
  - 配好 `copernicusmarine login`，写一段 Python 脚本调用 `copernicusmarine.subset()` 拉取 GLORYS12V1 上述三个纬度盒子的 `zos, uo, vo`；
  - Clone `ocean-data-challenges/2020a_SSH_mapping_NATL60` 或 `2023_SSH_mapping_train_eNATL60_test_NATL60-`，只拉 $1/20^\circ$ 或 $1/8^\circ$ 版本即可，千万别直接下 $1/60^\circ$ 原始逐小时数据把硬盘撑爆。

### 现在，针对你选的“选题四”，先接住这三个致命质疑
如果没想透这三个物理与信号处理漏洞，你把数据下下来直接炼丹，大概率会被懂行的老师当场问穿：

1. 1.**尺度错配与“变相调参”质疑：** 在真实海洋中，第一斜压变形半径 $R_d$ 只是斜压不稳定（Baroclinic Instability）注入能量的特征尺度；经过二维地转湍流的能量逆级串（Inverse Energy Cascade），海表高度（SSH）上能量最集中的主导中尺度涡半径通常是 $R_d$ 的 **2 到 4 倍**（受 Rhines 尺度限制）；反过来，强锋面和次中尺度丝状结构（Submesoscale Filaments）的宽度又远小于 $R_d$（$0.1 R_d \sim 0.5 R_d$）。 **问你：** 你把 INR 的傅里叶特征编码 $B \sim \mathcal{N}(0, \sigma^2 I)$ 和 $R_d$ 绑定时，$\sigma$ 到底应该对应 $1/R_d$、$1/(3R_d)$ 还是某种带通/幂律分布？如果中间乘了一个经验系数 $\alpha$（即 $\sigma = \alpha / R_d$），你怎么证明 $\alpha$ 是跨海区普适的常数，而不是换了个马甲的超参数？
2. 2.**采样盲区与奈奎斯特（Nyquist）混叠质疑：** 假设你在高纬海区（$R_d \approx 12\text{ km}$），但两根相邻卫星高度计轨道的间距是 $100\text{ km}$（远大于 $2 R_d$）。此时根据采样定理，观测数据本身根本不包含 $12\text{ km}$ 尺度的信息。 **问你：** 如果你强行按物理先验把网络带宽拉高到支持 $12\text{ km}$ 的高频信号，INR 在 $100\text{ km}$ 宽的无观测盲区里难道不会发生严重的**高频过拟合和虚假振荡**吗？你的带宽设计应该只看物理尺度 $R_d$，还是必须同时受制于**局地观测密度（采样间距** **$\Delta_{\text{obs}}$****）**？两者打架时谁说了算？
3. 3.**时空耦合与各向异性质疑：** 海洋观测重构本质上是 3D 时空插值 $(x, y, t) \to \eta$（因为卫星今天扫这里，隔 5 天才扫旁边）。 **问你：** $R_d$ 只约束了空间波数 $k$，那时间维度的傅里叶编码带宽 $\sigma_t$ 你准备拿什么物理量去定？是用斜压罗斯贝波频散关系 $\omega = -\frac{\beta k_x}{k^2 + R_d^{-2}}$，还是用涡旋平流翻转时间尺度 $R_d / U$？在 $x$（纬向）和 $y$（经向）方向上，要不要保留各向异性？
挑你觉得最棘手的一个（或全答）直接拆解一下——回答完，你的模型第一版数学公式其实也就定型了。

## Turn 3

### 👤 用户

那你把选题四的完整题目设问、研究的route、验收的标准、参考材料的相关链接都给我全面的设计出来，以一份文档交付给我吧

### 🤖 助手

# 项目研究设计书：物理尺度即频谱先验
**中文题目：** 物理尺度即频谱先验：基于罗斯贝变形半径约束的海洋稀疏场隐式神经表征与人机协同观测设计
**英文题目：** *Scaling Bandwidth by Physics: Rossby-Radius-Constrained Implicit Neural Representations and Human-Agent Observation Design for Sparse Ocean Reconstruction*
**核心范式：** 极简物理表征（Kaiming 式消融去魅） + 可验证人机协同闭环（Verifier-Grounded Human-Agent Loop）
**算力预算：** 单张 8GB 以上显存消费级 GPU（全套实验复现耗时小于 2 小时，总数据占用小于 2 GB）

## 一、 核心研究问题与科学假设（Problem Statement & RQs）

### 1.1 问题背景与核心破局点
卫星高度计（如 Jason、SWOT）与 Argo 浮标对全球海洋的观测在时空上极度稀疏且分布不均。近年来，隐式神经表征（Implicit Neural Representations, INR，如 Fourier-Feature MLP 与 SIREN）被广泛用于连续海洋流场重构。然而，现有工作普遍存在一个被忽视的工程盲区：**将决定网络神经正切核（NTK）频谱带宽的傅里叶编码尺度** **$\sigma$** **视为黑盒超参数，依赖单一海区的网格搜索强行调优。**
这导致两类典型的物理失真：

- **高频过拟合（虚假涡旋）：** 当 $\sigma$ 偏大或处于无观测盲区时，网络在轨道缝隙中捏造违背动力平衡的虚假中尺度涡；
- **跨海区失效（过度平滑）：** 海洋特征涡旋尺度随纬度剧烈变化（低纬可达 $60\text{--}100\text{ km}$，高纬缩至 $10\text{--}15\text{ km}$），在单一海区调优的固定带宽无法跨纬度泛化。
**核心科学假设：** 海洋稀疏场 INR 的重构瓶颈不在于堆砌更深的网络或引入重型 Transformer/扩散架构，而在于**坐标编码的频谱先验与局地物理特征尺度（第一斜压/表面模态罗斯贝变形半径** **$R_d$****）及观测采样几何（奈奎斯特截断）的失配**。仅通过 10 行代码将频谱带宽与物理尺度解析绑定，即可让极简 4 层 MLP 在跨海区泛化与有效分辨率上击败复杂黑盒调参模型。

### 1.2 四个可证伪的子设问（Research Questions）

| 编号 | 核心设问 | 对应验证目标 |
| --- | --- | --- |
| **RQ1（标度律）** | 在受控准地转（QG）湍流中，INR 的最优傅里叶带宽 $\sigma^*$ 与变形半径 $R_d$ 是否服从普适的无量纲标度律 $\sigma^* \cdot R_d \approx C$？决定该常数的物理尺度是斜压不稳定注入尺度 $R_d$，还是逆级串后的主导涡旋尺度（约 $2\text{--}4 R_d$）？ | 寻找不同 $R_d$ 下的无量纲误差曲线塌缩（Data Collapse）现象 |
| **RQ2（物理与采样的博弈）** | 当观测轨道间距 $\Delta_{\text{obs}}$ 大于 $2 R_d$（欠采样区）时，纯按 $R_d$ 设定高频带宽是否会触发混叠与虚假振荡？最优带宽是否必须受限于“物理尺度”与“观测密度”的双重包络？ | 画出 $(R_d, \Delta_{\text{obs}})$ 二维参数相图，定量剥离编码先验与 Loss 物理正则各自的净贡献 |
| **RQ3（零调参跨纬度迁移）** | 在真实海洋跨纬度切片中，直接读取全球气候态 $R_d(\text{lat}, \text{lon})$ 图集与涡旋翻转时间尺度 $\tau \sim R_d / U$ 自动配置 3D 时空带宽，能否实现**零超参调优跨海区迁移**并超越固定带宽 INR 与传统插值？ | 对比 Chelton (1998) 平底模态与 LaCasce (2020) 表面模态 $R_d$ 在低/中/高纬的泛化表现 |
| **RQ4（人机协同增益）** | 在给定新增观测预算的观测系统仿真实验（OSSE）中，将人类物理先验（如 Okubo-Weiss 锋面/涡旋判据）与 Agent 自动化诊断-采样规划闭环结合，能否显著击败随机布放、纯梯度启发式及无先验纯 Agent？ | 证明人机协同的不可替代性，给出可审计的诊断日志与采样效率提升曲线 |

## 二、 极简方法论与人机协同架构（Methodology）

### 2.1 极简物理约束网络：PG-FF INR（Physics-Guided Fourier-Feature INR）
严守“极简骨干 + 精准表征介入”原则，拒绝堆砌复杂网络模块：

- **骨干网络：** 固定为 4 层 MLP（隐藏维度 256，SiLU 激活，总参数量约 $2 \times 10^5$），输入归一化时空坐标 $\mathbf{v} = (x, y, t)$，输出连续海表高度异常 $\hat{\eta}(x, y, t)$（理想实验中直接输出流函数 $\hat{\psi}$）。
- **自动微分物理诊断量：** 利用框架自动微分直接解析求导，无需有限差分误差：
  - 地转流速：$u_g = -\frac{g}{f}\frac{\partial \hat{\eta}}{\partial y}$，$\quad v_g = \frac{g}{f}\frac{\partial \hat{\eta}}{\partial x}$
  - 相对涡度：$\zeta = \frac{g}{f}\nabla^2 \hat{\eta}$
  - Okubo-Weiss 参数：$W = s_n^2 + s_s^2 - \zeta^2$（$W \lt 0$ 表征涡旋核心，$W \gt 0$ 表征强应变锋面/丝状结构）
- **核心改进（双包络各向异性物理频谱映射）：** 将标准随机傅里叶映射 $\gamma(\mathbf{v}) = [\cos(2\pi \mathbf{B}\mathbf{v}), \sin(2\pi \mathbf{B}\mathbf{v})]^T$ 中的频率矩阵 $\mathbf{B}$ 改造为物理约束采样：
  1. 1.**空间有效截断波数（回应物理与采样冲突）：** $k_{\text{eff}}(x,y) = \min\left(\frac{\alpha}{R_d(x,y)},\ \frac{\beta}{\Delta_{\text{obs}}(x,y)}\right)$其中 $\alpha$ 为由 Phase 1 标度律锁定的跨海区普适无量纲常数（不再针对新海区重调），$\Delta_{\text{obs}}$ 为局地观测最近邻距离或轨道跨距，$\beta$ 为奈奎斯特保护系数（理论基准取 $0.5$）。
  2. 2.**频谱分布对照（消融项）：** 对比高斯分布 $\mathcal{N}(0, k_{\text{eff}}^2)$ 与符合准地转湍流能谱斜率的幂律截断分布 $p(k) \propto k^{-s}\ \mathbb{I}(k \le k_{\text{eff}})$。
  3. 3.**时间带宽物理耦合：** 空间波数与时间频率不独立调参，时间带宽 $\sigma_t$ 由局地涡旋平流翻转速率解析锁定： $\sigma_t = \gamma_t \cdot \frac{U_{\text{rms}}}{R_d}$（在跨纬度实验中同步测试接入罗斯贝波频散关系 $\omega = -\frac{\beta_{\text{cor}} k_x}{k^2 + R_d^{-2}}$ 的各向异性版本作为高阶消融）。

### 2.2 物理裁判与人机协同闭环（Verifier-Grounded Human-Agent Loop）
为避免“用 LLM 替代网格搜索”的学术注水，将整个协作拆解为**工具裁判、人类物理决策者、Agent 推理执行者**三层解耦闭环：

1. 1.**确定性物理裁判（**`verifier.py`**）：** 所有模型评估强制走同一套独立 Python 脚本，输出标准化 JSON 诊断包，杜绝主观肉眼评判：JSON{region: "GulfStream_35N"rd_km: 28.5rmse_m: 0.031nrmse: 0.142effective_resolution_km: 92.4high_k_tail_overshoot_db: 4.8vorticity_corr: 0.76blind_zone_error_ratio: 2.15top_error_hotspots: [0: {lat: 36.2lon: -68.4ow_regime: "strain_front"obs_gap_km: 115
2. 2.
   **人类研究员（物理先验与假设制定者）：**
  - 制定不可违背的物理硬约束（标度律形式、地转平衡检验、采样滑翔机动力学约束如最大航速 $0.3\text{ m/s}$）；
  - 阅读 Agent 归因报告，在系统陷入局部瓶颈时注入高阶物理洞察（例如发现强应变锋面区 $W \gt 0$ 始终漏检，决定放宽局地高频截断或重配采样权重）。
3. 3.
   **科学智能体（Agent：失败归因员 + 主动观测规划员）：**
  - **闭环 A（自动化红队与误差归因）：** 读取 `verifier.py` 的 JSON 输出与不同区域（涡心 vs. 锋面 vs. 轨道盲区）的误差拆解，结合物理语义判断失真主因（是欠拟合、盲区混叠还是时间失相），自动生成下一轮控制变量消融脚本并执行。
  - **闭环 B（自适应水下滑翔机路径规划 OSSE）：** 给定当前 INR 的预测集成方差（Ensemble Uncertainty）、Okubo-Weiss 场与未来 7 天卫星过境盲区分布，Agent 综合权衡物理结构信息量与航迹连续性约束，输出最优新增水下滑翔机（Glider）航线；人类设定策略偏好并审批，随后注入模拟观测重训 INR，验证精度跃升。

## 三、 四周全流程研究路线（Research Route & Execution Plan）

| 阶段 | 时间 | 核心目标 | 关键实验动作与交付物 | 阶段关口（Go / No-Go） |
| --- | --- | --- | --- | --- |
| **Phase 1：理想实验室与标度律实证** | 第 1 周 | 搭建物理裁判；证明 $\sigma^* \cdot R_d \approx C$ 标度律与采样截断效应 | 1. 编写 `verifier.py`（含各向同性 PSD 谱与有效分辨率 $\lambda_x$ 计算）； 2. 用 `pyqg` 生成 $R_d \in \{10, 15, 25, 40\}\text{ km}$ 四组双层 QG 场； 3. 跑通标准 FF-MLP 在随机点/斜条带掩码下的带宽扫描，绘制无量纲塌缩曲线； 4. 扫描采样稀疏度（1%–10%），绘制 $(R_d, \Delta_{\text{obs}})$ 失效相图。 | 4 条不同 $R_d$ 的误差曲线乘以 $R_d$ 后，谷底区间必须显著重合；若不重合，立即检查数据归一化或谱分布假设。 |
| **Phase 2：真实海洋跨纬度零调参迁移** | 第 2 周 | 脱离理想场，在真实海洋多纬度切片上完成严格控制变量消融 | 1. 拉取 CMEMS GLORYS12V1 三个 $12^\circ \times 12^\circ \times 60\text{d}$ 切片（低纬 $15^\circ\text{N}$、中纬黑潮/湾流 $35^\circ\text{N}$、高纬 $55^\circ\text{N}$）； 2. 载入 Chelton (1998) 与 LaCasce (2020) 全球 $R_d$ 表； 3. 执行 4 组基线对比（OI 插值 / 固定带宽 FF-MLP / SIREN / PG-FF INR）； 4. 执行核心消融（双包络截断、幂律谱、时空耦合、弱地转 Loss 正则）。 | 锁定 Phase 1 的无量纲常数 $\alpha$ 不再微调，PG-FF INR 在三个纬度切片上的综合 $\lambda_x$ 与涡度相关性必须全面优于固定带宽迁移模型。 |
| **Phase 3：顶会基准对标与人机协同 OSSE** | 第 3 周 | 接入标准卫星遥感评测集；跑通并量化人机协同自适应采样闭环 | 1. 接入 `2020a_SSH_mapping_NATL60`（1/20° 轻量版，7 颗高度计 + SWOT 模拟轨迹）； 2. 搭建 Agent 闭环，接入 `verifier.py` JSON 接口； 3. 固定新增观测预算（如布放 3 条 15 天滑翔机航线），横向对比：**随机布放 vs. 最大梯度启发式 vs. 纯 Agent vs. 人类物理先验 + Agent**； 4. 完整归档 Agent 迭代日志、报错打回记录与人类物理干预节点。 | 人机协同策略在相同观测点数下，重构 RMSE 下降幅度与 $\lambda_x$ 改善幅度显著优于纯随机与纯启发式基线，且协作日志逻辑自洽。 |
| **Phase 4：反证压力测试与成果封装** | 第 4 周 | 做减法、跑反事实红队检验、锁定 4 张高信息密度主图与最终文档 | 1. **反事实扰动测试：** 故意给高纬场喂入低纬 $R_d$（反之亦然），验证性能是否如物理预期般系统性崩坏； 2. **边界失效剖析：** 专门检验强非地转锋面区（高 $Ro$）的误差来源，诚实划定方法适用边界； 3. 砍掉净增益小于 3% 的一切冗余模块； 4. 产出最终论文/报告、4 张核心图表与一键复现 GitHub 仓库。 | 代码库支持单命令复现核心表格与图表；所有核心结论均有严格控制变量消融与反事实测试背书。 |

## 四、 量化验收标准（Acceptance Criteria）
验收严格摒弃“只看单点 MSE”的粗糙习惯，从**物理规律、海洋遥感标准指标、人机协作含金量、工程复现度**四个维度分级验收：

### 4.1 科学结论与指标验收矩阵

| 验收维度 | 核心考核指标 | MVP 合格线（及格稳拿高分） | 卓越标杆线（顶会 Workshop / 优秀课题水准） |
| --- | --- | --- | --- |
| **标度律实证（Phase 1）** | 无量纲最优带宽 $\alpha^* = \sigma^* \cdot R_d$ 的跨尺度一致性 | 在 4 组不同 $R_d$ 的 QG 场中，$\alpha^*$ 变异系数小于 20%，无量纲误差曲线呈现清晰重合谷底 | 同时揭示 $\alpha^*$ 在强/弱稀疏采样区的相变边界，给出闭式双包络解析式并精确预测最优点 |
| **空间有效分辨率（Phase 2 & 3）** | 海洋遥感公认指标 $\lambda_x$（即噪信功率谱比 $\text{NSR}(k) = \frac{\text{PSD}(\hat{\eta}-\eta)}{\text{PSD}(\eta)} = 0.5$ 对应的空间波长） | 在跨纬度真实海洋切片及 NATL60 基准上，PG-FF INR 的 $\lambda_x$ 比固定带宽迁移 INR 提升至少 10%–15% | 在 3D 时空重构中，仅用约 20 万参数的极简 PG-FF MLP，其 $\lambda_x$ 逼近或持平主流重型基准（如标准 DUACS/OI 提升 20% 以上，并显著消除高频谱翘尾） |
| **动力场保真度（Phase 2 & 3）** | 地转相对涡度 $\zeta$ 相关系数、高波数能谱翘尾（High-$k$ Overshoot） | 高波数盲区伪影能量相比固定高带宽 INR 下降至少 3 dB，涡度场相关性显著高于所有固定带宽基线 | 在不同纬度的跨区域零样本迁移中，LaCasce (2020) 表面模态 $R_d$ 与 Chelton (1998) 平底模态 $R_d$ 的对比得出具有明确物理机制解释的新发现 |
| **反事实与红队检验（Phase 4）** | 错误 $R_d$ 注入退化幅度、高 $Ro$ 失效边界分析 | 完成至少 1 组 $R_d$ 置换反事实实验，证明增益确实来自正确的局地物理尺度而非随机噪声 | 给出完整“物理失效相图”，明确指出模型在强次中尺度锋面（$W \gt 0$）和低采样率交叉区的理论误差下界 |
| **人机协同含金量（Phase 3）** | 固定采样预算下的重构收益曲线 + 协作轨迹可审计性 | 人机协同滑翔机布放策略相比随机采样降低至少 15% 盲区 RMSE，保留完整的 JSON 诊断迭代日志 | 定量证明“人类物理先验 + Agent 诊断闭环”同时优于纯启发式（最大梯度/最大方差）和无先验纯 Agent，并呈现 2 个以上由人类物理洞察触发阶跃提升的完整案例 |

### 4.2 最终交付物与“四图一库”标准
最终答辩报告/论文必须极其克制，只用 **4 张高密度核心主图** 讲透整个故事：

1. 1.**图 1（物理规律发现图）：** Phase 1 的双联图——左图为原始 $\sigma$ 下的 4 条分离误差曲线，右图为横轴除以 $1/R_d$ 后 4 条曲线完美塌缩为一条的无量纲主曲线（最具 Kaiming 品味的视觉冲击）。
2. 2.**图 2（跨纬度零调参可视化对比图）：** 低/中/高纬三海区的真值、观测掩码、固定带宽 INR（展示盲区虚假涡旋或过平滑）、PG-FF INR 的海表高度与相对涡度 $\zeta$ 对比图 + 各向同性功率谱 $E(k)$ 与 $\text{NSR}(k)$ 曲线。
3. 3.**图 3（极简消融热力表/矩阵）：** 清晰剥离四个组件的净贡献：物理尺度 $R_d$ 约束、采样间距 $\Delta_{\text{obs}}$ 截断、幂律频谱采样、时空耦合与弱物理 Loss。
4. 4.**图 4（人机协同轨迹与采样效率图）：** 左图展示 OSSE 盲区上叠加的 Okubo-Weiss 场与 Agent 规划出的滑翔机采样航迹；右图展示随迭代轮次/采样预算增加，4 种策略的 RMSE 与 $\lambda_x$ 演进对比曲线，并标注人类介入物理修正的关键节点。
5. 5.**代码与日志仓库：** 含 `data_prep/`、`models/pg_ff_inr.py`、`verifier.py`、`agent_loop/`、`logs/human_agent_trace.jsonl` 及一键复现脚本。

## 五、 核心参考材料与精准链接（References & Resources）

### 5.1 深度学习与隐式神经表征（理论基石）

- **傅里叶特征与 NTK 频谱偏置奠基论文：** Tancik, M., Srinivasan, P., Mildenhall, B., et al. (2020). *Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains*. NeurIPS 2020.链接：`[https://arxiv.org/abs/2006.10739](https://arxiv.org/abs/2006.10739)`
- **周期激活隐式神经表征（核心对照基线 SIREN）：** Sitzmann, V., Martel, J., Bergman, A., Lindell, D., & Wetzstein, G. (2020). *Implicit Neural Representations with Periodic Activation Functions*. NeurIPS 2020.链接：`[https://arxiv.org/abs/2006.09661](https://arxiv.org/abs/2006.09661)`
- **神经网络频谱偏置理论分析：** Rahaman, N., Baratin, A., Arpit, D., et al. (2019). *On the Spectral Bias of Neural Networks*. ICML 2019.链接：`[https://arxiv.org/abs/1806.08734](https://arxiv.org/abs/1806.08734)`

### 5.2 物理海洋学与罗斯贝变形半径权威数据

- **全球第一斜压罗斯贝变形半径经典图集（Chelton et al., 1998）：** Chelton, D. B., deSzoeke, R. A., Schlax, M. G., El Naggar, K., & Siwertz, N. (1998). *Geographical Variability of the First Baroclinic Rossby Radius of Deformation*. Journal of Physical Oceanography, 28(3), 433–460.官方数据下载页：`[https://ceoas.oregonstate.edu/rossby_radius](https://ceoas.oregonstate.edu/rossby_radius)`NetCDF 复现版（Eric Oliver）：`[https://ecjoliver.weebly.com/rossby-radius.html](https://ecjoliver.weebly.com/rossby-radius.html)`
- **考虑海底地形的表面模态变形半径数据集（LaCasce & Groeskamp, 2020）：** LaCasce, J. H., & Groeskamp, S. (2020). *Baroclinic Modes over Rough Bathymetry and the Surface Deformation Radius*. Journal of Physical Oceanography, 50(10), 2835–2847.Figshare 公开数据集（`WOA18_Ld.mat`）：`[https://doi.org/10.6084/m9.figshare.14336759](https://doi.org/10.6084/m9.figshare.14336759)`
- **准地转湍流与海洋动力学理论教材：** Vallis, G. K. (2017). *Atmospheric and Oceanic Fluid Dynamics* (2nd Ed., Cambridge University Press) —— 重点精读第 9 章（准地转湍流与逆级串）及斜压不稳定尺度推导章节。

### 5.3 海洋仿真引擎、再分析数据与顶会标准评测基准

- **准地转模拟引擎** `pyqg`**（Phase 1 理想实验室）：**GitHub 仓库：`[https://github.com/pyqg/pyqg](https://github.com/pyqg/pyqg)`官方文档：`[https://pyqg.readthedocs.io/](https://pyqg.readthedocs.io/)`
- **CMEMS 全球海洋再分析产品 GLORYS12V1（Phase 2 跨纬度主力数据）：**官方数据门户：`[https://data.marine.copernicus.eu/](https://data.marine.copernicus.eu/)`（检索产品 ID：`GLOBAL_MULTIYEAR_PHY_001_030`）官方 Python 精准切片工具 `copernicusmarine`：`[https://github.com/mercator-ocean/copernicus-marine-toolbox](https://github.com/mercator-ocean/copernicus-marine-toolbox)`
- **Ocean Data Challenges 海洋高度计重构开源评测基准（Phase 3 对标平台）：**GitHub 官方组织：`[https://github.com/ocean-data-challenges](https://github.com/ocean-data-challenges)`（重点拉取 `2020a_SSH_mapping_NATL60`、`2023_SSH_mapping_train_eNATL60_test_NATL60-` 与真实 SWOT 基准 `2024_DC_SSH_mapping_SWOT_OSE`）
- **海洋深度数据同化与 SSH 重构代表实验室（4DVarNet / 神经插值对标语境）：**IMT Atlantique Oceanix 课题组代码库：`[https://github.com/CIA-Oceanix](https://github.com/CIA-Oceanix)`（参考 Fablet et al., 2021, *Learning Variational Data Assimilation Models and Solvers*, JAMES 及课题组关于 INR/4DVarNet 重构海表高度的系列开源实现）

### 5.4 研究品味（Research Taste）与科学发现智能体参考

- **验证器驱动的 LLM 科学发现闭环范式（FunSearch）：** Romera-Paredes, B., Barekatain, M., Novikov, A., et al. (2024). *Mathematical discoveries from program search with large language models*. Nature, 625, 468–475.DOI 链接：`[https://doi.org/10.1038/s41586-023-06924-6](https://doi.org/10.1038/s41586-023-06924-6)`
- **极简消融与直击核心表征的写作标杆（Kaiming He 代表作）：***Identity Mappings in Deep Residual Networks*：`[https://arxiv.org/abs/1603.05027](https://arxiv.org/abs/1603.05027)`*Masked Autoencoders Are Scalable Vision Learners*：`[https://arxiv.org/abs/2111.06377](https://arxiv.org/abs/2111.06377)`（重点学习其“先抛出反直觉简单设计，再用极其干净的逐项消融表格证伪复杂假设”的论证节奏）

---

*Exported from [Voyager](https://github.com/voyager-crew/voyager)*  
*Generated on December 22, 2026 at 09:06 PM*
# DSpark：结合半自回归生成的置信度调度投机解码

**DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation**

**作者：** Xin Cheng¹²\*, Xingkai Yu²\*, Chenze Shao²\*, Jiashi Li²\*, Yunfan Xiong²\*, Yi Qian², Jiaqi Zhu², Shirong Ma², Xiaokang Zhang², Jiasheng Ye², Qinyu Chen², Chengqi Deng², Jiping Yu², Damai Dai², Zhengyan Zhang², Yixuan Wei², Yixuan Tan², Wenkai Yang², Runxin Xu², Yu Wu², Zhean Xu², Xuanyu Wang², Muyang Chen², Rui Tian², Xiao Bi², Zhewen Hao², Shaoyuan Chen², Huanqi Cao², Wentao Zhang², Anyi Xu², Huishuai Zhang¹, Dongyan Zhao¹, Wenfeng Liang²

**单位：** ¹北京大学（Peking University）　²DeepSeek-AI　（\* 表示同等贡献）

> **译者说明：** 本文为论文《DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation》的完整中文译本，供学习交流之用。原文图表以原图嵌入、Table 1 重排为表格、公式以 LaTeX 重排、参考文献保留原文（英文）。技术术语在首次出现时中英并列。如与原文有出入，以原文为准。配套的图文解读见 [DSpark 论文精读](index.html)，端侧迁移分析见 [DSpark → LiteRT-LM](litert.html)。

---

## 摘要

投机解码（speculative decoding）通过将草稿生成（draft generation）与目标验证（target verification）解耦来加速大语言模型（LLM）推理。虽然近期的并行草稿器（parallel drafter）能在单次前向传播中高效地提出很长的 token 序列，但由于缺乏 token 间依赖（inter-token dependency），它们会遭遇接受率的快速衰减（rapid acceptance decay）。此外，不加区分地验证这些被拉长的块，会把关键的批处理容量（batch capacity）浪费在具有高拒绝风险的 token 上，从而在高并发服务系统中严重拖累吞吐。

我们提出 **DSpark**，一个把高吞吐并行生成与自适应、负载感知（load-aware）验证统一起来的投机解码框架。为保持草稿质量，DSpark 采用一种**半自回归（semi-autoregressive）架构**——将一个并行主干（parallel backbone）与一个轻量的顺序模块（lightweight sequential module）耦合起来——以引入块内依赖建模（intra-block dependency modeling）并缓解后缀衰减（suffix decay）。为优化系统效率，DSpark 采用**置信度调度验证（confidence-scheduled verification）**，基于估计的前缀存活概率（prefix survival probability）和引擎特定的吞吐画像（throughput profile），为每个请求动态裁剪验证长度。

在覆盖多个领域的离线基准上，DSpark 相对最先进的自回归和并行草稿器，显著提升了接受长度（accepted length）。当部署到 **DeepSeek-V4** 服务系统、承接真实用户流量时，DSpark 成功缓解了验证浪费。与既有的生产基线（MTP-1）相比，DSpark 在匹配吞吐水平下把每用户生成速度加快了 **60%–85%**。更重要的是，通过防止严格交互性约束下的严重吞吐退化，它解锁了此前无法达到的性能档位，把我们服务系统的帕累托前沿（Pareto frontier）向外推移。为促进社区进展，我们开源了 DSpark 检查点（checkpoint），以及 **DeepSpec**——一个算法驱动的投机解码训练代码库。

---

## 1. 引言

大语言模型以自回归（autoregressively）方式生成文本：每个新 token 都需要一次以全部前文为条件的完整前向传播，使推理延迟正比于输出长度。由此带来的低 GPU 利用率和高用户感知等待时间，构成了生产级 LLM 服务的主要瓶颈，尤其是在实时对话助手、多轮智能体（agentic）工作流等对延迟敏感的场景中。投机解码（Chen et al., 2023；Leviathan et al., 2023）提供了一个有原则的解决方案：一个轻量的草稿模型提出一块候选 token，全尺寸的目标模型通过拒绝采样（rejection sampling）在单次前向中验证整块，接受与目标分布一致的最长前缀，并追加一个奖励 token（bonus token）。因为验证是并行的，且接受规则严格保持目标分布，投机解码在不损失任何质量的前提下加速生成。

草稿模型的设计支配着草稿延迟与接受率之间的权衡。早期的草稿器是自回归的（Cheng et al., 2024；Li et al., 2024b），每个位置都以先前采样的 token 为条件。然而它们的草稿延迟随块大小线性增长，这迫使这些方法使用短块和浅层架构。为打破这一顺序瓶颈，并行草稿器（Cai et al., 2024；Chen et al., 2026；Liu et al., 2026a）成为有吸引力的替代方案：所有草稿位置在单次前向中一并产生，使草稿延迟几乎与块大小无关。这一结构性优势理论上允许并行草稿器高效地生成明显更长的草稿块。

然而，充分释放大型并行草稿块的潜力会引入两个关键瓶颈——一个在生成质量，另一个在系统效率。**其一**，由于并行草稿器独立地预测每个位置，它们无法建模块内的 token 间依赖。这种独立性会导致多模态碰撞（multi-modal collision）以及在靠后位置的快速接受率衰减（Gu et al., 2018；Huang et al., 2022b）。**其二**，确定最优验证长度仍是一个挑战。虽然并行生成很容易产生长草稿块，但不加区分地验证所有被提出的 token 会拖累系统吞吐，在高并发工作负载下尤其如此（Hu et al., 2026；Liu et al., 2024c）。理想的验证长度沿两个维度变化。在数据侧，像代码这样结构化的请求，天然比开放式聊天维持更高的接受率（Abramovich et al., 2026；Xia et al., 2024）。在系统侧，轻负载下多验证一些 token 几乎是免费的；然而在重负载下，验证高拒绝风险的 token 会占用本可服务其他活跃请求的关键批处理容量（Liu et al., 2024b；Wu et al., 2025）。

为解决这些瓶颈，我们提出 DSpark，一个把高吞吐并行生成与自适应、负载感知验证统一起来的投机解码框架。DSpark 的核心是通过两个互补的机制来化解草稿生成与验证中固有的权衡。

- **其一**，为克服 token 间依赖的缺失，DSpark 采用**半自回归架构**。它让计算上昂贵的草稿主干保持完全并行，仅追加一个轻量的串行输出头（serial output head）来注入局部转移信息（local transition information）。这一设计既保留了并行模型的草稿速度，又显著缓解了后缀衰减。
- **其二**，为解决系统层面的瓶颈，DSpark 采用**置信度调度验证**。通过将一个估计逐位置前缀存活概率的**置信度头（confidence head）**与一个**硬件感知调度器（hardware-aware scheduler）**耦合起来，DSpark 为每个请求动态裁剪验证长度。该调度器利用实时的引擎吞吐画像，仅把目标验证预算投向具有最高期望回报的 token。

我们在受控的离线基准和生产规模的在线部署上对 DSpark 进行了广泛评估。在覆盖数学推理、代码生成和日常聊天的受控离线基准上，DSpark 始终优于强基线。具体而言，在 Qwen3-4B、8B、14B 目标模型（Yang et al., 2025）上，它相对自回归的 Eagle3（Li et al., 2026b）把宏平均接受长度分别提升了 **30.9%、26.7%、30.0%**，相对并行的 DFlash（Chen et al., 2026）分别提升了 **16.3%、18.4%、18.3%**。除顶层指标外，我们细粒度的逐位置分析揭示了不同草稿器的独特生成特性，实证地展示了 DSpark 如何成功地把并行模型的高首 token 容量与自回归模型的后缀连贯性结合起来。

在离线评估之外，我们把 DSpark 部署到 DeepSeek-V4（DeepSeek-AI, 2026）服务系统中，以评估其在真实用户流量下的表现。与此前的 MTP-1 生产基线（DeepSeek-AI, 2024）相比，DSpark 显著拓宽了系统的运行包络。具体而言，在匹配的聚合吞吐容量下，它始终把每用户生成速度加快 **60%–85%（V4-Flash）**和 **57%–78%（V4-Pro）**。此外，在基线容量严重恶化的严格服务等级协议（SLA）下——例如 Flash 的 120 TPS 和 Pro 的 50 TPS——DSpark 通过缓解验证开销来维持稳健吞吐。通过跨越这一性能悬崖，DSpark 解锁了此前无法达到的严格交互性档位，从而有效地把 LLM 服务的帕累托前沿向外推移。

为促进开源社区的共同进步，我们公开了工件。具体而言，我们发布了针对 DeepSeek-V4-Flash（preview）和 DeepSeek-V4-Pro（preview）模型训练的 DSpark 检查点。此外，我们开源了 **DeepSpec**——一个算法驱动的训练代码库，包含 Eagle3、DFlash 和 DSpark。这些工件旨在支持关于高效 LLM 服务的进一步研究。

---

## 2. 背景

### 2.1 投机解码

自回归语言模型每次前向传播生成一个 token，使推理延迟正比于输出长度。投机解码（Chen et al., 2023；Ge et al., 2022；Leviathan et al., 2023）用一个轻量的草稿模型 $M_d$ 来加速目标模型 $M_t$ 的推理。在每个解码周期，草稿模型提出 $\gamma$ 个候选 token $x_1, \dots, x_\gamma$。目标模型在单次前向中验证所有候选，接受与自身分布一致的最长前缀。

具体而言，在每个草稿位置 $k$，目标模型计算自身分布 $p^t_k$，并将其与草稿分布 $p^d_k$ 比较。token $x_k$ 以概率 $\min\left(1, p^t_k(x_k)/p^d_k(x_k)\right)$ 被接受。验证从左到右进行：在位置 $k$ 的首次拒绝会丢弃其后所有 token $x_{k+1}, \dots, x_\gamma$，无论它们质量如何。

设 $\tau$ 为每周期接受的 token 数，$T_{\text{draft}}$ 与 $T_{\text{verify}}$ 分别为草稿与验证两趟的墙钟时间（wall-clock time）。每生成 token 的平均延迟为：

$$L = \frac{T_{\text{draft}} + T_{\text{verify}}}{\tau}. \tag{1}$$

因此，提升加速比归结为三个杠杆：降低 $T_{\text{draft}}$（草稿更快）、提高 $\tau$（草稿更好），或降低有效的 $T_{\text{verify}}$（验证更聪明）。

### 2.2 草稿器架构

草稿模型的设计决定了 $T_{\text{draft}}$ 与 $\tau$ 如何权衡。现有方法分为两类。

**自回归草稿器（Autoregressive drafters）。** 自回归草稿器顺序地生成草稿 token，每个位置以先前采样的 token 为条件（DeepSeek-AI, 2024；Li et al., 2024b,c, 2026b；Zhang et al., 2025）。这种显式依赖给予了强大的建模能力，但草稿成本随块大小线性增长：$T_{\text{draft}} \propto \gamma$，这迫使自回归草稿器使用较小的 $\gamma$ 和浅层架构以保持 $T_{\text{draft}}$ 低。为弥补短块的不足，基于树的验证（tree-based verification，Miao et al., 2024）把候选扩展成一棵树，并通过树注意力（tree attention）验证多条路径，但大量的验证 token 会降低整体服务吞吐。

**并行草稿器（Parallel drafters）。** 并行草稿器在单次前向中产生全部 $\gamma$ 个草稿 token，使 $T_{\text{draft}}$ 几乎与块大小无关（Cai et al., 2024；Chen et al., 2026；Li et al., 2025a；Liu et al., 2026a；Sandler et al., 2026）。这允许在不成比例增加延迟的情况下使用明显更大的块（例如 $\gamma=16$）。

其中，**DFlash**（Chen et al., 2026）是最先进的并行草稿器，它把草稿模型条件化于从目标模型抽取的丰富上下文特征（KV 注入，KV injection）。在预填充（prefill）期间，一组目标层 $\{l_1, \dots, l_m\}$ 的隐状态被拼接并投影到草稿隐空间：

$$H_{\text{ctx}} = \text{RMSNorm}\left(W_c[H^{(l_1)}; \dots; H^{(l_m)}]\right), \tag{2}$$

其中 $W_c \in \mathbb{R}^{d \times md}$ 是一个共享投影。这些上下文特征通过沿键（key）和值（value）的序列维度与草稿块表示拼接，被注入到每一个草稿层：

$$K_i = [W^K_i H_{\text{ctx}};\, W^K_i H_d], \quad V_i = [W^V_i H_{\text{ctx}};\, W^V_i H_d]. \tag{3}$$

块内所有位置双向地相互注意，并注意到被注入的目标上下文。草稿模型共享目标模型的嵌入层（embedding layer）和语言模型头（language modeling head，两者均冻结）。它以一个锚点 token（anchor token）的嵌入作为输入，后接 $\gamma$ 个掩码 token（mask token）嵌入，并在单次前向中为所有掩码位置产生 logits。由于草稿无论块大小都只需一次前向，DFlash 在相同延迟预算下可以负担比自回归草稿器更深的架构和更大的块。

> **注¹：** 本文中「锚点 token（anchor token）」与「奖励 token（bonus token）」可互换使用，指目标模型在上一解码轮中生成的最后一个 token。

---

## 3. 架构

DSpark 的总览见图 1。回顾式 (1)，投机解码的每 token 延迟为 $L = (T_{\text{draft}} + T_{\text{verify}})/\tau$。自回归草稿器取得高 $\tau$，但要付出 $T_{\text{draft}} \propto \gamma$ 的代价；并行草稿器把 $T_{\text{draft}}$ 压缩为单趟，却因每个位置被独立预测而牺牲了 $\tau$。与此同时，固定长度验证会把 $T_{\text{verify}}$ 浪费在几乎注定被拒的低置信后缀 token 上。DSpark 用两个互补的组件来应对这些局限：

- **半自回归生成（3.1 节）。** 一个并行主干处理草稿计算的大头，使 $T_{\text{draft}}$ 几乎与 $\gamma$ 无关。随后一个轻量的顺序块（sequential block）在草稿 token 间注入依赖，以极小的额外延迟提升 $\tau$。
- **置信度调度验证（3.2 节）。** 一个置信度头估计逐位置的接受概率，一个硬件感知调度器利用这些估计来剪除低置信后缀 token，削减不必要的验证计算。

![图 1：DSpark 架构与解码周期。给定提示 token ABC，目标模型执行一步以生成下一个 token D，它作为草稿阶段的锚点。以 D 为输入，DSpark 使用一个重型并行主干和一个轻量顺序头来生成草稿 token EFGH 及其对应的置信度分数 c₁–c₄。硬件感知前缀调度器随后评估这些分数，保留前缀 EFG 并丢弃低置信 token H。最后，目标模型并行验证被调度的前缀。如图所示，E 和 F 被接受，而 G 被拒绝，于是模型生成一个修正 token G* 来完成本轮。](assets/figures/fig1.png)

**图 1 |** DSpark 架构与解码周期。给定提示 token `ABC`，目标模型执行一步生成下一个 token `D`（草稿阶段的锚点）；以 `D` 为输入，DSpark 用重型并行主干 + 轻量顺序头生成草稿 `EFGH` 及置信度 `c₁–c₄`；硬件感知前缀调度器保留前缀 `EFG`、丢弃低置信 `H`；目标模型并行验证被调度前缀，`E`、`F` 接受而 `G` 拒绝，于是生成修正 token `G*` 完成本轮。

两个组件结合，让 DSpark **草稿更好**、**验证更聪明**。下面分别详述。

### 3.1 半自回归生成

并行草稿器在单次前向中产生全部 $\gamma$ 个草稿 logits，因此每个预测无法条件化于块内其他位置采样出的 token。当上下文允许多种合理续写时（例如 "of course" 与 "no problem"），并行草稿器可能产生诸如 "of problem" 或 "no course" 这样不连贯的组合，因为每个位置对所有可能的前驱做边缘化（marginalize），而非条件化于实际采样出的那一个（Gu et al., 2018；Huang et al., 2022a）。于是接受率沿块快速衰减，同时浪费草稿与验证计算。因此我们采用一种半自回归结构，把草稿生成拆成两个阶段：

**并行阶段（Parallel stage）。** 一个并行主干（在我们的实例化中即 DFlash，Chen et al., 2026）对整块做单次前向，产生隐状态 $h_1, \dots, h_\gamma$ 和基础 logits $U_1, \dots, U_\gamma$。我们只对原始 DFlash 主干做一处小改动：不再喂入一个锚点 token 加 $\gamma$ 个掩码 token 并只预测掩码位置，而是把锚点本身当作第一个预测位置，于是 $\gamma$ 个输入 token（锚点 + $\gamma-1$ 个掩码）产出 $\gamma$ 个草稿 logits。这在维持相近草稿质量的同时减少了草稿计算。

**顺序阶段（Sequential stage）。** 顺序阶段用一个前缀依赖的转移偏置（transition bias）$B_k(x_0, x_{\lt k}, x_k)$ 来补充基础 logits，允许每个草稿位置条件化于块内先前采样的 token。顺序阶段并非定义一个全局归一化的能量模型（energy model），而是通过一种自回归因子分解诱导出一个因果块分布（causal block distribution）：

$$P(X \mid x_0) = \prod_{k=1}^{\gamma} p_k(x_k \mid x_0, x_{\lt k}),$$

$$p_k(v \mid x_0, x_{\lt k}) = \frac{\exp\!\left(U_k(v) + B_k(x_0, x_{\lt k}, v)\right)}{\sum_{u \in \mathcal{V}} \exp\!\left(U_k(u) + B_k(x_0, x_{\lt k}, u)\right)}. \tag{4}$$

这里 $x_0$ 表示上一验证周期的锚点 token，$U_k$ 是并行主干在位置 $k$ 产生的基础 logit 向量，$\mathcal{V}$ 是词表。在推理时，顺序块按 $p_k(\cdot \mid x_0, x_{\lt k})$ 从左到右采样。由于此采样过程本质上是顺序的，该块必须在计算上很轻量（$T_{\text{sequential}} \ll T_{\text{parallel}}$），使总体草稿延迟仍由并行阶段主导。我们在下面描述顺序块的两种实例化。

- **马尔可夫头（Markov head）。** 最简单的实例化把 $B_k$ 限制为只依赖紧邻的前一个 token，将其退化为一阶转移 $B(x_{k-1}, x_k)$。原则上这是一个完整的 $V \times V$ 矩阵 $B$；我们用一个低秩分解（low-rank factorization）$B = W_1 W_2$ 来近似它，其中 $W_1 \in \mathbb{R}^{V \times r}$，$W_2 \in \mathbb{R}^{r \times V}$。给定前一个 token $x_{k-1}$，位置 $k$ 的转移偏置为：

$$B(x_{k-1}, \cdot) = W_1[x_{k-1}]\, W_2 \in \mathbb{R}^{V}, \tag{5}$$

其中 $W_1$ 充当一个嵌入查找表，$W_2$ 充当一个 logit 投影。低秩分解（默认 $r=256$）使存储与每步计算都很小，即使对大词表，顺序循环也很高效。回到前面的例子：一旦位置 1 采样出 "of"，马尔可夫头就在位置 2 抬高 "course"、抑制 "problem"，从而缓解跨模式碰撞。

- **RNN 头（RNN head）。** 马尔可夫头在一步之外是无记忆的——位置 $k$ 无法访问 $x_{k-1}$ 之前的 token。RNN 头通过维护一个递归状态 $s_k$ 来放松这一点，该状态累积块内的完整前缀历史。每一步，模块把当前状态 $s_{k-1} \in \mathbb{R}^r$、前一个 token 的嵌入 $W_1[x_{k-1}] \in \mathbb{R}^r$ 和主干隐状态 $h_k \in \mathbb{R}^d$ 拼接成输入向量 $z_k = [s_{k-1}; W_1[x_{k-1}]; h_k] \in \mathbb{R}^{2r+d}$，然后施加一次门控更新（gated update）：

$$s_k = \sigma(W_g z_k) \odot s_{k-1} + \left(1 - \sigma(W_g z_k)\right) \odot \tanh(W_c z_k),$$

$$B_k(x_{\lt k}, \cdot) = W_2^\top \tanh(W_o z_k), \tag{6}$$

其中 $W_g, W_c, W_o \in \mathbb{R}^{(2r+d) \times r}$ 由单个线性投影联合参数化，并拆分为门（gate）、候选（candidate）、输出（output）三部分。状态 $s_0$ 初始化为零。

### 3.2 置信度调度验证

半自回归架构使 DSpark 能高效地生成大草稿块。然而，产生更多草稿 token 并不自动转化为更高的端到端加速。不加区分地验证整个草稿块，实际上会拖累整体系统吞吐，在高并发场景下尤甚（Hu et al., 2026；Liu et al., 2024c）。

这一性能瓶颈源于两个相互作用的因素。**其一**，在数据侧，草稿接受率天生随领域变化：像代码这样结构化的文本天然产生高接受率，而开放式聊天的接受率则明显更低（Abramovich et al., 2026；Xia et al., 2024）。**其二**，在系统侧，验证一个额外 token 的实际成本严格取决于引擎负载。在轻负载下，即便被拒，一次额外验证也几乎没有惩罚。然而在高并发部署下，每一次不必要的验证都占用了本可服务其他活跃请求的目标模型批处理容量（Liu et al., 2024b；Wu et al., 2025）。

因此，充分释放大草稿块的潜力，需要一个统一的机制，把目标模型计算仅路由到具有正期望回报的 token 上。DSpark 通过将一个预测前缀存活概率的**置信度头（3.2.1 节）**与一个基于当前系统负载动态确定最优验证长度的**硬件感知前缀调度器（3.2.2 节）**耦合起来，实现这一点。

#### 3.2.1 置信度头

受 Huang et al. (2024) 和 Wang et al. (2026) 启发，置信度头为每个草稿位置 $k$ 输出一个标量估计 $c_k \in (0, 1)$。关键在于，$c_k$ 建模的是**条件概率**：在块内所有前置 token 都已被接受的前提下，位置 $k$ 的草稿 token 通过目标验证存活的概率。其架构是一个轻量线性投影后接一个 sigmoid 函数：

$$c_k = \sigma\!\left(w^\top [h_k;\, W_1[x_{k-1}]]\right), \tag{7}$$

其中 $h_k$ 是主干的隐状态，$W_1[x_{k-1}]$ 是来自前一草稿 token 的马尔可夫嵌入（Markov Embedding）。我们用逐步的解析接受率（analytical acceptance rate）$c^*_k$ 来监督 $c_k$。该速率由草稿分布 $p^d_k$ 与目标分布 $p^t_k$ 之间的总变差距离（total variation distance）决定：

$$c^*_k = 1 - \frac{1}{2}\left\|p^d_k - p^t_k\right\|_1. \tag{8}$$

**后验校准（Post-hoc Calibration）。** 与基于阈值的验证启发式（Huang et al., 2024；Li et al., 2024b；Zhang et al., 2026b）不同——它们只要求置信度分数能正确地对草稿 token 质量排序——我们的硬件感知调度方法（详见 3.2.2 节）精确地需要累积接受概率的**绝对幅值（absolute magnitude）**，以计算期望接受长度 $\tau$。由于神经置信度估计常常过度自信（overconfident）（Guo et al., 2017；Ovadia et al., 2019），直接使用原始置信度分数会扭曲吞吐估计，导致次优调度。

为解决这一点，我们引入**序列温度缩放（Sequential Temperature Scaling，STS）**。由于每个 $c_i$ 建模的是条件概率，链式法则要求一个草稿前缀被接受的联合概率因子分解为累积乘积 $\prod_{i \le k} c_i$。利用一个留出验证集（held-out validation set），STS 从左到右逐位置地校准这一联合概率。具体而言，在每个位置 $k \in \{1, \dots, \gamma\}$，我们做一次简单的一维网格搜索（1D grid search），寻找使累积乘积的期望校准误差（Expected Calibration Error，ECE；Naeini et al., 2015）最小的最优温度标量，同时固定所有前置位置已校准的分数。关键在于，温度缩放是一种保序变换（order-preserving transformation）：它把预测概率校正到与经验接受率相符，而不打乱置信度头学到的相对草稿 token 排序。

#### 3.2.2 硬件感知前缀调度器

> **算法 1：硬件感知前缀调度器（Hardware-Aware Prefix Scheduler）**

```text
输入：活跃请求 r ∈ {1,…,R}；每请求的置信度序列 c_{r,1},…,c_{r,γ}；已画像的步速曲线 SPS(B)
输出：所选的每请求前缀长度 ℓ*_1,…,ℓ*_R

1:  for r = 1 to R do
2:      计算前缀存活概率：a_{r,j} ← ∏_{i≤j} c_{r,i}，  j = 1,…,γ
3:  end for
4:  构造候选空间 E ← {(r, j) | a_{r,j} > 0}，并按 a_{r,j} 降序排序
5:  初始化状态：ℓ_r ← 0（对所有 r）；批大小 B ← R；期望接受 τ* ← R
6:  初始化跟踪：Θ_best ← R · SPS(R)；所选长度 ℓ*_r ← 0（对所有 r）
7:  for 按排序顺序的每个 (r, j) ∈ E do
8:      ℓ_r ← j；  B ← B + 1；  τ* ← τ* + a_{r,j}
9:      当前吞吐 Θ ← τ* · SPS(B)
10:     if Θ > Θ_best then
11:         Θ_best ← Θ；更新所选长度 ℓ*_r ← ℓ_r
12:     else
13:         break
14:     end if
15: end for
16: return 达到 Θ_best 的 (ℓ*_1,…,ℓ*_R)
```

此前的方法（Huang et al., 2024；Li et al., 2024b）通常对置信度分数施加一个静态阈值来确定验证长度。虽然在孤立、单请求的假设下有效，但在高并发生产系统中静态阈值可能次优——因为验证某个草稿 token 的效用在很大程度上取决于当前系统负载。

为解决这一点，我们把验证长度选择表述为一个全局吞吐最大化问题（算法 1）。考虑一批 $R$ 个活跃请求。对请求 $r$，令 $c_{r,1}, \dots, c_{r,\gamma}$ 为逐位置的置信度估计，$\ell_r \in \{0, \dots, \gamma\}$ 为被调度的验证长度。由于投机解码只把草稿 token 作为连续前缀动态接受，位置 $j$ 处 token 的存活概率是累积乘积 $a_{r,j} = \prod_{i \le j} c_{r,i}$。

在单个验证步中，送往目标模型的总批大小（以 token 计）为 $B = \sum_{r=1}^{R}(1 + \ell_r)$，而期望成功接受的 token 数为 $\tau = \sum_{r=1}^{R}\left(1 + \sum_{j=1}^{\ell_r} a_{r,j}\right)$。令 $\text{SPS}(B)$ 表示引擎在给定前向批大小 $B$ 下的吞吐，以「步/秒（steps per second）」计。关键在于，这条容量曲线在引擎初始化时画像一次，并作为一张轻量的成本表（cost table）存储。我们的调度器随后旨在通过动态选择验证长度 $\ell_1, \dots, \ell_R$ 来最大化期望的系统级 token 吞吐 $\Theta = \tau \cdot \text{SPS}(B)$。

尽管求 $\Theta$ 的全局最大值看似是组合搜索，目标的结构允许一个高效的贪心解。由于 $a_{r,j}$ 关于 $j$ 单调非增（即 $a_{r,j} \le a_{r,j-1}$），把请求 $r$ 的验证长度从 $j-1$ 延伸到 $j$ 在期望接受 token 上的边际增益恰好是 $a_{r,j}$。这一单调性确保按 $a_{r,j}$ 对候选 token 做全局排序时，自然地尊重块内前缀依赖。因此，若总验证批大小 $B$ 固定，最优分配 $\{\ell_r\}$ 将由从全体 $\{a_{r,j}\}$ 的全局池中贪心地选取存活概率最高的草稿 token 来确定。

基于这一洞察，优化可以沿此贪心接纳路径来评估。我们首先按存活概率降序对所有有效前缀扩展做全局排序。为动态确定最优目标批大小 $B$，我们从这个排序好的池中增量地接纳 token，并通过对预先画像的成本表做一次 $O(1)$ 查表来更新期望吞吐 $\Theta$。

无损投机解码严格要求**非预期性（non-anticipating property）**：接纳决策不得依赖于未来的候选 token（Chen et al., 2023；Leviathan et al., 2023）。由于我们的置信度头依赖于先前采样 token 的马尔可夫特征，计算下一个存活概率 $a_{r,k+1}$ 明确需要已实例化的候选 $x_{r,k}$。因此，一次回溯式的全局搜索会无意中把 $x_{r,k}$ 泄漏进第 $k$ 步的接纳决策，引入选择偏差（我们在附录 A 中给出一个具体反例来展示这一理论违背）。

为强制严格因果性，调度器（算法 1）采用一种**早停（early-stopping）机制**。通过在吞吐下降（$\Theta \le \Theta_{\text{best}}$）时立即中断贪心搜索，截断决策仅依赖于处理到该步为止的前缀。这把接纳事件与未来 token 隔离，确保精确恢复目标分布。注意，仅当目标 $\Theta$ 为单峰（unimodal）时，这种逐步早停才产生全局最大吞吐——这隐含地假设了一条平滑衰减的硬件容量曲线。我们在 5.2 节讨论现实中非平滑 SPS 特性与异步系统流水线所需的工程适配。

### 3.3 训练

训练时，我们从每个目标序列随机采样多个锚点位置，构成 $\gamma$-token 块作为训练数据。目标模型在整个训练过程中冻结；草稿模型共享其嵌入层和语言模型头并保持它们冻结，只更新主干草稿器、顺序块和置信度头。

训练目标由三项组成：交叉熵损失 $\mathcal{L}_{\text{ce}}$、分布匹配损失 $\mathcal{L}_{\text{tv}}$、置信度损失 $\mathcal{L}_{\text{conf}}$。三者都按位置权重 $w_k = \exp(-(k-1)/\gamma)$ 加权（Chen et al., 2026），该权重强调块内更靠前的位置——在基于前缀的验证下，它们对期望接受长度贡献更大。交叉熵损失 $\mathcal{L}_{\text{ce}}$ 训练草稿器预测正确的下一个 token：

$$\mathcal{L}_{\text{ce}} = -\sum_{k=1}^{\gamma} w_k \log p^d_k(x^*_k), \tag{9}$$

其中 $x^*_k$ 是真实 token，$p^d_k$ 是草稿分布。分布匹配损失 $\mathcal{L}_{\text{tv}}$ 惩罚草稿与目标分布之间的总变差距离：

$$\mathcal{L}_{\text{tv}} = \sum_{k=1}^{\gamma} w_k \left\|p^d_k - p^t_k\right\|_1. \tag{10}$$

由于总变差距离是接受率的直接代理——逐步接受概率等于 $1 - \frac{1}{2}\|p^d - p^t\|_1$（Leviathan et al., 2023）——最小化 $\mathcal{L}_{\text{tv}}$ 直接最大化期望接受率。置信度损失 $\mathcal{L}_{\text{conf}}$ 是一个二元交叉熵，训练置信度头去预测式 (8) 中的软接受标签 $c^*_k$：

$$\mathcal{L}_{\text{conf}} = -\sum_{k=1}^{\gamma} w_k \left[c^*_k \log c_k + (1 - c^*_k)\log(1 - c_k)\right]. \tag{11}$$

总体目标是三项的加权组合（默认权重 $\alpha_{\text{ce}} = 0.1$，$\alpha_{\text{tv}} = 0.9$，$\alpha_{\text{conf}} = 1.0$）：

$$\mathcal{L} = \alpha_{\text{ce}} \mathcal{L}_{\text{ce}} + \alpha_{\text{tv}} \mathcal{L}_{\text{tv}} + \alpha_{\text{conf}} \mathcal{L}_{\text{conf}}. \tag{12}$$

---

## 4. 实验

在本节中，我们用离线基准验证 DSpark 的草稿质量，并在 5 节报告置信度调度器在在线生产流量下的有效性。实验设置见 4.1 节，主结果见 4.2 节，附加分析见 4.3 节。

### 4.1 实验设置

**目标模型与草稿模型。** 我们在四个跨越不同规模和模型家族的目标模型上评估 DSpark：Qwen3-{4B, 8B, 14B}（Yang et al., 2025）和 Gemma4-12B（Google DeepMind, 2026）。在草稿模型方面，我们把 DSpark 与两个有代表性的草稿器比较：DFlash（Chen et al., 2026），一个最先进的并行草稿器；以及 Eagle3（Li et al., 2026b），一个基于「训练时测试」（Training-Time Test，TTT）的自回归草稿器。为公平比较，我们在相同的训练框架和相同的数据上重新训练所有草稿器。我们把 Eagle3 的 TTT 视界（horizon，7）与 DFlash、DSpark 使用的块大小（7）对齐，并对所有草稿器使用相同的目标模型特征层。草稿模型层数方面，Eagle3 设为 1，DSpark 与 DFlash 设为 5（Chen et al., 2026）。除非另有说明，DSpark 指马尔可夫头变体；RNN 头变体在 4.3.2 节研究。

**训练数据。** 我们使用 Open-PerfectBlend²，它是 PerfectBlend（Xu et al., 2024）的一个开源版本，包含 130 万个样本。它是一个通用指令数据集，含聊天（17.6%）、数学（39.4%）、代码（38.9%）和指令遵循数据（4.1%）。我们只使用 Open-PerfectBlend 中的提示；响应由每个目标模型用推荐的采样参数重新生成。每个草稿器训练 10 个 epoch 以确保充分收敛。数据生成与评估都采用非思考（non-thinking）模式。

**评估协议。** 我们在三个领域上评估不同算法的性能：

1. **数学推理**，包括 GSM8K（Cobbe et al., 2021）、MATH500（Lightman et al., 2024）和 AIME25（Zhang and Math-AI, 2025）。
2. **代码生成**，包括 MBPP（Austin et al., 2021b）、HumanEval（Chen et al., 2021）和 LiveCodeBench（Jain et al., 2025）。
3. **日常聊天**，包括 MT-Bench（Zheng et al., 2023）、Alpaca（Taori et al., 2023）和 Arena-Hard（Li et al., 2024a, 2025b）。

对所有基准，我们使用标准投机解码（Chen et al., 2023；Leviathan et al., 2023），采样温度设为 1.0。我们报告每解码轮的接受长度 $\tau$³。对所有草稿器，我们使用链式草稿（chain-based drafting）。

> **注²：** 数据集见 huggingface.co/datasets/mlabonne/open-perfectblend。
> **注³：** 为清晰起见，除非另有说明，所有关于接受长度和接受率的报告指标均包含目标生成的奖励 token。

### 4.2 实验结果

为把原始草稿质量与系统层面的调度策略隔离开，我们的离线评估**禁用**置信度调度器，强制所有草稿器提出固定长度的一块 token。以每轮平均接受长度 $\tau$ 衡量的主结果报告于表 1。

**表 1 |** 主投机解码结果。我们报告不同目标模型和领域下每解码轮的接受长度 $\tau$（越高越好）。**加粗**标记最佳结果。

| 目标模型 | 草稿器 | GSM8K | MATH | AIME25 | MBPP | HumanEval | LCB | MT-Bench | Alpaca | Arena-H |
|---|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Qwen3-4B** | Eagle3 | 5.14 | 4.62 | 3.92 | 3.69 | 4.16 | 3.77 | 2.39 | 2.26 | 2.55 |
|  | DFlash | 5.40 | 4.85 | 4.15 | 4.40 | 4.74 | 4.18 | 3.07 | 2.96 | 2.83 |
|  | **DSpark** | **6.11** | **5.70** | **4.89** | **5.13** | **5.38** | **4.86** | **3.64** | **3.54** | **3.29** |
| **Qwen3-8B** | Eagle3 | 5.30 | 4.77 | 3.91 | 3.96 | 4.33 | 4.17 | 2.66 | 2.54 | 2.54 |
|  | DFlash | 5.33 | 4.91 | 4.07 | 4.36 | 4.64 | 4.39 | 3.11 | 2.98 | 2.81 |
|  | **DSpark** | **6.17** | **5.78** | **5.01** | **5.16** | **5.52** | **5.17** | **3.72** | **3.58** | **3.21** |
| **Qwen3-14B** | Eagle3 | 5.24 | 4.60 | 3.71 | 3.81 | 4.14 | 4.01 | 2.62 | 2.47 | 2.48 |
|  | DFlash | 5.41 | 4.84 | 3.98 | 4.44 | 4.59 | 4.33 | 3.10 | 2.94 | 2.72 |
|  | **DSpark** | **6.21** | **5.74** | **4.94** | **5.26** | **5.43** | **5.02** | **3.70** | **3.58** | **3.13** |
| **Gemma4-12B** | Eagle3 | 5.87 | 5.46 | 4.83 | 4.72 | 5.37 | 4.16 | 3.19 | 3.06 | 2.72 |
|  | DFlash | 5.45 | 5.04 | 4.22 | 4.39 | 4.95 | 3.70 | 2.98 | 2.84 | 2.59 |
|  | **DSpark** | **6.05** | **5.78** | **5.12** | **5.11** | **5.64** | **4.51** | **3.49** | **3.35** | **2.92** |

DSpark 在所有被评估的目标模型和基准领域上，都始终优于自回归基线（Eagle3）和并行基线（DFlash）。具体而言，在 Qwen3-4B、8B、14B 模型上，DSpark 相对 Eagle3 把宏平均接受长度分别提升了 30.9%、26.7%、30.0%。同样，相对 DFlash，DSpark 在三个规模上分别取得 16.3%、18.4%、18.3% 的相对提升。关键在于，这一优势跨模型家族地泛化，Gemma4-12B 目标上的一致性能增益即为佐证。

除平均提升外，表 1 还揭示了强烈的领域效应：接受长度在结构化任务上天然更高（例如 Qwen3-4B 上数学为 5.57、代码为 5.12），而在开放式聊天上更低（3.49）。数据可预测性上的这种固有方差意味着，静态验证长度常常把计算浪费在很可能被拒的尾部 token 上。这直接促成了我们的置信度调度验证——它基于期望接受来动态剪除草稿块。

### 4.3 实验分析

#### 4.3.1 为什么并行生成能胜过自回归？

表 1 呈现了一个反直觉的观察：并行草稿器（DFlash）和半自回归草稿器（DSpark）常常产生比完全自回归草稿器（Eagle3）更长的接受长度。这一发现与「逐步自回归产生比并行模型更高质量序列」的标准预期相悖（Israel et al., 2026；Ren et al., 2020；Zheng et al., 2025）。

为分析这一行为，我们超越宏观层面的接受长度来考察性能。使用 Qwen3-4B 目标模型和 4.1 节所述的基准集，我们引入在真实投机解码 rollout 中追踪的**逐位置条件接受率（position-wise conditional acceptance）**。具体而言，对给定草稿位置 $k$，评估的分母只统计目标模型成功验证并接受了从 1 到 $k-1$ 的所有前置草稿 token 的那些实例。该指标随后计算在这些有效实例中位置 $k$ 的 token 也被接受的比例。这一做法确保对位置 $k$ 的评估不被更早的前缀错误惩罚，揭示每个具体步的底层预测质量。图 2 详述了这些测量，展示了不同架构间清晰的行为差异。

![图 2：逐位置条件接受率。我们报告每个草稿位置的经验条件接受率，在每个领域内跨基准平均（Qwen3-4B 目标模型）。不同于标准的前缀存活，该指标通过移除先前拒绝的惩罚来隔离位置 k 的基线预测质量。注意自回归草稿器（Eagle3）保持稳定或呈上升趋势，而并行草稿器（DFlash）遭遇后缀衰减。](assets/figures/fig2.png)

**图 2 |** 逐位置条件接受率（Qwen3-4B 目标，跨领域内基准平均）。自回归草稿器 Eagle3 保持稳定或上升，而并行草稿器 DFlash 遭遇后缀衰减；DSpark 兼得高起点与稳定尾部。

**位置 1 的容量优势。** 在第一个草稿位置，两种架构都仅基于目标上下文预测下一个 token。这里的性能分野严格源于架构容量：像 Eagle3 这样的自回归模型因其 $O(\gamma)$ 延迟被约束为浅层网络，而 $O(1)$ 的并行草稿器可以负担深得多的网络。这一结构鸿沟在位置 1 产生了显著的准确率差距，DFlash 起点明显高于 Eagle3（例如数学上 0.88 vs 0.81，聊天上 0.72 vs 0.53）。由于投机解码作为一个严格的前缀匹配存活过程运作，第一个 token 承载最高杠杆——此处的一次拒绝会立即作废整块。因此，这一初始容量优势不成比例地抬高了最终接受长度，解释了为什么并行草稿器尽管在靠后位置快速衰减，全局上仍胜过自回归草稿器。

**靠后位置独立性的局限。** 考察曲线尾部（位置 2 到 7）暴露了独立并行生成的固有局限。随着更早的 token 锁定某条特定语义路径，后续 token 自然变得更可预测。像 Eagle3 这样的自回归模型有效利用了这种条件确定性，在块中越深处仍维持甚至提升条件接受率（例如聊天上从 0.53 到 0.74）。相反，DFlash 遭遇快速接受率衰减，在代码上从 0.87 降到 0.78、在聊天上从 0.72 降到 0.63。由于每个并行位置对所有可能的先前 token 做边缘化，而非条件化于一个确切采样出的前缀，模型频繁提出不一致的后缀组合——一种被称为多模态碰撞的模式（Gu et al., 2018；Stern et al., 2018）。

**用半自回归缓解后缀衰减。** 上述分析凸显了一个清晰的架构目标：把并行主干在首 token 上的高容量，与自回归模型对后续 token 的依赖建模结合起来。这直接促成了 DSpark 的半自回归设计。如图 2 所示，DSpark 继承了深并行草稿器的高初始接受率（例如数学上起点为 0.93）。与此同时，其轻量顺序头缓解了并行生成典型的快速接受率衰减。通过化解这一权衡，DSpark 在整个草稿块中维持了又高又稳的条件接受率。

#### 4.3.2 一点点自回归，走得很远

基于 4.3.1 节的洞察，我们沿两个维度探索 DSpark 的架构设计空间：草稿器深度（transformer 层数）和提案长度（proposal length，即块大小 $\gamma$）。除非另有说明，本节所有实验都以 Qwen3-4B 为目标模型，并遵循 4.1 节详述的评估协议。

![图 3：草稿器深度的影响。在提案长度固定的情况下，DSpark 的性能随草稿器层数增加而提升。值得注意的是，一个浅层的 2 层 DSpark 就超过了更深的 5 层 DFlash 基线，凸显了顺序建模的参数效率。](assets/figures/fig3.png)

**图 3 |** 草稿器深度的影响。提案长度固定时，DSpark 性能随层数增加而提升；2 层 DSpark 即超过 5 层 DFlash 基线。

![图 4：提案长度与延迟开销的影响。DSpark 在各种块大小下始终优于 DFlash（左三面板）。最右面板表明顺序头在服务时引入的延迟开销极小。](assets/figures/fig4.png)

**图 4 |** 提案长度与延迟开销的影响。DSpark 在各块大小下均优于 DFlash（左三面板）；最右面板显示顺序头引入的延迟开销极小。

**草稿器深度。** 增加 transformer 层数自然扩展草稿模型的预测容量。为隔离这一效应，我们把块大小固定为 7，并把 DSpark 层数从 1 变到 5，与一个 5 层 DFlash 基线比较。图 3 汇总了跨数学、代码、聊天领域的接受长度。如预期，DSpark 的性能随深度单调提升，最陡的边际增益出现在从 1 层到 2 层。值得注意的是，2 层 DSpark 在所有领域上都超过了 5 层 DFlash 基线。这表明通过一个轻量顺序头注入局部自回归，提供了极为有利的准确率–参数权衡，比单纯堆叠更深的并行层取得了更好的序列连贯性。

**提案长度。** 接下来，我们把草稿器深度固定为 5 层，并把草稿长度（提案长度 $\gamma$ 加一个锚点 token）在 $\{4, 8, 12, 16\}$ 上缩放，以评估更长草稿块上的性能。对 DSpark，我们评估默认的马尔可夫头和 RNN 头。图 4 的前三个面板显示 DSpark 在每个提案长度上都始终优于 DFlash。更重要的是，性能差距随 $\gamma$ 增大稳步拉宽。因为纯并行生成（DFlash）遭遇快速接受率衰减（图 2），其边际效用在长块上递减。DSpark 缓解了这一衰减，使其相对 DFlash 的相对增益随之增长。例如在 $\gamma=7$ 时，DSpark 把接受长度在数学上提升 16%、代码上 15%、聊天上 18%；在 $\gamma=15$ 时，这些增益扩大到 30%、26%、22%。此外，RNN 头相对马尔可夫头只提供边际的额外增益，主要在更长的提案长度上。鉴于其更高的实现复杂度和更不利的部署特性，我们把马尔可夫头作为默认。

**延迟开销。** 我们量化 DSpark 中顺序生成循环的开销。图 4 最右面板报告每轮引擎延迟——包含一次目标验证、并行草稿块前向、以及串行采样循环——在批大小 128 下测量。为防止序列长度偏差，报告的延迟取不同上下文长度（$\{512, 1024, 2048, 4096\}$ token）下的算术平均。由于在此批大小下目标模型主导验证计算时间，顺序块的延迟开销可忽略。因此，把草稿长度从 4 扩展到 16，相对 DFlash 基线只给整轮延迟增加了边际的 0.2% 到 1.3%，却带来了高达 30% 的接受长度提升。

#### 4.3.3 验证更聪明，而非更长：置信度头的作用

虽然 DSpark 在长草稿块上维持了高接受率，但验证整个提案仍然低效（Hu et al., 2026；Huang et al., 2024）。由于 4.2 节指出的固有领域方差，开放式聊天中的尾部 token 仍面临高拒绝风险，使盲目验证成为对目标计算的浪费。为评估置信度头能否有效剪除这些无前途的后缀，我们用 Qwen3-4B 做一次离线阈值扫描（threshold sweep）。我们在此孤立地验证该估计器，把硬件感知前缀调度器（3.2.2 节）留待 5 节的在线生产评估。

![图 5：置信度阈值扫描。阈值为 0 对应标准的固定长度验证。随着阈值增加，整体接受率稳步上升，因为置信度头有效剪除了最终会被拒的 token（斜纹条）。](assets/figures/fig5.png)

**图 5 |** 置信度阈值扫描。阈值 0 对应标准固定长度验证；随阈值增加，整体接受率稳步上升，因为置信度头剪除了最终会被拒的 token（斜纹条）。

![图 6：Alpaca 数据集上的可靠性图。虽然原始置信度估计器取得了强判别力，其预测本质上过度自信。应用后验校准有助于把前缀存活概率与经验接受率对齐。阴影背景直方图表示不同置信度桶中样本计数的频率分布。](assets/figures/fig6.png)

**图 6 |** Alpaca 数据集上的可靠性图（reliability diagram）。原始估计器判别力强但过度自信；后验校准把前缀存活概率与经验接受率对齐。

**诊断：静态阈值扫描。** 图 5 绘制了跨置信度阈值的平均每步 token 数（条形）和整体接受率（折线）。随着阈值增加，接受率稳步上升，因为估计器过滤掉了最终会被拒的 token（斜纹条）。这表明置信度头能识别价值较低的后缀 token，且这种剪除在聊天工作负载上最为显著——那里更高熵的 token 分布限制了固定长度验证的效率。在聊天子图中，抬高阈值显著减少了被拒 token，把接受率从 45.7% 提升到 95.7%。相比之下，结构化任务（数学和代码）经历更温和的剪除、保留更多草稿 token，接受率分别从 76.9% 升到 92.5%、从 67.6% 升到 92.0%。

**从静态阈值到校准调度。** 静态阈值虽对诊断有用，但在动态服务环境中次优，因为它忽略系统负载：在低并发下验证低置信 token 的机会成本极小，但在高并发下会浪费关键批处理容量。这种负载依赖促成了硬件感知前缀调度器。如 3.2 节所述，最大化系统级吞吐要求置信度模型同时具备强预测判别力和精确校准，以准确估计累积存活概率。可靠性图（图 6）表明，虽然原始模型取得强判别力（ROC-AUC（Hanley and McNeil, 1982）范围 0.81 到 0.90），它过度自信（ECE 3%–8%）。应用后验 STS（3.2.1 节）缓解了这种过度自信，把平均 ECE 降到约 1%，产出可靠的存活估计。

---

## 5. DSpark 的真实世界部署

虽然 4 节在离线基准上确立了 DSpark 的算法增益，但把它与 DeepSeek-V4（DeepSeek-AI, 2026）这样的大模型一同部署，会在训练和推理两侧引入额外的系统级挑战。在本节中，我们呈现 DSpark 的端到端生产流水线。我们详述可扩展的训练机制、部署硬件感知前缀调度器（3.2.2 节）所需的系统级优化，以及该框架在真实用户流量下的端到端性能。

### 5.1 可扩展且灵活的训练

DSpark 草稿模型与 DeepSeek-V4-Flash 和 DeepSeek-V4-Pro（DeepSeek-AI, 2026）的 preview 版本共部署。并行主干由三个 MoE 层（Dai et al., 2024）构成，配 mHC（Xie et al., 2026）和一个 128 的滑动窗口注意力（sliding window attention）。我们把最大块大小配置为 $\gamma=5$，并用马尔可夫头做顺序建模。此外，置信度头与草稿模型端到端一同训练，随后经 STS 校准以提供可靠的调度信号。

训练草稿模型需要目标模型的输出分布作监督。在完整文档上下文上评估两个模型会带来可观的内存占用和跨 worker 通信开销。为解决这些瓶颈，我们在内部训练框架（HAI-LLM）⁴ 中实现了两项系统级优化：

- **隐状态通信（Hidden state communication）。** 跨并行 worker 传输目标模型的全词表 logits（$V \approx 10^5$）会造成显著的带宽瓶颈。取而代之，我们临时缓存目标模型的前向激活，只通信紧邻语言模型（LM）头之前的隐状态。LM 头投影随后仅对采样的目标位置在草稿模型的 worker 上本地执行。这把每 token 的通信复杂度降到 $O(d)$，其中 $d$ 是隐维度。
- **锚点界限的序列打包（Anchor-bounded sequence packing）。** 为把草稿模型的计算成本与目标模型的上下文长度解耦，我们从训练序列中采样固定数量的草稿锚点，并把这些孤立的预测块打包成稠密的训练批。我们通过 token 级注意力索引（token-level attention indices）而非标准的二维掩码来管理这种打包。这在多个独立序列和锚点间维持了精确的因果掩码，避免了与标准填充（padding）相关的计算和内存开销。

> **注⁴：** 见 high-flyer.cn/en/blog/hai-llm/。

### 5.2 硬件感知前缀调度器的落地实践

在 3.2.2 节，算法 1 提供了一个理论上健全且无损的调度机制。然而，把该算法直接部署到生产环境，暴露了与真实基础设施的两个根本冲突。**其一**，算法假设一条平滑、单峰的容量曲线，而真实硬件容量 $\text{SPS}(B)$ 本质上是离散的，呈现锯齿状、阶梯式的退化（Yan et al., 2020）。**其二**，算法要求每步调度动态的草稿 token，这与连续 CUDA 图重放（CUDA graph replay，Fireworks AI, 2023）以及零开销调度（Zero-Overhead Scheduling，ZOS；Zheng et al., 2024；Zhu et al., 2025）冲突。

为在系统兼容性、吞吐和算法正确性之间权衡，我们把调度器改造为异步运行。由于 ZOS 要求在当前步完成前就已知下一步的批大小，同步调度将不可避免地拖慢 GPU 流水线。取而代之，我们用**两步之前（two steps prior）**的置信度头输出来近似即将到来的验证容量。机制上，当前步的候选 token 仍严格按其实际、最新的累积置信度分数排序；两步之前的历史预测仅用于确定动态截断长度（即批容量上限 $K$）。这有效地把接纳过程转化为一个动态 top-$K$ 选择。虽然近似容量 $K$ 引入了一点时间偏移，选择机制在根本上是保序的：最有信心的草稿 token 总是被优先验证。这一适配完全隐藏了调度延迟，并确保与 ZOS 的无缝集成。

在这条异步流水线之上，我们解决了硬件利用率瓶颈。为防止调度器被锯齿状 SPS 悬崖困在局部极小值，我们移除早停中断，启用一次无约束的全局搜索。通常，这种回溯搜索会泄漏未来 token 信息、违背无损保证（附录 A）。然而，我们由 ZOS 驱动的适配自然地防止了这一点。因为无约束搜索只评估两步之前的历史预测，接纳决策与当前 token $x_{r,k}$ 的实现相隔离。截断长度天生只依赖于两步之前可得的信息。因此，异步设计构成了一道**因果屏障（causal barrier）**，在跨越硬件悬崖以最大化物理吞吐的同时，保持精确的目标分布。

### 5.3 高吞吐低延迟推理

在解码期间，生产服务系统必须同时优化两个相互竞争的目标：每请求延迟（per-request latency）和聚合吞吐（aggregate throughput）（Kwon et al., 2023；Zhao et al., 2025a；Zhong et al., 2024）。前者支配单个用户的服务质量——在基于智能体的工作负载中日益关键（Tiwari et al., 2026）——而后者决定可并发服务的用户总数。由于投机解码不可避免地带来验证计算的浪费，它内在地在这两者间权衡，用额外的系统计算换取更快的每请求生成。

然而，在我们的部署设置中，每步处理的请求数常常受资源限制（例如每请求固定的 KV-cache 容量）和可用用户流量池（例如 RL 长尾负载）的约束。因此，有效批大小持续地远低于 GPU 的算力饱和阈值。在这一体制下，传统权衡得以简化：给定固定的并发上限，最大化每 GPU 的总 token 吞吐与最大化每用户生成速度（tok/s/user）成为高度相关而非相互竞争的目标。

为达到这一最大吞吐，异步调度器（5.2 节）主动把闲置计算路由到最有前途的草稿 token。然而，执行这种动态路由在物理执行层引入了一个严峻挑战：推理框架必须在单个批内高效支持变长查询（variable-length queries）。标准解码内核为固定查询长度做了大量优化；朴素地处理变长的已验证前缀，会因填充和不均衡的工作负载分布导致严重的 GPU 利用不足。我们通过把物理执行与逻辑序列跟踪解耦来解决这一点。在我们的计算内核中，跨不同请求的所有 token 被展平（flattened），并作为独立元素统一处理。复杂的序列内依赖随后严格地通过一个整合进我们稀疏注意力实现的标记张量（marker tensor）来传达。具体到 DeepSeek-V4 架构，只有索引注意力（index-attention）和压缩（compress）内核需要修改以支持这种变长路由，使动态调度器无缝运行，而不引入底层执行开销。

### 5.4 真实用户流量下的性能

我们在 DeepSeek-V4-Flash（preview）和 DeepSeek-V4-Pro（preview）的生产服务引擎内，把 DSpark-5（配置最大草稿长度 $\gamma=5$）与 MTP-1（DeepSeek-AI, 2024）基线比较。MTP-1 代表此前的生产设置，在 DeepSeek-V4-preview 发布两周后被 DSpark 取代。这一单 token 设置在生产中被历史性地保留，是因为部署静态多 token 草稿器（例如 MTP-3/5）会因过度的验证开销，在高并发下严格地拖累聚合吞吐。因此，把 DSpark 与这一既有基线比较，直接展示了它在动态服务环境中安全解锁更大草稿块性能潜力的能力。在所有图中，散点代表直接从真实用户流量采样的原始遥测数据，捕捉复杂的真实请求分布；实线代表拟合的性能前沿。

![图 7：吞吐 vs TPS。真实流量下的聚合输出 token 吞吐对每请求生成速度（tok/s/user）。在我们的生产部署中，DSpark 相对 MTP-1 基线在所测流量和引擎配置下改善了观测到的吞吐–交互性前沿。](assets/figures/fig7.png)

**图 7 |** 吞吐 vs TPS。真实流量下的聚合输出吞吐（token/s/gpu）对每用户生成速度（tok/s/user）。DSpark 相对 MTP-1 把观测到的吞吐–交互性前沿向外推移。

**服务帕累托前沿。** 图 7 展示了聚合系统吞吐与每用户生成速度（交互性）之间的权衡。为量化 DSpark 在实际部署约束下的行为，我们在若干交互性 SLA 锚点上评估系统。这里，SLA（服务等级协议）指系统必须保证的每用户最低生成速度（以 token/秒 计）。

对 V4-Flash 引擎，我们在 80 和 120 tok/s/user 的 SLA 锚点评估系统。在中等的 80 tok/s/user SLA 下，DSpark 相对 MTP-1 基线把聚合吞吐提升了 51%。更严格的 120 tok/s/user SLA 代表一个性质不同的体制：在此约束下，单 token 的 MTP-1 基线逼近其运行边界，只能维持极小的并发批。因此，此点的相对吞吐比在数值上很大，DSpark 取得名义上高 661% 的聚合吞吐。我们因此把这一高 SLA 点主要解读为 DSpark 拓展了可行交互性前沿的证据，而非对一个良好利用的基线的乘性加速。在提供更稳定比较的匹配实际吞吐水平下，DSpark 把每用户生成速度加快 60% 到 85%。

V4-Pro 部署呈现相同的模式。在中等的 35 tok/s/user SLA 下，DSpark 把聚合吞吐提升了 52%。在更严格的 50 tok/s/user SLA 下，MTP-1 再次进入低并发体制，为 DSpark 带来名义上 406% 的相对吞吐优势。与 V4-Flash 一样，我们把这一点视为 DSpark 在基线无法高效支持的交互性目标下维持有用吞吐的迹象。在匹配的系统容量下，DSpark 带来 57% 到 78% 更快的每用户生成。总体而言，这些结果表明 DSpark 把观测到的吞吐–交互性前沿向外推移：它在中等 SLA 体制下改善吞吐，更重要的是，在严格交互性约束下保持了非退化的服务容量。

![图 8：负载自适应吞吐与验证预算。上行 (a, b)：跨不同系统并发水平的聚合输出吞吐。下行 (c, d)：每请求分配的平均目标验证预算。随着并发负载增加，动态调度器自动限制每请求的验证长度以防止资源争抢。](assets/figures/fig8.png)

**图 8 |** 负载自适应吞吐与验证预算。上行：跨并发水平的聚合输出吞吐；下行：每请求的平均目标验证预算。随并发增加，动态调度器自动收缩每请求验证长度以防资源争抢。

**负载下的吞吐动态。** 图 8 通过绘制聚合吞吐（上行）和动态验证预算（下行）对系统并发，分析驱动这些增益的底层机制。

- 在我们生产部署中典型的中等并发体制下（V4-Flash 少于 200 个并发请求、V4-Pro 少于 150 个），硬件感知调度器通过分配更长的验证预算来利用可用的目标算力，从 MTP-1 的静态 2 token 扩展到每请求约 4–6 token。这种延长的验证在每次前向中产生更多接受 token，直接贡献于帕累托前沿上观测到的吞吐增益。
- 随着系统并发扩大、目标容量饱和，调度器动态地限制这一预算。平均验证长度随负载平滑下降，确保低置信草稿 token 在消耗关键批容量之前被剪除。这种负载感知行为稳定了生产部署：DSpark 在轻流量下最大化闲置计算的效用，在重流量下有效保护关键批容量。

**局限。** 尽管前缀调度器最小化了浪费的目标模型验证，DSpark 仍产生一笔固定的草稿侧成本，即通过并行主干生成初始 $\gamma$-token 块。对于天然接受率低的复杂查询，这一前置草稿计算不可回收。未来的优化可以在草稿模型内引入难度感知早退（difficulty-aware early exiting），使此类请求得以绕过整块生成。

---

## 6. 相关工作

**投机解码算法。** 投机解码通过把 token 提案与验证解耦来加速自回归生成。在早期的分块方法（Ge et al., 2022；Stern et al., 2018；Sun et al., 2021；Xia et al., 2023）之上，现代方法采用拒绝采样来精确保持目标模型的分布（Chen et al., 2023；Leviathan et al., 2023）。由于推理加速直接取决于草稿器的效率和准确率，大量研究聚焦于优化其架构。除使用独立的小语言模型（Chen et al., 2023；Leviathan et al., 2023）外，后续工作把多 token 头或特征外推器直接集成进目标模型（Ankner et al., 2024；Cai et al., 2024, 2025；DeepSeek-AI, 2024；Gloeckle et al., 2024；Li et al., 2024b,c, 2026b；Zhang et al., 2025）。其他策略包括通过早退的自投机（Elhoushi et al., 2024；Liu et al., 2024a；Xia et al., 2025；Zhang et al., 2024）、动态词表压缩（Williams et al., 2026；Zhao et al., 2025b）、提示查找（prompt lookup；Saxena, 2023；Somasundaram et al., 2025）、后缀自动机（suffix automata；Hu et al., 2025）和检索（He et al., 2023；Shen et al., 2026）。为移除草稿本身的顺序瓶颈，近期方法提出并行或分块生成。P-EAGLE 并行化了 EAGLE 式草稿（Hui et al., 2026），而 PARD、DART、DFlash 使用受扩散启发的预测在单次前向中生成整块（An et al., 2026；Chen et al., 2026；Liu et al., 2026a），DDTree 随后将其扩展为可验证的草稿树（Ringel and Romano, 2026）。并发的努力也在改进 DFlash：Domino（Huang et al., 2026a）引入了一个概念上与我们 RNN 头相似的 CausalEncoder，而 DFlare（Zhang et al., 2026a）通过逐层融合解决条件化瓶颈。

**面向投机解码的系统感知调度。** 除草稿器架构外，另一条研究线聚焦于确定每轮生成或验证的最优投机 token 数。为此，各种方法用置信度启发式（Du et al., 2024；Li et al., 2024b；Liu et al., 2026c；Mamou et al., 2024；Wen and Feng, 2026）、学习到的接受预测器（Huang et al., 2024；Zacks917, 2026）或老虎机式策略（bandit-style policies；Liu et al., 2026b）在线自适应草稿长度。此外，认识到投机解码本质上是一个系统级调度问题，近期工作通过根据实时系统负载和请求优先级调整投机预算来优化整体有效吞吐（goodput）和延迟（AngelSlim Team, 2026；Hu et al., 2026；Huang et al., 2026b；Li et al., 2026a；Liu et al., 2024c；Miao et al., 2024；Sadhukhan et al., 2025；Wu et al., 2025）。

**并行生成。** 并行生成 token 的模型提供了几乎与输出长度无关的解码延迟，使其成为自回归解码有吸引力的替代。非自回归 Transformer（Non-Autoregressive Transformers，NAT；Gu et al., 2018）通过在单趟中独立预测所有位置开创了这一方向。然而，这迫使模型对所有合理模式取平均，常产生混合了不同有效序列片段的输出。两大研究线出现以解决这一局限。一个方向保留单趟架构，但改变模型所见或其训练方式：引入潜变量作为条件输入来把所有位置引向一致输出（Gu et al., 2018；Kaiser et al., 2018；Ma et al., 2019），或放松训练目标使模型聚焦于产生单个连贯输出、而非对所有有效备选的完整分布建模（Du et al., 2021；Qian et al., 2021；Shao et al., 2021, 2023）。另一个方向通过迭代再预测（Austin et al., 2021a；Ghazvininejad et al., 2019；Li et al., 2022）、块级自回归（Arriola et al., 2025；Wang et al., 2018），或诸如 CRF（Sun et al., 2019）、CTC（Libovický and Helcl, 2018；Saharia et al., 2020）、HMM（Huang et al., 2022b）、PCFG（Gui et al., 2023）等结构化输出层，重新引入有限的顺序依赖。

投机解码进一步要求草稿器必须为拒绝采样规则提供精确的逐 token 概率。上述大多数技术因迭代精化、潜变量边缘化或全局归一化，无法轻易提供这样的概率。例如，在一个与我们密切相关的设计中，CRF-NAT（Sun et al., 2019）也在并行隐状态之上放置一个顺序模块，但其全局归一化的配分函数（partition function）阻止了精确的逐 token 概率计算。类似地，当把 CTC 输出层适配到并行投机解码时，CTC-drafter（Wen et al., 2024）因对齐路径的潜变量边缘化而被限制为贪心验证。DSpark 通过保持顺序校正局部化来规避这些局限，因此逐 token 概率仍是精确的 softmax 求值。

---

## 7. 结论

本文提出 DSpark，一个旨在克服高并发生产环境中大语言模型推理的结构性与系统级瓶颈的投机解码框架。在算法上，DSpark 引入了一种半自回归生成范式——将计算上沉重的并行主干与一个轻量顺序头耦合——以缓解独立并行草稿器的快速后缀衰减。在系统层面，我们把验证长度选择表述为一个全局吞吐最大化问题，采用一个硬件感知前缀调度器，基于校准的存活概率和实时引擎负载动态裁剪目标模型的验证预算。广泛的离线评估表明，DSpark 在多样领域上大幅优于最先进的自回归和并行基线。此外，其在 DeepSeek-V4 内的真实世界部署验证了它在生产服务中的实用价值：通过智能地管理验证开销，DSpark 在重负载下维持稳健并发、始终加速每用户生成，并有效地把 LLM 服务的帕累托前沿向外推移。

---

## 附录

### A. 反例：无早停时的选择偏差

我们提供一个简单反例，说明离线全局搜索（即不带算法 1 中的中断条件运行）如何违背无损投机解码所要求的非预期性。形式上，第 $k$ 个草稿 token 的接纳事件 $\ell_r \ge k$，必须由 token $x_{r,k}$ 被采样**之前**调度器可见的信息决定；它不得依赖于 $x_{r,k}$ 自身的实现。

考虑单请求（$R=1$）、最大草稿长度（$\gamma=2$）的场景。设第一个位置的前 token 置信度为 $a_1 = 0.8$，且已画像的容量曲线为

$$\text{SPS}(1) = 1.0, \quad \text{SPS}(2) = 0.5, \quad \text{SPS}(3) = 0.45.$$

验证 0 个和 1 个草稿 token 的期望吞吐为

$$\Theta_0 = 1 \cdot \text{SPS}(1) = 1.0, \quad \Theta_1 = (1 + 0.8) \cdot \text{SPS}(2) = 0.9.$$

在无早停时，调度器会在提交任何接纳决策之前继续评估 $\Theta_2$。由于马尔可夫置信度头使用先前采样的 token，下一个置信度分数 $c_2$ 明确依赖于 $x_1$ 的实现。因此第二前缀存活概率 $a_2 = a_1 c_2$ 也依赖于 $x_1$。考虑 $x_1$ 的两种可能实现：

- **情形 1（$x_1$ 产生高 $c_2$）：** 设 $x_1$ 导致 $c_2 = 0.9$。则 $a_2 = 0.8 \times 0.9 = 0.72$。长度 2 的期望吞吐为 $\Theta_2 = (1 + 0.8 + 0.72) \times 0.45 = 1.134$。由于 $\Theta_2$ 是 $\{1.0, 0.9, 1.134\}$ 中的全局最大值，调度器返回 $\ell = 2$。第一个 token $x_1$ 被纳入验证前缀。
- **情形 2（$x_1$ 产生低 $c_2$）：** 设 $x_1$ 导致 $c_2 = 0$。则 $a_2 = 0$。长度 2 的期望吞吐为 $\Theta_2 = (1 + 0.8 + 0) \times 0.45 = 0.81$。此处全局最大值仍是 $\Theta_0 = 1.0$，故调度器返回 $\ell = 0$。第一个 token $x_1$ 不被纳入验证前缀。

因此，第一个草稿 token 的接纳动态地取决于第一个草稿 token 自身的取值。这种回溯依赖引入了选择偏差：调度器偏爱那些导致高置信续写的 token，尽管对 $x_1$ 的接纳决策本应在观察到 $x_1$ 之前就做出。现在我们把分布偏差显式化。设词表为 $\{A, B\}$，考虑第一个位置的目标分布与草稿分布：

$$p^t(A) = 0.7, \quad p^t(B) = 0.3, \quad p^d(A) = 0.5, \quad p^d(B) = 0.5.$$

第一个位置的标准投机接受概率为

$$\sum_{x \in \{A, B\}} \min\left(p^t(x), p^d(x)\right) = \min(0.7, 0.5) + \min(0.3, 0.5) = 0.8,$$

与假设的值（$a_1 = 0.8$）相符。设回溯调度器行为如上：$x_1 = A$ 产生高续写置信度、因而 $\ell = 2$，而 $x_1 = B$ 产生低续写置信度、因而 $\ell = 0$。则第一个输出 token 的分布如下。若 $x_1 = A$，草稿 token 被纳入并以概率 $\min\left(1, p^t(A)/p^d(A)\right) = \min(1, 0.7/0.5) = 1$ 被接受，故输出 token 为 $A$。若 $x_1 = B$，草稿 token 不被纳入；目标模型转而从 $p^t$ 生成一个新 token。因此，

$$\Pr(Y = A) = \Pr(x_1 = A) \cdot 1 + \Pr(x_1 = B) \cdot p^t(A) = 0.5 + 0.5 \times 0.7 = 0.85,$$

从而 $\Pr(Y = B) = 0.15$。这一输出分布 $(0.85, 0.15)$ 不同于目标分布 $(0.7, 0.3)$，证明了回溯调度器并非无损。早停机制在因果贪心调度器中防止了这一问题。由于 $\Theta_1 \lt \Theta_0$，调度器立即停止并返回 $\ell = 0$，而不评估任何依赖续写的量（如 $c_2$）。因此，对第一个位置的接纳决策只依赖于前 token 信息，不会被 $x_1$ 的实现所偏置。这恢复了标准无损性论证所要求的非预期性。

---

## 参考文献

> 参考文献保留原文（英文），共 102 条。

1. T. Abramovich, M. Ashkenazi, I. Putterman, B. Chislett, T. Mitra, B. D. Rouhani, R. Zilberstein, and Y. Geifman. Speed-bench: A unified and diverse benchmark for speculative decoding. arXiv preprint arXiv:2604.09557, 2026.
2. Z. An, H. Bai, Z. Liu, D. Li, and E. Barsoum. PARD: Accelerating LLM inference with low-cost PARallel draft model adaptation. In The Fourteenth International Conference on Learning Representations, 2026. URL https://openreview.net/forum?id=XbOyv7iVGL. AngelSlim Team. D-Cut: Adaptive verification depth pruning for speculative decoding, 2026. URL https://angelslim.readthedocs.io/zh-cn/latest/dcut.html.
3. Z. Ankner, R. Parthasarathy, A. Nrusimha, C. Rinard, J. Ragan-Kelley, and W. Brandon. Hydra: Sequentially-dependent draft heads for medusa decoding. In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=FbhjirzvJG.
4. M. Arriola, S. S. Sahoo, A. Gokaslan, Z. Yang, Z. Qi, J. Han, J. T. Chiu, and V. Kuleshov. Block diffusion: Interpolating between autoregressive and diffusion language models. In The Thirteenth International Conference on Learning Representations, 2025. URL https: //openreview.net/forum?id=tyEyYT267x.
5. J. Austin, D. D. Johnson, J. Ho, D. Tarlow, and R. van den Berg. Structured denoising diffusion models in discrete state-spaces. In A. Beygelzimer, Y. Dauphin, P. Liang, and J. W. Vaughan, editors, Advances in Neural Information Processing Systems, 2021a. URL https://openre view.net/forum?id=h7-XixPCAL.
6. J. Austin, A. Odena, M. Nye, M. Bosma, H. Michalewski, D. Dohan, E. Jiang, C. Cai, M. Terry, Q. Le, et al. Program synthesis with large language models. arXiv preprint arXiv:2108.07732, 2021b.
7. T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao. Medusa: Simple LLM infer- ence acceleration framework with multiple decoding heads. In R. Salakhutdinov, Z. Kolter, K. Heller, A. Weller, N. Oliver, J. Scarlett, and F. Berkenkamp, editors, Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pages 5209–5235. PMLR, 21–27 Jul 2024. URL https://proceedings. mlr.press/v235/cai24b.html.
8. Y. Cai, X. Liang, X. Wang, J. Ma, H. Liang, J. Luo, X. Zuo, L. Duan, Y. Yin, and X. Chen. Fastmtp: Accelerating llm inference with enhanced multi-token prediction, 2025. URL https: //arxiv.org/abs/2509.18362.
9. C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper. Accelerating large language model decoding with speculative sampling. arXiv preprint arXiv:2302.01318, 2023.
10. J. Chen, Y. Liang, and Z. Liu. Dflash: Block diffusion for flash speculative decoding. arXiv preprint arXiv:2602.06036, 2026.
11. M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. de Oliveira Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, A. Ray, R. Puri, G. Krueger, M. Petrov, H. Khlaaf, G. Sastry, P. Mishkin, B. Chan, S. Gray, N. Ryder, M. Pavlov, A. Power, L. Kaiser, M. Bavarian, C. Winter, P. Tillet, F. P. Such, D. Cummings, M. Plappert, F. Chantzis, E. Barnes, A. Herbert-Voss, W. H. Guss, A. Nichol, A. Paino, N. Tezak, J. Tang, I. Babuschkin, S. Balaji, S. Jain, W. Saunders, C. Hesse, A. N. Carr, J. Leike, J. Achiam, V. Misra, E. Morikawa, A. Radford, M. Knight, M. Brundage, M. Murati, K. Mayer, P. Welinder, B. McGrew, D. Amodei, S. McCandlish, I. Sutskever, and W. Zaremba. Evaluating large language models trained on code, 2021.
12. Y. Cheng, A. Zhang, X. Zhang, C. Wang, and Y. Wang. Recurrent drafter for fast speculative decoding in large language models, 2024. URL https://arxiv.org/abs/2403.09919.
13. K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.
14. D. Dai, C. Deng, C. Zhao, R. Xu, H. Gao, D. Chen, J. Li, W. Zeng, X. Yu, Y. Wu, et al. Deepseekmoe: Towards ultimate expert specialization in mixture-of-experts language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1280–1297, 2024. DeepSeek-AI. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024. DeepSeek-AI. Deepseek-v4: Towards highly efficient million-token context intelligence, 2026. URL https://arxiv.org/abs/2606.19348.
15. C. Du, Z. Tu, and J. Jiang. Order-agnostic cross entropy for non-autoregressive machine trans- lation. In M. Meila and T. Zhang, editors, Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pages 2849– 2859. PMLR, 18–24 Jul 2021. URL https://proceedings.mlr.press/v139/du21c.html.
16. C. Du, J. Jiang, X. Yuanchen, J. Wu, S. Yu, Y. Li, S. Li, K. Xu, L. Nie, Z. Tu, and Y. You. GliDe with a CaPE: A low-hassle method to accelerate speculative decoding. In R. Salakhutdinov, Z. Kolter, K. Heller, A. Weller, N. Oliver, J. Scarlett, and F. Berkenkamp, editors, Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pages 11704–11720. PMLR, 21–27 Jul 2024. URL https://proceeding s.mlr.press/v235/du24c.html.
17. M. Elhoushi, A. Shrivastava, D. Liskovich, B. Hosmer, B. Wasti, L. Lai, A. Mahmoud, B. Acun, S. Agarwal, A. Roman, A. Aly, B. Chen, and C.-J. Wu. Layerskip: Enabling early exit inference and self-speculative decoding. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), page 12622–12642. Association for Computational Linguistics, 2024. doi: 10.18653/v1/2024.acl-long.681. URL http://dx.doi .org/10.18653/v1/2024.acl-long.681.
18. Fireworks AI. Speed, Python: Pick Two. How CUDA Graphs Enable Fast Python Code for Deep Learning. https://fireworks.ai/blog/speed-python-pick-two-how-cuda-graph s-enable-fast-python-code-for-deep-learning, Aug. 2023. Accessed: 2026-06-22.
19. T. Ge, H. Xia, X. Sun, S.-Q. Chen, and F. Wei. Lossless acceleration for seq2seq generation with aggressive decoding. arXiv preprint arXiv:2205.10350, 2022.
20. M. Ghazvininejad, O. Levy, Y. Liu, and L. Zettlemoyer. Mask-predict: Parallel decoding of con- ditional masked language models. In K. Inui, J. Jiang, V. Ng, and X. Wan, editors, Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 6112–6121, Hong Kong, China, Nov. 2019. Association for Computational Linguistics. doi: 10.18653/v1/D19-1633. URL https://aclanthology.org/D19-1633/.
21. F. Gloeckle, B. Youbi Idrissi, B. Roziere, D. Lopez-Paz, and G. Synnaeve. Better & faster large lan- guage models via multi-token prediction. In R. Salakhutdinov, Z. Kolter, K. Heller, A. Weller, N. Oliver, J. Scarlett, and F. Berkenkamp, editors, Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pages 15706–15734. PMLR, 21–27 Jul 2024. URL https://proceedings.mlr.press/v235 /gloeckle24a.html.
22. Google DeepMind. Gemma 4 model card. https://ai.google.dev/gemma/docs/core/ model_card_4, 2026. Accessed: 2026-06-11.
23. J. Gu, J. Bradbury, C. Xiong, V. O. Li, and R. Socher. Non-autoregressive neural machine translation. In International Conference on Learning Representations, 2018. URL https: //openreview.net/forum?id=B1l8BtlCb.
24. S. Gui, C. Shao, Z. Ma, X. Zhang, Y. Chen, and Y. Feng. Non-autoregressive machine translation with probabilistic context-free grammar. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https://openreview.net/forum?id=LloZFVwWvj.
25. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. On calibration of modern neural networks. In International conference on machine learning, pages 1321–1330. PMLR, 2017.
26. J. A. Hanley and B. J. McNeil. The meaning and use of the area under a receiver operating characteristic (roc) curve. Radiology, 143(1):29–36, 1982. doi: 10.1148/radiology.143.1.7063747.
27. Z. He, Z. Zhong, T. Cai, J. D. Lee, and D. He. Rest: Retrieval-based speculative decoding, 2023.
28. X. Hu, Y. Shen, B. Zhang, H. Zhang, J. Dai, S. Ge, L. Chen, Y. Li, and M. Wan. Echo: Elastic speculative decoding with sparse gating for high-concurrency scenarios. arXiv preprint arXiv:2604.09603, 2026.
29. Y. Hu, K. Wang, X. Zhang, F. Zhang, C. Li, H. Chen, and J. Zhang. SAM decoding: Speculative decoding via suffix automaton. In W. Che, J. Nabende, E. Shutova, and M. T. Pilehvar, editors, Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 12187–12204, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-251-0. doi: 10.18653/v1/2025.acl-long.595. URL https://aclanthology.org/2025.acl-long.595/.
30. F. Huang, T. Tao, H. Zhou, L. Li, and M. Huang. On the learning of non-autoregressive transformers. In K. Chaudhuri, S. Jegelka, L. Song, C. Szepesvari, G. Niu, and S. Sabato, editors, Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings of Machine Learning Research, pages 9356–9376. PMLR, 17–23 Jul 2022a. URL https://proceedings.mlr.press/v162/huang22k.html.
31. F. Huang, H. Zhou, Y. Liu, H. Li, and M. Huang. Directed acyclic transformer for non- autoregressive machine translation. In K. Chaudhuri, S. Jegelka, L. Song, C. Szepesvari, G. Niu, and S. Sabato, editors, Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings of Machine Learning Research, pages 9410–9428. PMLR, 17–23 Jul 2022b. URL https://proceedings.mlr.press/v162/huang22m.html.
32. J. Huang, Y. Zhang, Q. Zhang, H. Lin, H. Xu, and L. Zhang. Domino: Decoupling causal modeling from autoregressive drafting in speculative decoding, 2026a. URL https://arxi v.org/abs/2605.29707.
33. K. Huang, X. Guo, and M. Wang. Specdec++: Boosting speculative decoding via adaptive candidate lengths. arXiv preprint arXiv:2405.19715, 2024.
34. K. Huang, H. Wu, Z. Shi, H. Zou, M. Yu, and Q. Shi. Adaspec: Adaptive speculative decoding for fast, slo-aware large language model serving. In Proceedings of the 2025 ACM Symposium on Cloud Computing, SoCC ’25, page 361–374, New York, NY, USA, 2026b. Association for Computing Machinery. ISBN 9798400722769. doi: 10.1145/3772052.3772239. URL https://doi.org/10.1145/3772052.3772239.
35. M. Hui, X. Huang, J. C. Salas, Y. Sun, N. Pemberton, X. Song, A. Khetan, and G. Karypis. P-eagle: Parallel-drafting eagle with scalable training, 2026. URL https://arxiv.org/abs/2602 .01469.
36. D. Israel, G. Van den Broeck, and A. Grover. Accelerating diffusion llms via adaptive parallel decoding. Advances in neural information processing systems, 38:52870–52888, 2026.
37. N. Jain, A. Gu, W.-D. Li, F. Yan, T. Zhang, S. Wang, A. Solar-Lezama, K. Sen, and I. Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. In International Conference on Learning Representations, volume 2025, pages 58791–58831, 2025.
38. L. Kaiser, S. Bengio, A. Roy, A. Vaswani, N. Parmar, J. Uszkoreit, and N. Shazeer. Fast decoding in sequence models using discrete latent variables. In J. Dy and A. Krause, editors, Proceedings of the 35th International Conference on Machine Learning, volume 80 of Proceedings of Machine Learning Research, pages 2390–2399. PMLR, 10–15 Jul 2018. URL https://proc eedings.mlr.press/v80/kaiser18a.html.
39. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica. Efficient memory management for large language model serving with pagedattention. In Proceedings of the 29th symposium on operating systems principles, pages 611–626, 2023.
40. Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. In A. Krause, E. Brunskill, K. Cho, B. Engelhardt, S. Sabato, and J. Scarlett, edi- tors, Proceedings of the 40th International Conference on Machine Learning, volume 202 of Proceedings of Machine Learning Research, pages 19274–19286. PMLR, 23–29 Jul 2023. URL https://proceedings.mlr.press/v202/leviathan23a.html.
41. G. Li, Z. Fu, M. Fang, Q. Zhao, M. Tang, C. Yuan, and J. Wang. Diffuspec: Unlocking diffusion language models for speculative decoding, 2025a. URL https://arxiv.org/abs/2510.0 2358.
42. R. Li, Z. Zhang, L. Zhang, H. Wang, X. Fu, and Z. Lai. Nightjar: Dynamic adaptive speculative decoding for large language models serving, 2026a. URL https://arxiv.org/abs/2512 .22420.
43. T. Li, W.-L. Chiang, E. Frick, L. Dunlap, B. Zhu, J. E. Gonzalez, and I. Stoica. From live data to high-quality benchmarks: The arena-hard pipeline, April 2024a. URL https://lmsys.org/ blog/2024-04-19-arena-hard/.
44. T. Li, W.-L. Chiang, E. Frick, L. Dunlap, T. Wu, B. Zhu, J. E. Gonzalez, and I. Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. In A. Singh, M. Fazel, D. Hsu, S. Lacoste-Julien, F. Berkenkamp, T. Maharaj, K. Wagstaff, and J. Zhu, editors, Proceedings of the 42nd International Conference on Machine Learning, volume 267 of Proceedings of Machine Learning Research, pages 34209–34231. PMLR, 13–19 Jul 2025b. URL https://proceedings.mlr.press/v267/li25h.html.
45. X. L. Li, J. Thickstun, I. Gulrajani, P. Liang, and T. Hashimoto. Diffusion-LM improves control- lable text generation. In A. H. Oh, A. Agarwal, D. Belgrave, and K. Cho, editors, Advances in Neural Information Processing Systems, 2022. URL https://openreview.net/forum?i d=3s9IrEsjLyk.
46. Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In Y. Al-Onaizan, M. Bansal, and Y.-N. Chen, editors, Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 7421–7432, Miami, Florida, USA, Nov. 2024b. Association for Computational Linguistics. doi: 10.18653/v 1/2024.emnlp-main.422. URL https://aclanthology.org/2024.emnlp-main.422/.
47. Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In R. Salakhutdinov, Z. Kolter, K. Heller, A. Weller, N. Oliver, J. Scarlett, and F. Berkenkamp, editors, Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pages 28935–28948. PMLR, 21–27 Jul 2024c. URL https://proceedings.mlr.press/v235/li24bt.html.
48. Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2026b. URL https://openreview.net/forum?id=4e xx1hUffq.
49. J. Libovický and J. Helcl. End-to-end non-autoregressive neural machine translation with con- nectionist temporal classification. In E. Riloff, D. Chiang, J. Hockenmaier, and J. Tsujii, editors, Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 3016–3021, Brussels, Belgium, Oct.-Nov. 2018. Association for Computational Linguis- tics. doi: 10.18653/v1/D18-1336. URL https://aclanthology.org/D18-1336/.
50. H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, B. Baker, T. Lee, J. Leike, J. Schulman, I. Sutskever, and K. Cobbe. Let’s verify step by step. In The Twelfth International Conference on Learning Representations, 2024. URL https://openreview.net/forum?id=v8L0pN 6EOi.
51. F. Liu, Y. Tang, Z. Liu, Y. Ni, D. Tang, K. Han, and Y. Wang. Kangaroo: Lossless self-speculative decoding for accelerating llms via double early exiting. In A. Globerson, L. Mackey, D. Bel- grave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 11946–11965. Curran Associates, Inc., 2024a. doi: 10.52202/079017-0381. URL https://proceedings.neurips.cc/paper_files/paper /2024/file/16336d94a5ffca8de019087ab7fe403f-Paper-Conference.pdf.
52. F. Liu, X. Li, K. Zhao, Y. Gao, Z. Zhou, Z. Zhang, Z. Wang, W. Dou, S. Zhong, and C. Tian. Dart: Diffusion-inspired speculative decoding for fast llm inference, 2026a. URL https: //arxiv.org/abs/2601.19278.
53. H. Liu, J. Huang, Z. Jia, Y. Park, and Y.-X. Wang. Not-a-bandit: Provably no-regret drafter selection in speculative decoding for llms, 2026b. URL https://arxiv.org/abs/2510.2 0064.
54. T. Liu, Q. Lv, Y. Shen, X. Sun, and X. Sun. Talon: Confidence-aware speculative decoding with adaptive token trees. arXiv preprint arXiv:2601.07353, 2026c.
55. X. Liu, C. Daniel, L. Hu, W. Kwon, Z. Li, X. Mo, A. Cheung, Z. Deng, I. Stoica, and H. Zhang. Optimizing speculative decoding for serving large language models using goodput. arXiv e-prints, pages arXiv–2406, 2024b.
56. X. Liu, J. Park, L. Hu, W. Kwon, Z. Li, C. Zhang, K. Du, X. Mo, K. You, A. Cheung, et al. Turbospec: Closed-loop speculation control system for optimizing llm serving goodput. arXiv preprint arXiv:2406.14066, 2024c.
57. X. Ma, C. Zhou, X. Li, G. Neubig, and E. Hovy. FlowSeq: Non-autoregressive condi- tional sequence generation with generative flow. In K. Inui, J. Jiang, V. Ng, and X. Wan, editors, Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 4282–4292, Hong Kong, China, Nov. 2019. Association for Computa- tional Linguistics. doi: 10.18653/v1/D19-1437. URL https://aclanthology.org/D19-1 437/.
58. J. Mamou, O. Pereg, D. Korat, M. Berchansky, N. Timor, M. Wasserblat, and R. Schwartz. Dynamic speculation lookahead accelerates speculative decoding of large language models. In M. Rezagholizadeh, P. Passban, S. Samiee, V. Partovi Nia, Y. Cheng, Y. Deng, Q. Liu, and B. Chen, editors, Proceedings of The 4th NeurIPS Efficient Natural Language and Speech Processing Workshop, volume 262 of Proceedings of Machine Learning Research, pages 456– 467. PMLR, 14 Dec 2024. URL https://proceedings.mlr.press/v262/mamou24a.ht ml.
59. X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, Z. Zhang, R. Y. Y. Wong, A. Zhu, L. Yang, X. Shi, et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3, pages 932–949, 2024.
60. M. P. Naeini, G. Cooper, and M. Hauskrecht. Obtaining well calibrated probabilities using bayesian binning. In Proceedings of the AAAI conference on artificial intelligence, volume 29, 2015.
61. Y. Ovadia, E. Fertig, J. Ren, Z. Nado, D. Sculley, S. Nowozin, J. Dillon, B. Lakshminarayanan, and J. Snoek. Can you trust your model’s uncertainty? evaluating predictive uncertainty under dataset shift. Advances in neural information processing systems, 32, 2019.
62. L. Qian, H. Zhou, Y. Bao, M. Wang, L. Qiu, W. Zhang, Y. Yu, and L. Li. Glancing transformer for non-autoregressive neural machine translation. In C. Zong, F. Xia, W. Li, and R. Nav- igli, editors, Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pages 1993–2003, Online, Aug. 2021. Association for Computa- tional Linguistics. doi: 10.18653/v1/2021.acl-long.155. URL https://aclanthology.org /2021.acl-long.155/.
63. Y. Ren, J. Liu, X. Tan, Z. Zhao, S. Zhao, and T.-Y. Liu. A study of non-autoregressive model for sequence generation. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 149–159, 2020.
64. L. Ringel and Y. Romano. Accelerating speculative decoding with block diffusion draft trees. arXiv preprint arXiv:2604.12989, 2026.
65. R. Sadhukhan, J. Chen, Z. Chen, V. Tiwari, R. Lai, J. Shi, I. E.-H. Yen, A. May, T. Chen, and B. Chen. Magicdec: Breaking the latency-throughput tradeoff for long context generation with spec- ulative decoding. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=CS2JWaziYr.
66. C. Saharia, W. Chan, S. Saxena, and M. Norouzi. Non-autoregressive machine translation with latent alignments. In B. Webber, T. Cohn, Y. He, and Y. Liu, editors, Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 1098– 1108, Online, Nov. 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.e mnlp-main.83. URL https://aclanthology.org/2020.emnlp-main.83/.
67. J. Sandler, J. Christopher, T. Hartvigsen, and F. Fioretto. Specdiff-2: Scaling diffusion drafter alignment for faster speculative decoding. In Ninth Conference on Machine Learning and Systems, 2026. URL https://openreview.net/forum?id=o42VU86ZsV.
68. A. Saxena. Prompt lookup decoding, November 2023. URL https://github.com/apoorvu mang/prompt-lookup-decoding/.
69. C. Shao, Y. Feng, J. Zhang, F. Meng, and J. Zhou. Sequence-level training for non-autoregressive neural machine translation. Computational Linguistics, 47(4):891–925, Dec. 2021. doi: 10.116 2/coli_a_00421. URL https://aclanthology.org/2021.cl-4.29/.
70. C. Shao, Z. Ma, M. Zhang, and Y. Feng. Beyond MLE: Convex learning for text generation. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https: //openreview.net/forum?id=sla7V80uWA.
71. Y. Shen, T. Liu, X. Hu, Q. Kong, B. Zhang, J. Dai, J. Zhang, S. Ge, L. Chen, Y. Li, M. Wan, and C. Wang. Draft less, retrieve more: Hybrid tree construction for speculative decoding, 2026. URL https://arxiv.org/abs/2605.20104.
72. S. Somasundaram, A. Phukan, and A. Saxena. PLD+: Accelerating LLM inference by leveraging language model artifacts. In L. Chiruzzo, A. Ritter, and L. Wang, editors, Findings of the Association for Computational Linguistics: NAACL 2025, pages 6090–6104, Albuquerque, New Mexico, Apr. 2025. Association for Computational Linguistics. ISBN 979-8-89176-195-7. doi: 10.18653/v1/2025.findings-naacl.338. URL https://aclanthology.org/2025.find ings-naacl.338/.
73. M. Stern, N. Shazeer, and J. Uszkoreit. Blockwise parallel decoding for deep autoregressive models. In S. Bengio, H. Wallach, H. Larochelle, K. Grauman, N. Cesa-Bianchi, and R. Garnett, editors, Advances in Neural Information Processing Systems, volume 31. Curran Associates, Inc., 2018. URL https://proceedings.neurips.cc/paper_files/paper/2018/file /c4127b9194fe8562c64dc0f5bf2c93bc-Paper.pdf.
74. X. Sun, T. Ge, F. Wei, and H. Wang. Instantaneous grammatical error correction with shallow aggressive decoding. In C. Zong, F. Xia, W. Li, and R. Navigli, editors, Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pages 5937–5947, Online, Aug. 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.acl-lon g.462. URL https://aclanthology.org/2021.acl-long.462/.
75. Z. Sun, Z. Li, H. Wang, D. He, Z. Lin, and Z. Deng. Fast structured decoding for sequence models. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alché-Buc, E. Fox, and R. Garnett, editors, Advances in Neural Information Processing Systems, volume 32. Curran Associates, Inc., 2019. URL https://proceedings.neurips.cc/paper_files/paper/2019/file /74563ba21a90da13dacf2a73e3ddefa7-Paper.pdf.
76. R. Taori, I. Gulrajani, T. Zhang, Y. Dubois, X. Li, C. Guestrin, P. Liang, and T. B. Hashimoto. Stanford alpaca: An instruction-following llama model. https://github.com/tatsu-lab /stanford_alpaca, 2023.
77. S. Tiwari, T. Chugh, N. Rickert, S. Peter, R. Mahajan, and H. Shen. Cachewise: Understanding workloads and optimizing kvcache management for efficiently serving llm coding agents. arXiv preprint arXiv:2606.16824, 2026.
78. C. Wang, J. Zhang, and H. Chen. Semi-autoregressive neural machine translation. In E. Riloff, D. Chiang, J. Hockenmaier, and J. Tsujii, editors, Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pages 479–488, Brussels, Belgium, Oct.- Nov. 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1044. URL https://aclanthology.org/D18-1044/.
79. Z. Wang, D. Ma, X. Huang, D. Cai, T. Lan, J. Xu, H. Mi, X. Tang, and Y. Wang. THE END OF MANUAL DECODING: TOWARDS TRULY END-TO-END LANGUAGE MODELS. In The Fourteenth International Conference on Learning Representations, 2026. URL https: //openreview.net/forum?id=cPTgQDMD5p.
80. Z. Wen and Y. Feng. Specbound: Adaptive bounded self-speculation with layer-wise confidence calibration, 2026. URL https://arxiv.org/abs/2604.12247.
81. Z. Wen, S. Gui, and Y. Feng. Speculative decoding with ctc-based draft model for llm inference acceleration. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 92082–92100. Curran Associates, Inc., 2024. doi: 10.52202/079017-2923. URL https: //proceedings.neurips.cc/paper_files/paper/2024/file/a79054a9da91d73ed 3cb1a9e87d7cd2d-Paper-Conference.pdf.
82. M. Williams, Y. D. Kwon, R. Li, A. Kouris, and S. I. Venieris. Speculative decoding with a speculative vocabulary. arXiv preprint arXiv:2602.13836, 2026.
83. Z. Wu, Z. Zhou, A. Verma, A. Prakash, D. Rus, and B. K. H. Low. TETRIS: Optimal draft token selection for batch speculative decoding. In W. Che, J. Nabende, E. Shutova, and M. T. Pile- hvar, editors, Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 33329–33345, Vienna, Austria, July 2025. Associa- tion for Computational Linguistics. ISBN 979-8-89176-251-0. doi: 10.18653/v1/2025.acl-long. 1598. URL https://aclanthology.org/2025.acl-long.1598/.
84. H. Xia, T. Ge, P. Wang, S.-Q. Chen, F. Wei, and Z. Sui. Speculative decoding: Exploiting speculative execution for accelerating seq2seq generation. In H. Bouamor, J. Pino, and K. Bali, editors, Findings of the Association for Computational Linguistics: EMNLP 2023, pages 3909– 3925, Singapore, Dec. 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023 .findings-emnlp.257. URL https://aclanthology.org/2023.findings-emnlp.257/.
85. H. Xia, Z. Yang, Q. Dong, P. Wang, Y. Li, T. Ge, T. Liu, W. Li, and Z. Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In L.-W. Ku, A. Martins, and V. Srikumar, editors, Findings of the Association for Computational Linguistics ACL 2024, pages 7655–7671, Bangkok, Thailand and virtual meeting, Aug. 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-acl.456. URL https://aclanthology.org/2024.findings-acl.456.
86. H. Xia, Y. Li, J. Zhang, C. Du, and W. Li. SWIFT: On-the-fly self-speculative decoding for LLM in- ference acceleration. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=EKJhH5D5wA.
87. Z. Xie, Y. Wei, H. Cao, C. Zhao, C. Deng, J. Li, D. Dai, H. Gao, M. Xu, K. Yu, L. Zhao, S. Zhou, Z. Xu, Z. Zhang, W. Zeng, S. Hu, Y. Wang, J. Yuan, L. Wang, and W. Liang. mHC: Manifold- constrained hyper-connections. In Forty-third International Conference on Machine Learning, 2026. URL https://openreview.net/forum?id=mDhyxu8WRb.
88. T. Xu, E. Helenowski, K. A. Sankararaman, D. Jin, K. Peng, E. Han, S. Nie, C. Zhu, H. Zhang, W. Zhou, et al. The perfect blend: Redefining rlhf with mixture of judges. arXiv preprint arXiv:2409.20370, 2024.
89. D. Yan, W. Wang, and X. Chu. Demystifying tensor cores to optimize half-precision matrix multiply. 2020 IEEE International Parallel and Distributed Processing Symposium (IPDPS), pages 634–643, 2020. URL https://api.semanticscholar.org/CorpusID:220604999.
90. A. Yang, A. Li, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Gao, C. Huang, C. Lv, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025. Zacks917. AutoMTP_vLLM: Adapt vllm to automtp (early stop for multi-token prediction). https://github.com/Zacks917/AutoMTP_vLLM, 2026. Accessed: 2026-06-21.
91. J. Zhang, J. Wang, H. Li, L. Shou, K. Chen, G. Chen, and S. Mehrotra. Draft& verify: Lossless large language model acceleration via self-speculative decoding. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), page 11263–11282. Association for Computational Linguistics, 2024. doi: 10.18653/v1/2024.a cl-long.607. URL http://dx.doi.org/10.18653/v1/2024.acl-long.607.
92. J. Zhang, Z. Yu, S. Liu, E. J. Yu, Z. Li, D. Zhu, J. Duo, W. Xiong, Y. Song, G. Yu, J. Zhu, and S. Li. Dflare: Scaling up draft capacity for block diffusion speculative decoding, 2026a. URL https://arxiv.org/abs/2606.02091.
93. L. Zhang, X. Wang, Y. Huang, and R. Xu. Learning harmonized representations for speculative sampling, 2025. URL https://arxiv.org/abs/2408.15766.
94. S. Zhang, Y. Zhang, Z. Zhu, H. Wang, D. Ma, D. Zhang, L. Chen, and K. Yu. Pacer: Blockwise pre- verification for speculative decoding with adaptive length. arXiv preprint arXiv:2602.01274, 2026b.
95. Y. Zhang and T. Math-AI. American invitational mathematics examination (aime) 2025, 2025.
96. C. Zhao, C. Deng, C. Ruan, D. Dai, H. Gao, J. Li, L. Zhang, P. Huang, S. Zhou, S. Ma, et al. Insights into deepseek-v3: Scaling challenges and reflections on hardware for ai architectures. In Proceedings of the 52nd Annual International Symposium on Computer Architecture, pages 1731–1745, 2025a.
97. W. Zhao, T. Pan, X. Han, Y. Zhang, S. Ao, Y. Huang, K. Zhang, W. Zhao, Y. Li, J. Zhou, et al. Fr-spec: Accelerating large-vocabulary language models via frequency-ranked speculative sampling. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 3909–3921, 2025b.
98. K. Zheng, Y. Chen, H. Mao, M.-Y. Liu, J. Zhu, and Q. Zhang. Masked diffusion models are secretly time-agnostic masked models and exploit inaccurate categorical sampling. In The Thirteenth International Conference on Learning Representations, 2025. URL https://op enreview.net/forum?id=CTC7CmirNr.
99. L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. Xing, et al. Judging llm-as-a-judge with mt-bench and chatbot arena. Advances in neural information processing systems, 36:46595–46623, 2023.
100. L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng. Sglang: Efficient execution of structured language model programs. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 62557–62583. Curran Associates, Inc., 2024. doi: 10.52202/079017-2000. URL https: //proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba 1c9ac630f15dec8-Paper-Conference.pdf.
101. Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang. {DistServe}: Disaggregating prefill and decoding for goodput-optimized large language model serving. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24), pages 193–210, 2024.
102. K. Zhu, Y. Gao, Y. Zhao, L. Zhao, G. Zuo, Y. Gu, D. Xie, T. Tang, Q. Xu, Z. Ye, K. Kamahori, C.-Y. Lin, Z. Wang, S. Wang, A. Krishnamurthy, and B. Kasikci. Nanoflow: towards optimal large language model serving throughput. In Proceedings of the 19th USENIX Conference on Operating Systems Design and Implementation, OSDI ’25, USA, 2025. USENIX Association. ISBN 978-1-939133-47-2.

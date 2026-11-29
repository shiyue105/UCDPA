# UCDPA — Camera-ready 与参考文献核验报告

核验日期：2026-10-20。范围：用户上传的 `ACML.pdf`、`ACML26_Conf_Camera_Ready.zip`、`Camera-Ready Instructions ACML 2026.pdf`，及下文逐项列出的公开原始来源。

## A. 结论与交付边界

**格式编译完成，但不能将本稿标为“全部引用核验通过、无需作者确认即可提交”。** 21 条文献均定位到真实论文/出版记录；存在性不等于每个字段和每处归属都已经正确。本文 §3.2 对 COME 的具体公式归属存在不一致；另有官方作者列表/出版年份版本差异、预印本标识缺失及一项原章节页码的直接证据不足。

最终 `main.pdf` 为 **16 页，含参考文献**。使用上传官方模板中的 `jmlr.cls`，未改写类文件；设置 `\jmlrvolume{353,}`、2026 年、ACML 2026、正确 editors，并隐藏行号和页码。这里的 16 是 PDF 实际物理页数，不是隐藏页码后作出的推测。

上传 ZIP 是官方示例模板，不含 UCDPA 的原始 LaTeX。交付的 `main.tex` 是根据 `ACML.pdf` 还原的可编辑源文件，而非从原始论文工程导出的源文件。全部正文、作者信息、19 个编号公式、8 个表格、1 个算法、图题及 21 条参考文献都写在 `main.tex` 内；3 幅图作为独立 PDF 图形资源保留。没有将论文整页当作图片嵌入以冒充可编辑 LaTeX。

遵守“不修改、删除、增加文章内容”的约束，本次没有实施科学内容修正，也没有偷偷把参考文献换成另一版本。原始参考文献的文字保留；下列问题及任何建议均在独立报告中，不进入论文正文或参考文献。格式变化包括官方卷号、类文件样式、正常自动断行/分页、可编辑算法的排版及原图资源的提取。

## B. 需要作者处理的事项

### B1. 阻断项：§3.2 的 COME 公式归属不匹配

原稿第 4–5 页、§3.2、式 (1)–(2) 将如下处理归于 “Following COME”：

$$\tilde z_{ik}=\frac{z_{ik}}{\|z_i\|_2+1},\qquad e_{ik}=\exp(\operatorname{ReLU}(\tilde z_{ik}))-1.$$

实际读取的 [COME 预印本 §4.3、式 (9)](https://arxiv.org/html/2410.10894v1) 使用归一化后乘回停止梯度的 logit 范数；实际读取的 [官方 `tent_come.py`](https://github.com/BlueWhaleLab/COME/blob/main/tent_come.py) 也采用这种处理，并通过 `exp(x)` 与其和加类别数构造 belief/uncertainty。它不是把 logit 除以 `norm + 1` 后再取 `exp(ReLU(.)) - 1`。因此，文献本身真实，但它不直接支持目前式 (1)–(2) 的具体归属。

代码来源指纹：读取时 Git blob SHA 为 `9d841224784df6b57953f9e9925b790599a25db9`。核查比较的是该文件的 `dirichlet_entropy` 函数。COME 的 ICLR 2025 收录可确认；本轮未完整读取体积较大的最终 ICLR PDF，公式比对证据来自可读的 arXiv v1 与官方实现，不把两者冒称为最终 PDF 的逐页核查。

**本次推导的进一步一致性检查（不是外部论文结论）：** 严格按原稿上述式子，令 $v=\operatorname{ReLU}(z/(\|z\|_2+1))$，则 $\|v\|_2<1$ 且 $0\le v_k<1$。由凸函数弦线界 $\exp(v_k)-1\le (\mathrm e-1)v_k$ 和 Cauchy–Schwarz 不等式，可得总证据

$$E=\sum_k(\exp(v_k)-1)<(\mathrm e-1)\sqrt K.$$

取原稿 ImageNet-1k 设置 $K=1000$，由式 (3)–(4) 得

$$1-u=\frac{E}{K+E}<0.05153652.$$

再代入式 (7) 及原稿默认值 $\tau_c=0.7,\tau_u=0.3,T_c=T_u=0.1$，利用 $c\le1$，得到

$$\gamma<\sigma(3)\,\sigma((0.05153652-0.3)/0.1)<0.073294.$$

这与表 4 报告的平均路由权重 **0.7040 / 0.2692** 不能同时由上述同一组公式与默认参数产生。该推导并不证明实验伪造：可能是公式转写、证据计算实现、额外缩放或统计定义未对应。**需要作者对照实际运行代码、配置和生成表 4 的日志确认原因。** 在未取得这些材料时，不能替作者选择修改哪一处；本次也没有改变公式、数据或叙述。

### B2. 引言对 CFA / STAMP 的合并归类较宽

引言将 TTAC++、CFA、STAMP 一起用于 “Reliability-aware self-training … strong supervision”。TTAC++ 的 regularized self-training 与此直接对应；CFA 的核心是 class-conditional feature alignment；STAMP 的核心是稳定记忆中的样本选择与 self-weighted entropy minimization。后两者可以支持“可靠性相关的样本利用/适应”，但不能不加区分地等同于更强的伪标签交叉熵监督。§2.2 对各自机制的具体介绍更贴近原来源。

依据：[CFA / IJCAI](https://www.ijcai.org/proceedings/2022/141)、[STAMP / Springer](https://link.springer.com/chapter/10.1007/978-3-031-73004-7_22)、[TTAC++ 原文记录](https://arxiv.org/abs/2303.10856)。本项为引用支持范围问题，不是虚构引用。

### B3. FixMatch：官方网页与正式 PDF 作者顺序不同

当前原稿与 [NeurIPS 官方网页](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html) 一致：Sohn → Berthelot → Carlini → Zizhao Zhang → Han Zhang → Raffel → Cubuk → Kurakin → Li。

实际查看的 [正式 PDF 首页](https://papers.nips.cc/paper/2020/file/06964dce9addb1c5cb5d6e3d9838f733-Paper.pdf) 顺序是：Sohn → Berthelot → Li → Zizhao Zhang → Carlini → Cubuk → Kurakin → Han Zhang → Raffel。PDF 的部分名字展示为 Ekin D. Cubuk、Alex Kurakin、Colin Raffel；网页使用展开名字或中间名。

两处都是官方来源，不能将网页顺序直接说成“AI 虚构”。建议作者明确采用正式论文 PDF 的作者顺序或核实官方最新元数据；本次保留原稿，不自动更换姓名或排序。文献主题与伪标签引用对应。

### B4. STAMP：2024 / 2025 属于出版版本差异

[出版社页面](https://link.springer.com/chapter/10.1007/978-3-031-73004-7_22) 同时列出：ECCV 2024、首次上线 2024-11-01、页码 375–392、LNCS 15139，而 “Cite this paper” 与版权年份为 **2025**。原稿的 2024 对应会议与上线年份，不应被误报为不存在的论文。

如采用出版社当前规范引用，应统一其 2025 出版年，并同步正文作者–年份标签；会议名仍为 **ECCV 2024**。如维持会议年份口径，则应意识到与当前出版社推荐引用存在差异。本次没有在禁止改动内容的前提下擅自切换版本。

### B5. POEM：真实预印本，发表位置未写清

[arXiv:2510.03258](https://arxiv.org/abs/2510.03258) 的题名、四位作者与 2025 年份均与原稿一致。原稿只列作者、题名和年份，没有 arXiv 标识或正式出版位置。建议至少补充预印本标识；在没有正式收录证据时，不应编造会议/期刊名称。本轮未确认正式出版位置，不能把“未找到”写成“绝对没有发表”。

### B6. Platt：保留书籍版 2000，但页码的直接证据仍不足

[MIT Press 书籍页面](https://mitpress.mit.edu/9780262194488/advances-in-large-margin-classifiers/) 确认该编辑文集于 2000 年出版，四位编者与原稿一致；[原作者公开章节记录](https://www.researchgate.net/publication/2594015_Probabilistic_Outputs_for_Support_Vector_Machines_and_Comparisons_to_Regularized_Likelihood_Methods) 可确认文章存在与主题。1999 常见于早期版本，不能据此把 2000 书籍版判错。

但本次未取得出版社原章节页图来独立核实 **61–74** 的起止页。该页码与既有书目记录相容，仍不应写成“已逐页确认”。这不影响论文存在性的结论，但意味着精确页码核验未完全闭合。

## C. 21 条文献逐条核对

下面按原稿参考文献顺序列出。这里的“支持”仅指所引背景或方法描述的对应程度，不代表复现了 UCDPA 或各基线的实验。作者列表的完整原文仍保存在 `main.tex` 与 `audit/reference_audit.json`，没有只保留第一作者而丢失其他作者。

### C01. ViT — `dosovitskiy2021`

**发表位置：** ICLR 2021。

**书目核查：** 已定位；作者名单、题名、会议年份一致。

**引用对应：** 支持 §4.1 的 ViT 架构来源；不替代对本文具体预训练权重的验证。 本文引用组：20。

**证据：** [来源 1](https://arxiv.org/abs/2010.11929)；[来源 2](https://openreview.net/forum?id=YicbFdNTTy)。

### C02. MC dropout — `gal2016`

**发表位置：** ICML 2016 / PMLR 48:1050–1059。

**书目核查：** 作者、题名、卷号、页码和年份一致。

**引用对应：** 支持 §2.3 通过重复随机前向预测估计不确定性的描述。 本文引用组：13。

**证据：** [来源 1](https://proceedings.mlr.press/v48/gal16.html)。

### C03. Calibration — `guo2017`

**发表位置：** ICML 2017 / PMLR 70:1321–1330。

**书目核查：** 四位作者、题名、卷号、页码和年份一致。

**引用对应：** 支持温度缩放及 ECE/MCE 的校准背景。其不能直接在无目标标签的在线环境中拟合，是结合本文设定作出的适用性推论，不是 Guo 等人对 UCDPA 的实证结论。 本文引用组：14, 21, 22。

**证据：** [来源 1](https://proceedings.mlr.press/v70/guo17a.html)。

### C04. ImageNet-C — `hendrycks2019`

**发表位置：** ICLR 2019。

**书目核查：** 作者身份、题名和会议年份一致；Thomas G. Dietterich 的中间名首字母不改变作者身份。

**引用对应：** 支持常见图像腐蚀下的鲁棒性基准。作者的 Zenodo 分发记录明确列出 15 项标准腐蚀和 extra.tar 内的 speckle_noise、spatter、gaussian_blur、saturate；因此本文的 15+4 口径有依据，但 19 项平均不等于标准 15 项排行榜口径。 本文引用组：1, 19。

**证据：** [来源 1](https://arxiv.org/abs/1903.12261)；[来源 2](https://github.com/hendrycks/robustness)；[作者的数据分发记录](https://zenodo.org/records/2235448)。

### C05. Adam — `kingma2015`

**发表位置：** ICLR 2015。

**书目核查：** 作者、题名、会议年份匹配；2014 是预印本初始年份，不应据此把 ICLR 2015 改成 2014。

**引用对应：** 支持 Adam 优化器的来源；本文学习率数值属于作者实验设置。 本文引用组：18。

**证据：** [来源 1](https://arxiv.org/abs/1412.6980)。

### C06. CFA — `kojima2022`

**发表位置：** IJCAI 2022:1009–1016。

**书目核查：** Takeshi Kojima、Yutaka Matsuo、Yusuke Iwasawa；题名、作者顺序和页码匹配。

**引用对应：** §2.2 的 class-conditional feature alignment 描述匹配；引言将其与其他方法一起概括为限制 strong supervision 的 self-training，支持范围不够精确，见 B2。 本文引用组：4, 11。

**证据：** [来源 1](https://www.ijcai.org/proceedings/2022/141)。

### C07. Pseudo-Label — `lee2013`

**发表位置：** ICML 2013 Workshop on Challenges in Representation Learning。

**书目核查：** Dong-Hyun Lee 单作者、题名及 2013 workshop 身份可确认。原工作坊下载入口不可用，使用作者公开论文记录/副本核对；未把它写成 ICML 主会论文。

**引用对应：** 支持以模型预测产生伪标签的方法来源。不要把所有 confirmation-bias 的详细机制都归为这篇短文单独证明。 本文引用组：10。

**证据：** [来源 1](https://www.researchgate.net/publication/280581078_Pseudo-Label_The_Simple_and_Efficient_Semi-Supervised_Learning_Method_for_Deep_Neural_Networks)。

### C08. EATA — `niu2022`

**发表位置：** ICML 2022 / PMLR 162:16888–16905。

**书目核查：** 七位作者、题名、卷号、页码和年份一致。

**引用对应：** 支持可靠样本选择、避免遗忘的正则化等优化稳定性描述。 本文引用组：3, 7。

**证据：** [来源 1](https://proceedings.mlr.press/v162/niu22a.html)。

### C09. SAR — `niu2023`

**发表位置：** ICLR 2023。

**书目核查：** 作者名单、题名和会议年份匹配。

**引用对应：** 支持动态测试分布下的稳定适应、可靠熵筛选及 sharpness-aware 更新。 本文引用组：3, 7。

**证据：** [来源 1](https://arxiv.org/abs/2302.12400)；[来源 2](https://github.com/mr-eggplant/SAR)。

### C10. FOA — `niu2024`

**发表位置：** ICML 2024 / PMLR 235:38298–38315。

**书目核查：** 五位作者、题名、卷号、页码和年份一致。

**引用对应：** 支持 forward-only 优化与 prompt 搜索；不能据此推定本文表 6 的具体 FOA 数值已复现。 本文引用组：9。

**证据：** [来源 1](https://proceedings.mlr.press/v235/niu24a.html)。

### C11. Platt scaling — `platt2000`

**发表位置：** Advances in Large-Margin Classifiers / MIT Press, 2000。

**书目核查：** John C. Platt、文章题名、书名、四位编者及 2000 书籍版年份有证据。61–74 页未取得出版社原章节页图独立复验，属于尚未完全闭合的细项。

**引用对应：** 支持使用已标注样本拟合 SVM 分数到概率的映射；没有目标标签时不能直接拟合该映射的判断与本文设定相容。 本文引用组：14。

**证据：** [来源 1](https://mitpress.mit.edu/9780262194488/advances-in-large-margin-classifiers/)；[来源 2](https://www.researchgate.net/publication/2594015_Probabilistic_Outputs_for_Support_Vector_Machines_and_Comparisons_to_Regularized_Likelihood_Methods)；[来源 3](https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf)。

### C12. Evidential Deep Learning — `sensoy2018`

**发表位置：** NeurIPS 2018 / volume 31。

**书目核查：** Murat Sensoy、Lance Kaplan、Melih Kandemir；题名和年份一致。原稿使用 Lance M. Kaplan，为作者名展开差异，不是新增作者。

**引用对应：** 支持 Dirichlet 分类证据和确定性前向计算的不确定性表达；不证明本文门控规则或其校准效果。 本文引用组：12。

**证据：** [来源 1](https://papers.nips.cc/paper_files/paper/2018/hash/a981f2b708044d6fb4a71a1463242520-Abstract.html)。

### C13. FixMatch — `sohn2020`

**发表位置：** NeurIPS 2020 / volume 33。

**书目核查：** 题名、年份、作者集合一致，但官方网页与正式 PDF 的作者顺序/名字展示不同；当前原稿跟随网页，见 B3。

**引用对应：** 支持置信度筛选伪标签与一致性学习。作者排序问题不影响它与伪标签主题的对应。 本文引用组：10。

**证据：** [来源 1](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html)；[来源 2](https://papers.nips.cc/paper/2020/file/06964dce9addb1c5cb5d6e3d9838f733-Paper.pdf)。

### C14. TTAC++ — `su2024`

**发表位置：** IEEE TPAMI 46(8):5524–5540, 2024。

**书目核查：** Yongyi Su、Xun Xu、Tianrui Li、Kui Jia；题名、作者顺序及期刊出版信息对应 TTAC++，并非较早 TTAC 会议稿。

**引用对应：** 支持 anchored clustering regularized self-training，以及对错误预测累积的控制。 本文引用组：4, 11。

**证据：** [来源 1](https://arxiv.org/abs/2303.10856)；[来源 2](https://doi.org/10.1109/TPAMI.2024.3370963)；[来源 3](https://ieeexplore.ieee.org/iel7/34/10582780/10452869.pdf)。

### C15. Test-Time Training — `sun2020`

**发表位置：** ICML 2020 / PMLR 119:9229–9248。

**书目核查：** 六位作者、题名、卷号、页码和年份一致。

**引用对应：** 支持在测试数据上自监督更新、应对分布偏移的背景。该方法使用特定训练期自监督设计，不应进一步概括成任意预训练模型都无需训练期准备。 本文引用组：2。

**证据：** [来源 1](https://proceedings.mlr.press/v119/sun20b.html)。

### C16. Tent — `wang2021`

**发表位置：** ICLR 2021。

**书目核查：** Dequan Wang、Evan Shelhamer、Shaoteng Liu、Bruno Olshausen、Trevor Darrell；题名、顺序及会议年份匹配。

**引用对应：** 支持无目标标签的熵最小化及归一化仿射参数适应；本文 Tent+COME 的具体混合损失不是原 Tent 定义。 本文引用组：2, 3, 6, 17。

**证据：** [来源 1](https://arxiv.org/abs/2006.10726)；[来源 2](https://openreview.net/forum?id=uXl3bZLkr3c)。

### C17. CoTTA — `wang2022`

**发表位置：** CVPR 2022:7201–7211。

**书目核查：** Qin Wang、Olga Fink、Luc Van Gool、Dengxin Dai；作者顺序、题名和页码匹配。

**引用对应：** 支持教师/权重平均、增强一致性与参数恢复的 continual TTA 描述。 本文引用组：3, 8。

**证据：** [来源 1](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html)。

### C18. POEM — `yi2025`

**发表位置：** arXiv:2510.03258, 2025。

**书目核查：** 四位作者、题名和 2025 年份一致。原稿缺少明确的预印本标识或发表位置；本轮未取得正式会议/期刊收录证据，见 B5。

**引用对应：** 支持挖掘被阈值遗漏的可靠样本，以及额外 Adapt Branch 的描述。 本文引用组：11。

**证据：** [来源 1](https://arxiv.org/abs/2510.03258)。

### C19. STAMP — `yu2024`

**发表位置：** ECCV 2024, pp.375–392 / LNCS 15139。

**书目核查：** 四位作者、题名和页码一致。首次上线年份 2024 与出版社推荐引用/版权年份 2025 不同，见 B4。

**引用对应：** §2.2 的稳定记忆回放和样本选择描述匹配；引言泛化为 strong supervision/self-training 的说法需要更精确，见 B2。 本文引用组：4, 11。

**证据：** [来源 1](https://link.springer.com/chapter/10.1007/978-3-031-73004-7_22)；[来源 2](https://arxiv.org/abs/2407.15773)。

### C20. MEMO — `zhang2022`

**发表位置：** NeurIPS 2022 / volume 35。

**书目核查：** Marvin Zhang、Sergey Levine、Chelsea Finn；题名、作者顺序、年份一致。

**引用对应：** 支持对增强视图预测求平均并最小化边缘熵的说明。 本文引用组：3, 11。

**证据：** [来源 1](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fc28053a08f59fccb48b11f2e31e81c7-Abstract-Conference.html)。

### C21. COME — `zhang2025`

**发表位置：** ICLR 2025。

**书目核查：** 五位作者、题名和 ICLR 2025 身份可确认；题名中的 adaption 是来源原拼写，不应擅自改成 adaptation。

**引用对应：** 一般 opinion entropy 与保守不确定性描述有依据；§3.2 式(1)–(2) 以 Following COME 归属的具体转换不匹配公开论文/官方代码，是本报告的阻断项 B1。 本文引用组：5, 15, 16, 17。

**证据：** [来源 1](https://openreview.net/forum?id=506BjJ1ziZ)；[来源 2](https://arxiv.org/html/2410.10894v1)；[来源 3](https://github.com/BlueWhaleLab/COME/blob/main/tent_come.py)。

## D. 全部正文 citation 的连通性与上下文

在可编辑源文件中检出 **22 处引用命令、21 个唯一文献键**。每个键都有且只有一个 `\bibitem`；没有未定义 citation，也没有完全未引用的 bibliography 条目。多篇文献合并在同一 `\citet{...}` 中按一组计数，不将 22 误称为论文数。

`audit/citation_calls.json` 保存每组引用的节名、`main.tex` 行号、全部键和所在段落。逐组判断：1–3、5–9、11–15、18–22 的主要背景/方法对应有来源支持，且须遵守逐条表中的适用性限定；第 4 组为 B2 的合并归类问题；第 10 组足以支持伪标签来源，但“早期错误被放大”不应视为两篇被引论文各自单独证明；第 16 组是 B1 的具体公式归属问题；第 17 组的 opinion-entropy 原则有来源，但本文沿用的 opinion 构造仍受 B1 影响。

编译器能证明引用键可解析，不能证明对应句子的学术归属正确；因此，本报告将技术连通性和语义支持分开。

## E. 内容保留与编译验收

1. 原稿和输出 PDF 均为 16 页。最终编译使用 pdfLaTeX 连续两轮；最终日志无未定义引用、无 LaTeX Warning、无 Overfull box。
2. 正文区与参考文献的数字词元多重集完全一致，覆盖数据表、图中可提取数字、参数及出版页码。该检查不是独立实验复现，也不等于逐字符 PDF 二进制相同。
3. 原稿与输出的参考文献按顺序提取，进行 Unicode/连字符/空白规范化后，字母数字串完全一致。
4. 正文英文词元差异经核查来自数学符号的 PDF 字体映射（求和、根号、波浪号等）及原稿跨页浮动图打断 fixed-routing 的文本提取顺序；没有据此将公式或句子重写。已查看输出所有页面的渲染总览，并放大检查首页、公式页和参考文献页。不能把这些检查宣称为原始 LaTeX 字节比较，因为原始源文件未上传。
5. 三幅图从输入 PDF 的原始 Form XObject 提取；内容流未重绘，保留原矢量内容与图内文字。因此，原图里已有的拼写、图例和数值也原样保留。图形内已有 Type 3 字体保留且嵌入；未附带独立字体文件。
6. 未修改文章结论、实验结果、作者顺序、机构、邮箱或致谢。官方类文件、排版自动换行及卷号更新造成页内位置变化，属于格式变化。

另外，在不带任何 .aux/.out 缓存的独立目录执行 `build.sh` 冷启动重编译，仍得到 16 页；全部 16 页在同一渲染器下的像素结果与交付 PDF 一致。

机器可读检查见 `audit/validation.json`；实际编译日志见 `audit/build.log`；重编译记录见 `audit/clean_rebuild.txt`。这些验收覆盖格式、完整性与本报告列出的引用核查，不保证会议的 AI 检测结果、录用决定或作者实验的可复现性。

## F. 提交前必须确认

本轮交付的是 **内容保留、格式编译完成的候选终稿**。在解决 B1 前，不建议把它当作全部核验通过的终稿直接提交。作者应先核对 UCDPA 实际代码和表 4 的生成配置，再决定需要修正的是公式、归属说明还是其他记录；不能为了通过核查而没有依据地改表或改文。其后再决定 FixMatch 的作者顺序、STAMP 的出版年份口径以及 POEM 标识，并在任何内容变更后重新编译检查 16 页上限。

所有建议均留在独立报告中，未加入论文。

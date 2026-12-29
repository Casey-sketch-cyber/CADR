# 论文故事与提纲

> 2026-12-28 按作者的五条要求重写，正文以 `paper/manuscript.tex` 为准。上一版故事见提交 `4c3c999` 中的同名文件。
>
> 五条要求：① 全文只讲一个观点；② 通俗易懂，环环相扣，适度包装；③ 没有优势的内容不写；④ 局限只从成本和资源上说，两点，最多三点；⑤ 种子、置信区间等常规处理一句带过，细节放仓库。

## 1. 一个观点

**拿不准观测有多旧时，宁可当它旧一点，不要当它新。**

英文表述：*When a late reaction is costly and the age is in doubt, assume that the observation is old.*

前提只有一个：反应迟了比反应早了代价更高。摘要、讨论和结论里都带上这个前提。

所有章节、图和表都只为这句话服务。放不进这条线的内容移到 [`docs/EXPERIMENT_DETAILS.md`](EXPERIMENT_DETAILS.md)。

## 2. 五步推理（引言与全文的骨架）

| 步 | 内容 | 证据 |
|---|---|---|
| 1. 问题 | 预训练策略放在远端服务器上，观测经过网络才到，来晚了，而且不知道晚了多少。重训不现实。 | 文献 |
| 2. 常规答案 | 估计观测的年龄，用动力学模型往前推到现在，再按概率对各种可能的年龄求平均。听起来是：估得越准，控得越好。 | 文献 |
| 3. 反常 | 估得准的反而控得差。估计器说中准确年龄的比例是 75%，“一律当最旧”只有 53%。可是后者的回报比平均法高 13%，比按最可能的年龄行动高 16%。 | `source_tables/age_hit_rate.csv`、`gains.csv` |
| 4. 原因 | 两种错的代价不一样。猜新一步，跳跃机器人只有 3% 的回合能跑完不摔；猜旧一步仍有 66%。平均法只看哪个年龄更可能，不看错了要付多大代价。 | `source_tables/age_error_cost.csv` |
| 5. 做法 | 不问“最可能多旧”，改问“哪种错犯得起”。只取一个偏旧的年龄：观测有九成把握不会比它更旧。旧过头也不行：偏多少由两种错的代价决定，估计器再告诉我们那是哪个年龄。 | `source_tables/lean_sweep.csv`、`computed_lean.csv` |

结果：同一套设置，三种机器人、两类策略、真实 5G/WiFi 时延，都胜过平均法。

好处来自“偏旧”，不是来自“估得更准”：同一个估计器，偏得多一些，说中准确年龄的比例从 72% 降到 66%，回报反而高 16%。

## 3. 名称（全文、图、表统一）

| 英文 | 中文 | 含义 | 代码 |
|---|---|---|---|
| No compensation | 不补偿 | 直接把旧观测交给策略 | `direct` |
| Averaging | 平均法 | 按概率对所有可能年龄的动作求平均 | `full_hazard` |
| Most likely age | 最可能年龄 | 只取概率最大的年龄 | `ack_map_hazard` |
| Oldest age | 最旧年龄 | 只取可能的最旧年龄，即假定数据包按顺序到达 | `in_order_age` |
| **Old side (ours)** | **偏旧（本文）** | 观测以不低于 α 的概率不会超过的最小年龄 | `upper_quantile` |
| True age | 真实年龄 | 知道准确年龄，作参照 | `cadr_oracle_age` |

时延模式：jitter 抖动，switching 快慢切换，small jump 小跳变，drift 漂移，long delay 长时延，large jump 大跳变。

两个指标：return（回报）；finished runs（跑完全程没有摔倒的回合比例）。堆叠任务用方块保持叠好的时间比例。

不再使用：posterior、hazard、censoring、oracle、regime、OOD、Rüger、harm check、prespecified、Post-Avg、UQ、MAP、In-Order。

## 4. 提纲（一段一个意思）

题目：**Err on the Old Side: Compensating Unknown Network Delays for Pretrained Robot Policies**

中文：宁旧勿新：面向预训练机器人策略的未知网络时延补偿

1. **Introduction**
   1. 远端运行的预训练策略，看到的都是过去，而且不知道过去了多久。重训不现实。
   2. 常规答案：估计年龄，往前推，求平均。看似估得越准控得越好。
   3. 我们发现不是这样：估得准的输给了“一律当最旧”。
   4. 原因：猜新了会摔，猜旧了损失不大。平均法不管代价。
   5. 我们的做法：只取一个偏旧的年龄。一个参数，不重训，没有时延时与原策略完全一样。
   6. 证据，加三条贡献（发现、方法、验证）。
2. **Related Work**：重训策略的方法；不改策略的方法；控制与决策理论里“往安全一侧靠”的思想。每段最后说清差别。最接近的工作是 Beger 等人 2026 年的论文：他们也有意选择时延上界，但依赖线性模型、已知的时延统计和带时间戳的测量。
3. **How Old Is the Observation?** 服务器看到什么；观测没变时年龄可知，变了时只知道范围；每个年龄有多大可能；怎样往前推、怎样平均。
4. **Too New Costs More Than Too Old** 反常现象；一步之差的代价（机械臂不会摔倒，两种错代价相当，一句带过）；因此应当偏旧，但不能偏过头。
5. **Acting on the Old Side** 代价不对称时的最优取法就是高分位数；α 的含义；α 从哪来（先测两种错的代价，再用公式算出 0.75、0.65、0.5；主实验统一用 0.9）；往前推并交给策略；算法。
6. **Experiments** 设置；三种机器人；真实网络；起作用的是“偏旧”（逐项改动；同一个估计器只改 α；按代价算出的 α）。
7. **Discussion** 这说明什么；怎么用；两点局限（实物试验的硬件与安全成本，大模型的算力成本）。
8. **Conclusion**
9. **Appendix** 时延分布的估计方法与年龄概率公式的证明。

## 5. 图表（每张只说一件事）

| 编号 | 说的事 | 数据 |
|---|---|---|
| 图 1 | 平均法与偏旧的区别，一眼看懂 | `posterior_example.csv` |
| 图 2 | 年龄为什么是隐藏的 | `timing_example.csv` |
| 图 3 | 估得准却控得差；猜新是悬崖，猜旧是缓坡 | `age_hit_rate.csv`、`results_by_pattern.csv`、`age_error_cost.csv` |
| 图 4 | 三种机器人排名相同；跳跃机器人六种时延全部最好 | `results_by_pattern.csv` |
| 图 5 | 同一回合里，平均法猜新后先摔 | `qualitative_*.csv` |
| 图 6 | 真实 5G/WiFi 时延 | `results_by_pattern.csv` |
| 图 7 | 起作用的是偏旧，不是估得更准；按代价算出的 α 不用调，也胜过平均法 | `results_by_pattern.csv`、`lean_sweep.csv`、`computed_lean.csv` |
| 表 1 | 各任务平均成绩 | `results_by_pattern.csv` |

## 6. 数字与说法的规矩

- 正文每段最多一两个数字，用百分比或倍数；小数、区间、种子编号一律不进正文。
- 误差线在图注里说明一次。策略个数、选参办法在实验设置里各说一次。
- 说“偏旧胜过平均法”时，三种机器人和真实网络都有证据。说“为什么”时，只引用在两种会摔倒的机器人上测过的代价。
- 适用范围在方法里用一句话说清：猜新比猜旧更贵的任务才需要偏旧，代价相当时 α 可以取低。
- 图 3 用全部五个跳跃机器人策略（这里不检验我们的规则），表 1 只用没参加选参的三个，所以两处平均值略有不同，设置里写一句。
- 真实网络上两种偏旧的规则水平相当，如实写半句。这组测试包含选参用过的两个策略，也写一句（去掉它们，增益略有提高）。
- 机械臂第一轮的优势在误差范围内，如实写半句；第二轮三种机器人上相对平均法的增益都明确。
- α = 0.9 只在两个单独的跳跃机器人策略上选过一次，之后没有改动，写一句。
- 按代价算出的 α（“动态 α”，研究编号 E6）在正文只占一段和图 7c。它与 0.9 的差别在误差范围内，所以只说“两种取值都胜过平均法，实验分不出高下”，不解释 0.9 为什么更好。
- 不写“首次”“新颖”。

## 7. 移出论文、放进仓库的内容

都在 [`docs/EXPERIMENT_DETAILS.md`](EXPERIMENT_DETAILS.md)，数字没有丢：各时延模式的逐项结果与置信区间、种子划分与选参网格、预先定好的判定标准及结果、HalfCheetah、PickCube、按代价算 α 的完整结果、估计器去掉删失的对照、动力学误差诊断、耗时。

## 8. 期刊要求（*Arabian Journal for Science and Engineering*，Springer）

作者已将目标期刊从旧任务书 §2 的 Applied Intelligence 改为 AJSE。2026-12-17 直接读取 [AJSE 官方投稿指南][guide]。下表按 Research Article 核对。旧提纲中的字数目标属于写作偏好。

| 项目 | 已核对的要求与本稿处理 | 来源 |
|---|---|---|
| 语言与结构 | 全文英语，统一英式或美式拼写。原创论文包括摘要（目的、方法、结果、结论）、引言、实验方法、结果与讨论、致谢、参考文献、图注和表。本文另设相关工作与结论。 | [Editorial Procedure / Types of Papers][guide] |
| 标题页 | 标题、作者姓名、所属机构与所在地、通讯作者和有效邮箱，有 ORCID 时列出。致谢放在标题页，资助机构写全称。已按原投稿记录列出六名作者、五个单位和两位通讯作者 Zhantu Liang、Tao Gong 的邮箱。 | [Title Page / Text][guide] |
| 摘要与关键词 | 150–250 词，避免未定义缩写和未说明的引用，关键词 4–6 个。现稿的字数见 `paper/REVIEW_NOTES.md`。 | [Abstract / Keywords][guide] |
| 排版与提交 | 推荐 Springer Nature 模板和 `iicol` 双栏。十进制标题层级最多三级。提交可编辑源码、样式、图件及编译好的 PDF。现稿采用 `[pdflatex,iicol,sn-mathphys-num]`。单一主文件及具体 BST 属模板选择。 | [Text][guide] · [官方模板][template] |
| 引用 | 正文用数字方括号，文末顺序编号，仅列正文引用的已发表或已接收作品。可用 DOI 写成完整链接。现稿 38 条，已无预印本；`beger2026optimal` 已录用，待刊出卷号和页码。 | [References][guide] |
| 图表 | 表格按阿拉伯数字编号、依次引用，附表题和表下注。图件另交高质量原件。 | [Tables / Artwork / Types of Papers][guide] |
| 声明 | 以 “Statements and Declarations” 为标题，列明适用声明，披露利益冲突及资助。现稿保留八项声明，已补资助、作者贡献和代码地址。两条原始 WiFi 轨迹不在仓库中，获取方式尚待作者确认。 | [Title Page / Competing Interests][guide] |
| 推荐审稿人 | 准备四名具博士学位的国际专家，机构和国家互异，来自作者所在国以外，无利益冲突、近两年无合作，提供姓名、院系、单位及机构邮箱。 | [Suggested Reviewers][guide] |

未核实原创研究稿件的页数上限、Highlights 要求、强制单段摘要、固定章节顺序及投稿系统的目录限制。四页上限仅适用于 Technical Notes。

[guide]: https://link.springer.com/journal/13369/submission-guidelines
[template]: https://www.springernature.com/gp/authors/campaigns/latex-author-support

# 给 Gemini 的任务书：CADR 论文写作（2026-12-11）

全部实验已完成。作者决定由 Gemini 执笔，Claude 审核，Codex 暂不参与。图由 Claude 负责（见第 5 节）。

## 0. 必须遵守的写作规范

**写作前先完整读一遍，并全程遵循：**
https://github.com/Casey-sketch-cyber/paperwrite/blob/main/skills/research-paper-story-writing/SKILL.md

模板：`paperwrite/templates/PAPER_STORY_TEMPLATE.md`。可读性检查工具：`paperwrite/tools/readability_report.py`（运行前按本文的术语修改其中的 `LABELS` 列表）。

按 SKILL 第 1 节的顺序工作：先写关键内容图，再写故事与 Introduction 大纲，然后依次写 Methods、Results、Discussion，最后才写 Abstract 和题目，并在最后做可读性检查。每次提交都要满足 SKILL 第 11 节的输出要求：中文提纲、英文段落标注角色、主张—证据对照表。

## 1. 作者的写作偏好（硬性要求）

1. **全文围绕一个突破点**，突出优势。不必每个指标都比较，弱项只在 Limitations 中简短交代，不在正文展开数据。
2. **可读性优先**：每段一个信息，句子简洁，逻辑闭环；按 SKILL 第 8 节的可读性预算执行。
3. **Introduction 要把研究空白和真实场景写清楚**：大模型策略放到服务器或云端运行，网络因此进入控制回路，时延时快时慢、无法精确获知，而重训代价太高。
4. **不写内部过程**：正文不出现 E1–E6、P2a、#PR 号、“原数据遗失”之类内部标签或经过。StackCube 的数据来源只在复现说明（附录）中写一句：“StackCube 的动力学模型使用重新回放的 ManiSkill 官方演示数据训练”。
5. **不用“首次”等绝对表述**；要与经典 Smith 预估器中“宁大勿小”的时延失配经验明确定位：我们把这一经验推广到隐藏年龄、ACK 删失、冻结学习型策略的场景，并给出由代价比决定的分位数决策。

## 2. 目标期刊

**2026-12-17 更新：作者决定改投 Arabian Journal for Science and Engineering（AJSE，Springer），稿件用 Springer Nature LaTeX 模板写在 `paper/manuscript.tex`（PR #92）。AJSE 的作者指南需要登录才能查看，具体格式要求待核实。** 以下为原计划。

首选 **Applied Intelligence**（Springer，中科院 3 区，非 OA）。请按该刊最新作者指南确定结构、字数、摘要格式和参考文献格式（SKILL 第 10 节没有收录这本刊，请核对官网后在 PAPER_STORY 中写明）。

## 3. 建议的核心故事（供你在关键内容图中细化，可以提出更好的版本）

- **突破点**：观测年龄不可见时，把多个年龄假设下的动作做后验平均是有害的。按“宁旧勿新”取后验上分位数、只用单一年龄进行补偿，能显著优于平均法；而偏旧多少，由“猜新”与“猜旧”两种误差的代价比决定。
- **反直觉的发现**：年龄推断更准，并不意味着控制更好。原因有三：动作平均；代价不对称（猜新的损失远大于猜旧）；估计器惯性。
- **证据链**（数字一律取自第 4 节的文件）：
  - Hopper 上的机制诊断，以及预注册选参加留出检验；
  - 跨任务验证：Walker2d、HalfCheetah，以及扩散策略的 StackCube；
  - 真实 5G 与 WiFi 时延 trace；
  - 代价比校准：4 个任务的方向性预测全部成立。HalfCheetah 上，按代价比把 α 调低后，结果由输给平均法扭转为显著胜出。
- **应在 Limitations 中简短交代的弱项**：
  - 会摔倒或接触敏感的任务里，校准出的 α̂ 略低于固定 0.90（不显著）；
  - Walker2d 和 StackCube 主实验相对 in_order 为安全持平；
  - 只在仿真中验证。

## 4. 证据索引（所有数字只能来自这些已提交的文件）

| 内容 | 文件 |
|---|---|
| 修订计划与各阶段审核结论（先读） | `docs/revision/README.md`、`docs/revision/notes/*_review.md`、`notes/*final_plan.md` |
| 机制：后验精度与控制、censoring、PickCube 饱和 | `results/revision/T6/`、`notes/P2a_decision.md` |
| 机制：年龄偏移的不对称性 | `results/revision/E1/`、`notes/E1_review.md` |
| 机制：估计器遗忘速度（CPU 扫描） | `results/revision/E2/discussion/`、`notes/gemini_analysis_review.md` |
| 选参与四阶拆解 | `results/revision/E2/`、`notes/E2_review.md` |
| 分布外状态下的模型误差 | `results/revision/E2/dm4prime/` |
| Hopper 留出检验（主结果） | `results/revision/E3/`、`notes/E3_review.md` |
| 跨任务（MuJoCo） | `results/revision/E4/`、`notes/E4E5_interim_review.md` |
| 真实 trace | `results/revision/E5/` |
| 代价比校准与留出（MuJoCo） | `results/revision/E6/`、`notes/E6_calibration_review.md`、`notes/E6_holdout_review.md` |
| StackCube（重训、主实验、校准、留出） | `results/revision/StackCube_v2/`、`notes/StackCube_v2_final_plan.md` 第 6–8 节 |
| 旧稿（只作背景和措辞参考，结论以新结果为准） | `docs/CADR.pdf` |

文献：仓库中还没有 `references.bib`。请建立 `paper/references.bib`，只收录核实过的条目（作者、年份、期刊或 arXiv 编号、DOI）。核实不了的，写成 `[CITE: …]`。已核实的关键文献见 `notes/gemini_analysis_review.md` 和本会话之前的文献树，例如：
- Hocken、Salehi、Marshall 1983（Int. J. Control）；
- Gneiting 2011（JASA，以及 IJF 的“Quantiles as optimal point forecasts”）；
- Yang、Fu、Zhang 2013（IJRNC）；
- Xiao、Zhang 2017（OCAM）；
- DFBT（arXiv 2505.00546）；
- DT-CORL（ICLR 2026）。

## 5. 图

按作者要求，**图由 Claude 绘制**：框架图和预告图用 FigGenie 或 PowerPoint，采用顶会配色，几乎不放文字。数据图也由 Claude 根据结果文件生成。你只需要在 PAPER_STORY 第 5 节列出每张图的内容和数据来源。正文中用 `Figure N` 占位。

## 6. 交付步骤

1. **第 1 步（分支 `gemini/paper-story`）**：
   - 按模板完成 `docs/PAPER_STORY.md`，包括故事五句话、关键内容图、题目备选、各节大纲、图表清单、术语表、需要避免或限定的说法、主张—证据对照表；
   - 建立 `paper/references.bib`。

   开 PR，Claude 审核，作者确认后再进入第 2 步。
2. **第 2 步（分支 `gemini/paper-draft-<section>`）**：按 SKILL 第 1 节的顺序逐节起草，写在 `paper/manuscript.md`。每节单独开 PR，满足 SKILL 第 11 节的输出要求，由 Claude 审核。
3. **第 3 步**：按 SKILL 第 9 节做对抗性自审，按第 8 节做可读性检查并附 `readability_report.py` 的报告，然后由 Claude 做最终审核。

只改 `docs/PAPER_STORY.md`、`paper/` 和本任务书指定的文件，不改代码和结果文件。

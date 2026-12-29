# Review notes for the AJSE manuscript

> Working notes for the authors and reviewers in this repository. Not part of the submission.
> The notes on the previous version are in this file at commit `4c3c999`.

- **Journal**: *Arabian Journal for Science and Engineering* (Springer, journal 13369)
- **Manuscript**: `paper/manuscript.tex`, one file, Springer Nature template v12 (`sn-jnl.cls` 3.1, two columns)
- **Story and outline** (Chinese): [`docs/PAPER_STORY.md`](../docs/PAPER_STORY.md)
- **Everything left out of the paper**: [`docs/EXPERIMENT_DETAILS.md`](../docs/EXPERIMENT_DETAILS.md)

## 1. What changed in this version

The lead author asked for five things on 2026-12-28.

| Request | What was done |
|---|---|
| One viewpoint | The whole paper argues one sentence: when a late reaction is costly and the age of an observation is uncertain, err on the old side. Every figure and table supports it. |
| Easy to read, one step leading to the next | New structure: the usual answer, why it fails, what the two mistakes cost, the rule, the tests. Own terms are plain words (too new, too old, averaging, old side). |
| Leave out what shows no advantage | HalfCheetah, PickCube, the criteria fixed before the runs and the component study without a gain moved to `docs/EXPERIMENT_DETAILS.md`. That file reports them in full, including the criteria that were not met. |
| Two or three limitations, about cost | Two: hardware and safety cost of physical runs, computing budget. |
| No seeds or intervals in the text | One sentence in the setup and one in a caption. All values are in the details document. |

| Measure | Previous version | This version |
|---|---:|---:|
| Pages, pdfLaTeX | 28 | 14 |
| Words, main text | 6,088 | 4,432 |
| Numbers per 100 words, main text | 2.5 | 1.0 |
| Highest value in a results section | 5.6 | 3.8 |
| Mean sentence length, results sections | 16–19 | 14 |
| Figures / tables | 8 / 12 | 7 / 1 |

Counts exclude floats, displayed equations, citations, declarations and appendices.

## 2. Proof

| Check (2026-12-28) | Result |
|---|---|
| pdfLaTeX, BibTeX, two further pdfLaTeX passes | 14 pages, no errors, no undefined citation or reference, no overfull box |
| Abstract | 247 words (AJSE asks for 150–250), no citation, 5 keywords |
| Floats | Fig. 1 p. 3; Figs. 2 and 3 p. 5; Algorithm 1 p. 6; Fig. 4 and Table 1 p. 7; Figs. 5 and 6 p. 9; Fig. 7 p. 10 |
| References | 38 entries, all cited, no preprint |

## 3. Claims and evidence

| Claim | Evidence | Strength |
|---|---|---|
| The better guess about the age gives worse control | `source_tables/age_hit_rate.csv` (75% against 53% exact), `gains.csv` (`hopper_all_policies`: oldest age +16% over acting on the most likely age and +13% over averaging) | Hopper, five policies, six delay patterns, the same estimator in both parts. Both intervals exclude zero. Table 1 uses the three policies that took no part in the choice of α, so its averages differ slightly (oldest age +16% over averaging). Section 6.1 says so. |
| Too new costs more than too old | `age_error_cost.csv` | Hopper and Walker2d. On StackCube both cost the same, and the text says so. On HalfCheetah, which is not in the paper, too old costs more. The abstract, the discussion and the conclusion therefore tie the advice to a costly late reaction. |
| The old side beats averaging on three robots | `results_by_pattern.csv`, `gains.csv` | Hopper +25% and Walker2d +6%: intervals exclude zero. StackCube +10%: the interval of the first evaluation includes zero (+2.1 points [−2.5, 6.5]), that of the second does not (+4.8 [1.7, 8.0]). Section 6.2 says both. |
| The gain holds on recorded networks | `gains.csv` (`networks_recorded`, `networks_x4`) | +12% and +45%, both intervals exclude zero. The oldest-age rule does equally well there, and the text says so. Two of the five policies were used to choose α. Without them the gains are +13% and +46%. |
| The gain comes from the leaning | `results_by_pattern.csv` (Fig. 7a), `lean_sweep.csv` (Fig. 7b) | Same estimator, only α changes: exact guesses 72% to 66%, return +16%. |
| The measured costs already give a good α | `computed_lean.csv` (Fig. 7c) | +9 to +13% over averaging, all three intervals exclude zero. The difference to α = 0.9 lies within the uncertainty, so the text says that the runs cannot tell the two apart. |

## 4. Bibliography

The 30 entries kept from the previous version were checked then against Crossref, arXiv, DBLP, PMLR and OpenReview. Changes in this version:

| Entry | Change | Source |
|---|---|---|
| `beger2026optimal` | New, the closest work. Accepted at the 23rd IFAC World Congress, to appear in IFAC-PapersOnLine. Add volume and pages when they are out. | [arXiv:2512.11492](https://arxiv.org/abs/2512.11492) |
| `elmachtoub2022smart`, `lambert2020objective` | New, on prediction accuracy against decision quality | [Management Science](https://doi.org/10.1287/mnsc.2020.3922), [PMLR 120](https://proceedings.mlr.press/v120/lambert20a.html) |
| `lee2026conservative` | Was a preprint, now Neural Networks 199, 108645 | [DOI](https://doi.org/10.1016/j.neunet.2026.108645) |
| `georges2006upper` | Was a preprint, now IFAC Proceedings Volumes 39(3), 107–112 | [DOI](https://doi.org/10.3182/20060517-3-FR-2903.00066) |
| `wafi2024smith` | Was a preprint, now ACC 2024, 4149–4154 | [DOI](https://doi.org/10.23919/ACC60939.2024.10644470) |
| `holm1979simple`, `ruger1978maximale`, `yates2021aoi` | Removed with the passages that used them | |
| `behnke2004latency`, `walsh2009learning` | New, in place of the preprint `mednikov2026ddc`. Both predict the present state with a learned model, so that the controller can act as if there were no delay. | [LNCS 3020](https://doi.org/10.1007/978-3-540-25940-4_70), [AAMAS 18(1)](https://doi.org/10.1007/s10458-008-9056-7) |
| `younis2024minari` | The archived release of Minari, in place of the preprint `younis2026minari`. Minari is where the Hopper and Walker2d data come from, so no other paper can stand in for it. The record is version 0.5.0. The experiments used 0.5.3, which has no DOI of its own. | [Zenodo](https://doi.org/10.5281/zenodo.13767625) |

The descriptions of five works were checked against their text or abstract and corrected:

| Entry | What the paper now says |
|---|---|
| `schenato2007foundations` | Acting on the average is optimal for linear systems with quadratic costs and acknowledged packets. |
| `yang2014optimal`, `liang2017linear` | They minimize the squared error of the estimated state. They do not average over possible delays. |
| `hocken1983mismatch` | A deliberate overestimate or underestimate of the dead time can improve performance, depending on the plant. The earlier text spoke of stability. |
| `black2025rtc` | It plans for the longest delay measured recently (`d = max(Q)` in its Algorithm 1). |

AJSE lists only published or accepted work. `beger2026optimal` is accepted and waits for its volume and pages. `behnke2004latency` was read in full. `walsh2009learning` was checked through its abstract and two later papers that describe its method ([ICLR 2021](https://arxiv.org/abs/2101.11992), [ICAPS 2024](https://arxiv.org/abs/2402.00313)). `smith1957closer` has no DOI and was checked through a secondary source.

## 5. Numbers

- `tests/test_paper_tables.py` ties Table 1, every percentage and every number word in the running text, the rankings and the runtime to the result files. It fails if a percentage in the text is not covered. It also checks the abstract length, the references and a list of internal labels that must not appear.
- `tests/test_paper_figure_data.py` ties the tables behind the figures to the published results, and the episode of Fig. 5 to its trace.
- `docs/EXPERIMENT_DETAILS.md` is generated by `scripts/revision/write_experiment_details.py`. With `--check` the script reports whether its tables are up to date, and a test runs this check.
- Percentages are rounded half up. Relative gains use the unrounded means.
- A fixed age error cannot push the age below zero. On Hopper under drift, about half of the steps with an error on the new side therefore had no error. The caption of Fig. 3 says so. The effect works against our claim.
- Lost WiFi probes count as the longest delay (19% of the steps of the WiFi link to the internet). Section 6.1 says so.

## 6. Figures

Paths are relative to `paper/figures/`.

| Fig. | File | Message | Data |
|---|---|---|---|
| 1 | `fig1_framework.pdf` | Average over ages, or act on one age on the old side | `posterior_example.csv`, renders in `assets/` |
| 2 | `fig2_timing.pdf` | Why the age is hidden | `timing_example.csv`, StackCube render |
| 3 | `fig3_cost.pdf` | A better guess, worse control; one step too new against one step too old | `age_hit_rate.csv`, `gains.csv`, `results_by_pattern.csv`, `age_error_cost.csv` |
| 4 | `fig4_robots.pdf` | The same order on three robots; best under all six patterns on Hopper | `results_by_pattern.csv`, `assets/portraits/` |
| 5 | `fig5_episode.pdf` | One run: averaging acts on ages that are too new and falls first | `qualitative_*.csv`, `assets/qualitative/` |
| 6 | `fig6_networks.pdf` | Recorded 5G and WiFi delays | `results_by_pattern.csv` |
| 7 | `fig7_ablation.pdf` | The leaning brings the gain, and the measured costs give a good α | `results_by_pattern.csv`, `lean_sweep.csv`, `computed_lean.csv` |

- **Rebuild.** Figs. 3–7: `python paper/figures/src/make_data_figures.py [fig3 ...]` (needs matplotlib and Arial). Figs. 1 and 2: `src/fig1/build_fig1.py` and `src/fig2/build_fig2.py` (need FigGenie), which also write the editable `.pptx`. Tables: `src/prepare_figure_data.py`. Renders: [`src/assets/README.md`](figures/src/assets/README.md).
- **Episode of Fig. 5.** The rule was fixed before any pose was rendered: rank the 60 replayed pairs by the gain over averaging and take the lower median. Do not swap it for a more favourable run.
- Each method keeps one colour in all figures. Bar axes start at zero. In the charts with four bars per group, averaging has diagonal lines and the oldest age has dots, so the figures can be read in greyscale. Letters are 8 pt or larger in Figs. 3–7.

## 7. Questions a reviewer may ask

| Question | Answer in the paper |
|---|---|
| Is this only α = 0.9? | Section 5 derives α from the costs of the two mistakes. The computed values beat averaging without tuning (Section 6.4). |
| Why not always assume the oldest age? | It ties with the rule on the recorded networks, where packets seldom overtake one another. With overtaking it is 8% behind on Hopper, and an age two steps too old makes the robot fall (Section 4). |
| Why lean on the arm, where both mistakes cost the same? | So that one setting serves all robots. Leaning to 0.9 brought no measurable loss there: +1.8 points [−2.0, 5.6] against the computed α = 0.5 (Section 6.4). |
| Is averaging handicapped by its longer memory? | The second evaluation also gives it the short memory. The old side stays first on all three robots (Section 6.2). |
| How does this differ from choosing a delay bound in networked control? | That work needs a linear model, known delay statistics and time stamps (Section 2). |
| Why no physical robot? | Cost, stated as the first limitation (Section 7). |
| How large is the gain outside Hopper? | 6% and 10%, with a second evaluation in which the gain is clear on every robot. The text says that these margins are smaller (Section 6.2). |
| When does the rule not help? | When a late reaction does not cost more than an early one. Then Eq. (5) gives a smaller α (Sections 5 and 7). |

## 8. For the authors before submission

1. Say how readers can obtain the two WiFi traces. The repository holds only aggregate results and manifests.
2. Name four suggested reviewers: PhD, different institutions and countries, outside the authors' country, no joint work in the last two years. Do not list them in this public repository.
3. Add the ORCIDs of the authors who have one. The guide asks for them only "if available". Confirm that the CRediT roles and the funding still apply to this version.
4. Check the limits of the submission system for pages and files. The guide states no page limit for research articles. The original figure files are `paper/figures/*.pdf`.
5. After any edit, rebuild with pdfLaTeX, BibTeX and two further pdfLaTeX passes and look at every page.

# D-M4′ Hopper deployment-state diagnostics

The 120 D-M4′ episodes on Tesla T4 match the archived P2a episode seeds, lengths and raw return bits. Step metrics use the true state before each action and the corresponding oracle ensemble-mean reconstruction or clean direct input. The reconstructed-state action deviation compares the frozen policy evaluated at those two states. The executed-action deviation compares the action sent to the environment with the same true-state policy action.

Last-32 results include only episodes with a true termination before the time limit. Full-episode windows start at reset. Last-32 open-loop windows align at termination to retain the terminal target, trimming incomplete leading windows. Step metrics retain all tail decisions. Pooled step summaries concatenate decisions. Pooled curves average contributing seed curves equally. The pinned E1 medium-v0 curves use the same frozen state normalization and may overlap fitting data.

| Scenario | Scope | Early terminations | Steps | Recon L2 mean | Recon-action L2 mean | Executed-action L2 mean | State z L2 p95 | H16 MSE | E1 H16 MSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean_delay_0 | full | 1 | 39975 | 0 | 0 | 0 | 4.6292 | 0.005672 | 0.0060238 |
| clean_delay_0 | early_termination_last32 | 1 | 32 | 0 | 0 | 0 | 6.9473 | 0.021781 | 0.0064036 |
| fixed_delay_8 | full | 24 | 27974 | 0.11709 | 0.15446 | 0.15416 | 4.9267 | 0.0065662 | 0.0060238 |
| fixed_delay_8 | early_termination_last32 | 24 | 768 | 0.3444 | 0.31076 | 0.29932 | 6.8862 | 0.079506 | 0.0060238 |
| fixed_delay_16 | full | 34 | 16911 | 0.29959 | 0.36427 | 0.3614 | 5.1852 | 0.016385 | 0.0060238 |
| fixed_delay_16 | early_termination_last32 | 34 | 1088 | 0.76313 | 0.55723 | 0.54472 | 6.7253 | 0.12796 | 0.0060238 |

Compare delayed and clean online curves alongside the state-deviation and action-deviation rows. The medium-v0 comparison helps separate deployment difficulty from changes under delay. A missing curve means the scope had no complete 16-step window.

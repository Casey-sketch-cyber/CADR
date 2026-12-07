# StackCube replay equivalence

The two historical candidate files were unavailable after their Colab runtimes expired. The public demonstrations were replayed twice on a separate Tesla T4 runtime using the pinned ManiSkill revision and the same conversion settings.

Decision — **not equivalent**. The locked criterion requires the archived split counts and a one-step validation MSE relative difference of at most 0.1% for every frozen seed.
The regenerated files agreed on the 990 trajectory keys, 107,420 transitions, dimensions, and every decoded observation byte.
All five archived training and validation split counts matched. Four seeds exceeded the one-step MSE tolerance.

| Seed | Archived one-step MSE | Recomputed one-step MSE | Relative difference | Multistep relative difference |
| ---: | ---: | ---: | ---: | ---: |
| 101 | 0.0180660819 | 0.0190584741 | 5.49312326% | 1.62723721% |
| 102 | 0.0323662878 | 0.0327863474 | 1.29783060% | 0.38591546% |
| 103 | 0.0345633345 | 0.0366168391 | 5.94128021% | 0.66918560% |
| 104 | 0.0034888946 | 0.0034948910 | 0.17186987% | 0.15437733% |
| 105 | 0.0022010607 | 0.0022010605 | 0.00000755% | 0.00000250% |

Multistep MSE is supporting evidence. StackCube policy, diagnostic, and formal evaluation episodes were all zero.

The approved verifier was run from commit cf32773a00699f5f2e8bf28142825ee1cac1194d.
Candidate A has SHA-256 9f617dc3b3f2b6759231deea00f1e8aa5fb0a559e6ec425ee88ec42491aae3f9.
Candidate B has SHA-256 e40187abf7bae898f6e455ad603346696d6a29f26969ed4f9bddf92b9319cea1.

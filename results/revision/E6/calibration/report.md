# E6 cost-ratio calibration

The verified worklist contains 720 executed episodes across Hopper, Walker2d, and HalfCheetah.
E6 was designed after E4. Calibration and holdout use disjoint training seeds, and the holdout uses new evaluation seeds.
Intervals use 10,000 paired hierarchical bootstrap draws with seed 20261124.

| Task | Calibrated alpha |
| --- | ---: |
| hopper | 0.75 |
| walker2d | 0.65 |
| halfcheetah | 0.40 |

H0 point-estimate direction supported — True.
The offset diagnostics pool counts over eligible decisions. The formula uses the two scenes with equal weights. The selected values are submitted for review before holdout.

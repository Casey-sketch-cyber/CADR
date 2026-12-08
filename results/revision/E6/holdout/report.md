# E6 holdout evaluation

The verified worklist contains 4,680 executed episodes across Hopper, Walker2d, and HalfCheetah.
E6 was designed after E4. Calibration and holdout use disjoint training seeds, and the holdout uses new evaluation seeds.
Intervals use 10,000 paired hierarchical bootstrap draws with seed 20261124.

| Task | Calibrated alpha |
| --- | ---: |
| hopper | 0.75 |
| walker2d | 0.65 |
| halfcheetah | 0.40 |

H1 passed — True.
H2 passed — True.
H2b passed — False.

The four priority scenarios are weighted equally within each seed and episode pair. Direct was evaluated only at zero delay.

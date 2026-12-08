# E4 cross-task transfer

The locked upper-quantile policy used τ = 12 and α = 0.90 throughout.
Intervals use 10,000 paired seed-first bootstrap draws with seed 20261124.
Walker2d and HalfCheetah contrasts use raw return.

The prespecified write-up case is `C_incomplete_no_stackcube`.

| Task | H1 confirmed | H2 passed | F1 triggered | F2 triggered |
| --- | --- | --- | --- | --- |
| walker2d | False | False | False | False |
| StackCube | Not run | Not run | NA | NA |
| halfcheetah | NA | NA | False | True |

The preregistered joint Walker2d and StackCube hypothesis E4-H1 was not confirmed.
Walker2d showed safe parity across the 8 assessed scenarios. It reached 0/4 priority scenarios at 97.5% and 1/4 at 95%. Both counts were below the threshold of two.
StackCube was omitted because the original HDF5 could not be recovered and the regenerated data did not pass verification. The original protocol was therefore incomplete.

HalfCheetah passed the H3 safety and direct-superiority checks — True.
The normalized directional prediction was supported — True.

The pooled contrasts use equal weights across the prespecified priority scenarios.
The safe-parity label indicates the task did not confirm superiority or trigger a transfer failure.
The timing table is descriptive and includes synchronized `controller.act` measurements.

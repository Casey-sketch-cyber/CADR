# Simulator assets

| Folder in `paper/figures/assets` | Content | Used in |
|---|---|---|
| `hopper_strip` | ten consecutive control steps of one hop without delay, from touchdown to push-off (steps 225-234) | Fig. 1 |
| `qualitative` | one replayed episode: the 60 steps before the first of the three runs ends (one frame every 10 steps), the fall pose of each run, and one shared moment in neutral grey | Fig. 5 (averaging and old side), the grey pair in Fig. 1 |
| `portraits` | one pose per task | Fig. 4 (HalfCheetah is no longer shown), the StackCube arm also in Fig. 2 |

`assets_manifest.json` records the checkpoint, seeds, step, camera and package versions of every image. The committed
`qualitative` frames were rendered again from the saved rollouts in a second Python environment. Compared with the
first render, 0.05% of the robot pixels differ by more than 3 of 255 levels.

Run from the repository root with a fresh scratch directory and clean output directories.
Supply a read-only archive root containing `artifacts/remote` and `research`. Use the
E3 stack (Python 3.12, torch 2.8.0+cu128, NumPy 2.3.2, Gymnasium 1.3.0, MuJoCo
3.2.3) with Pillow 12.3.0. The Gymnasium IDs and default kwargs come from the
archived Minari metadata. The evaluation does not need the offline transitions.

```powershell
$src = "paper/figures/src/assets"
$work = "D:/cadr-scratch"
New-Item -ItemType Directory -Force -Path $work | Out-Null
$env:TEMP = $env:TMP = $env:TMPDIR = $work
$env:XDG_CACHE_HOME = $env:TORCH_HOME = $env:CUDA_CACHE_PATH = $env:HF_HOME = $work
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
$paths = @("--archive", "D:/archive-root", "--scratch", $work)
python "$src/locomotion.py" @paths
python "$src/replay.py" @paths --workers 3
python "$src/select_episode.py" @paths
python "$src/trace_episode.py" @paths
python "$src/qualitative.py" @paths --workers 3
python "$src/portraits.py" @paths
```

Use the separate ManiSkill environment for StackCube (Gymnasium 0.29.1, NumPy 2.5.2,
ManiSkill 3.0.1, SAPIEN 3.0.3, diffusers 0.35.2, pytorch-kinematics 0.7.6 and the
same PyTorch and Pillow). Supply the archived ManiSkill v3.0.1 source. The script
checks the official model code against the training manifest, loads the EMA weights
and takes dimensions directly from the environment. It uses ManiSkill's PyTorch
inverse kinematics on CPU tensors because Windows SAPIEN lacks Pinocchio.

```powershell
$env:MS_ASSET_DIR = $env:MPLCONFIGDIR = $work
$ms = "D:/archive-root/external/ManiSkill-v3.0.1"
python "$src/stackcube.py" @paths --source $ms
python "$src/stackcube.py" @paths --source $ms --reuse --detail
```

The second command writes a tighter double-resolution pair to scratch from the
same saved pose. All five repository portraits share the same physical scale and
ground row. Return to the MuJoCo environment and run `python "$src/test_assets.py" -v`.

The two input snapshots are `research/colab_revision_20261124/P2a/p2a_complete_snapshot.tar.gz`
and `research/colab_revision_20261203/E3/E3_private_snapshot.tar.gz`. Selection uses
local paired returns, with training seed and zero-based episode as ascending tie
breakers. Replaying on a different device can change the selected case. The replay
checks every emitted delay against the E3 schedule. Both E5 baselines use the E3
scenario and evaluation seed.

Step 0 is reset. CSV row t reports the ages used for the action at t−1, then reward,
cumulative return and pose after t transitions. The delay law changes for packet 250.
The In-Order posterior columns are diagnostics computed separately from its inputs
at τ = 48. Its action uses only the in-order rule. Time-limit truncation at 1000
is not a fall. Supplementary fall poses show first torso contact, or minimum torso
height within 150 extra transitions. All returns stop at the original endpoint.

The MuJoCo renderer uses an orthographic side view and 4× linear supersampling.
It uses a segmentation pass with the floor hidden, then downsamples premultiplied
RGBA. Ground rows are measured from the top edge. Soft contacts may put part of a
foot below the plane. Scratch contains the full `frames/` dump and contact sheets.

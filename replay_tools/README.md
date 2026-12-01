# Paired simulation images and physical traces

The supplemental data contain a new observational replay of one previously evaluated drawer pair, plus six regenerated reset scenes. No new trial contributes to a success rate. Each task scene uses the smallest common held-out start, ID 10. The drawer pair uses the smallest of the ten prospective starts with gripper–drawer contact at 5.95 s, also ID 10. These selection rules ignore the intervention effect size.

## Reading the frames

- `data/replay/rgb/{arm}_tNNN_input_{external,wrist}.png` contains the RGB input after the schedule selected the policy's view. At the 6 s query (`t120`), `fresh` uses the capture from step 119 and `stale` uses step 79. At 7 s both branches' policy wrist inputs still use the identical step-119 image.
- `{arm}_tNNN_live_{external,wrist}.png` contains the actual current camera view at that step, before cache selection. Use these images to show the diverging physical states at 7 s. A current live wrist image at step 140 is distinct from the image used by the policy at that query.
- `{arm}_motion.json` contains the entire per-control-step trace at 20 Hz. Sample 0 is the reset state. Sample 140 is the state after 140 executed actions. Opening is the displacement from the initial slide-joint position, with positive values denoting opening. Valid small negative displacements are retained.
- `data/task_views/` has two 360 × 360 RGB views per task. The files use the policy's native LIBERO orientation. Images use the original hard reset, initial state and settling steps, without executing the policy. Each PNG’s decoded tensor reproduces the original query-0 image hash. Each of the 36 corresponding held-out receipts (6 tasks × 2 policies × 3 schedules) also has the same initial simulator-state and raw wrist-image hashes as its task scene.

Run `python -B replay_tools/verify.py` from the paper directory using Python with NumPy and Pillow. The verifier tests all decoded pixels, the original and replayed action sequences, capture indices, model inputs, pre-intervention state and seeds, task success, and joint displacement against the archived records. It writes `data/replay/provenance.json`. The two replay receipts differ from the originals only in measured wall-clock duration.

## Repeating the capture in a matching simulation environment

The four frozen runner files are in replay_tools/frozen/. Capture probes also require the original complete study directory, including the receipts used by the task-view probe, and a matching simulation environment. Set FROZEN_RUNNER to that study directory and SMOL_ROOT to the local simulation installation. The simulation installation and checkpoint weights are external dependencies. The offline verifier and plotting programs above use the files distributed here.

To run again from a fresh directory in the original simulation environment, copy `capture_replay.py` to the fresh directory as `run_fork.py`, place the frozen `launch_fork.sh` next to it, and copy `capture_task_views.py` there. The replay wrapper inserts read-only probes into the frozen runner after checking its SHA-256. The launcher selects the same CPU/Mesa stack as the archived experiment.

```bash
: "${FROZEN_RUNNER:?Set FROZEN_RUNNER to the complete study directory}"
: "${SMOL_ROOT:?Set SMOL_ROOT to the local simulation installation}"
export WINDOW_SOURCE="$FROZEN_RUNNER/drawer_base.py"
export COHORT=prospective INIT_IDS=10 TQDM_DISABLE=1
mkdir output
taskset -c 13-14,29-30 bash ./launch_fork.sh phase libero_goal '[0]' "$PWD/output"
export TASK_VIEWS_OUT="$PWD/task_views"
sed '/^launcher_dir=/,$d' launch_fork.sh > environment.sh
source ./environment.sh phase libero_goal '[0]' "$TASK_VIEWS_OUT"
nice -n 8 taskset -c 13-14,29-30 "$SMOL_ROOT/.venv/bin/python" capture_task_views.py
```

Both camera probes preserve the full source resolution and field of view. PNGs are encoded losslessly from the exact 8-bit RGB samples. `*_rgb.json` records the file, wire-format and model-input hashes.


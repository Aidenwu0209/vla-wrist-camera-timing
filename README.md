# Opposite wrist-camera timing preferences in two robot policies persist across task sets

This repository contains data and code for a comparison of wrist-camera update schedules in LIBERO simulation. Four tasks favored different schedules for SmolVLA and X-VLA. We tested those preferences on six further tasks held out from schedule selection, using the same 36 simulator starts for each policy.

With the second wrist update fixed at 3 seconds, moving the first from 2 seconds to 1 second raised SmolVLA successes from **6/36 to 18/36** and reduced X-VLA successes from **19/36 to 11/36**. Choosing timing separately for each policy on the four initial tasks yielded **37/72** successes on the held-out tasks. The shared early and late schedules yielded **29/72** and **25/72**, respectively. These totals count two policy outcomes per physical start.

The two schedules used a free wrist image at reset and two subsequent wrist updates per episode. An additional reference schedule refreshed the wrist image at every policy query. A separate SmolVLA experiment isolated the use of one wrist image at drawer contact.

## Files

- data/PROTOCOL.md records the protocol fixed before the held-out and prospective experiments. data/episodes.csv records the resulting episodes. data/cross_model_pairs.csv records the four original tasks. data/holdout_pairs.csv records the 36 matched held-out starts. data/paired_results.json provides the paired estimates.
- data/drawer_query_pairs.csv records the 13 original and 24 prospective matched drawer pairs. data/drawer_history.zip contains the separate historical whole-schedule comparison. data/replay/ and data/task_views/ contain camera captures, references and measurement records for the illustrated runs.
- data/dataset_software.json identifies tasks and software. data/environment.txt preserves the original weight digests and tool versions.
- replay_tools/verify.py checks the archived camera inputs and complete replay traces. replay_tools/README.md documents the frames and the separately provisioned environment needed to repeat the original simulation capture.
- The make_*.py programs reconstruct the six manuscript figures and both appendix tables. Their outputs appear in figures/ and tables/. reference_hashes.csv lists the published PNG and table hashes.

## Reproduce the figures offline

Use Python 3 with NumPy, Pillow and Matplotlib. The checks and figures below use the included data. Run these commands from the repository root.

```
python -B replay_tools/verify.py
python -B make_tables.py
python -B make_policy_figures.py
python -B make_pair_map.py
python -B make_contact_figure.py
python -B make_camera_figures.py
python -B make_drawer_histories.py
```

In the source rendering environment, these steps produced PNGs and tables identical to the hashes in reference_hashes.csv. Font and library versions can affect rendering on other systems. The paired measurements are stored numerically in data/.

## Portability

In this repository, machine-specific home directories are replaced by checkpoint labels and archive-relative paths in the environment record, replay provenance record, verifier and capture instructions. The checkpoint labels identify external weights and do not refer to files distributed here. The replay/reference paths refer to the included records. The measured data, frozen protocol, episode receipts, camera pixels and their stored digests retain their original bytes. Re-running the verifier writes the portable provenance record.

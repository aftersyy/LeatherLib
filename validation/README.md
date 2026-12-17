# Technical validation

These routines reproduce the analyses bundled with the source release. Their reference inputs use public specimen and trial IDs. The three catalog files and the full recordings are distributed separately from the code. For repeatability and hardness, use Python 3.11 with `python -m pip install -r requirements-validation.txt`. Run all commands at the repository root. Write outputs to a separate folder.

## Visuotactile fields (Figs. 8 and 9)

The [visuotactile guide](visuotactile/README.md) gives the two commands for extracting optical flow and displacement-gradient eigenvalues directly from the released MP4 and HDF5 files. Use a separate Python 3.11 environment with [these dependencies](visuotactile/requirements.txt). Both examples run without a vendor SDK or sensor.

## Repeatability and timing

```shell
python validation/repeatability/run.py --dataset-root ../LeatherLib_Dataset --specimen-id Leather_001 --output-dir ../run_one
python validation/repeatability/verify.py --output-dir ../run_one
```

This subset reads all 45 trials of the selected specimen. Omit `--specimen-id` for the full study. The phase detector uses the recorded step positions, step targets and CAN positions. For presses it uses the host event times in `reference/press_command_events.json` with the receive-time bridge, and falls back to the motion-based detector where needed. The force curves use 20 ms bins. The program compares detected intervals and metrics against the stored tables. The full summary additionally requires all 1,500 specimen–condition groups.

```shell
python validation/repeatability/time_quality.py --dataset-root ../LeatherLib_Dataset --output-dir ../timing
python -m processing.derive_annotations --dataset-root ../LeatherLib_Dataset --output-dir ../annotations
```

The second pair of commands requires all specimen archives. The annotation workflow combines the recorded force with the stored evaluation windows to generate contact candidates, stage intersections and measured scan support. Stage windows describe the evaluation protocol. Experimental targets and their order are defined in `conditions.json`.

## Hardness

The reference experiment uses 97 eligible specimens, seven Shore A measurements per specimen and 50 stratified splits. Each split has 60 training specimens and 15 test specimens. Standardization is fitted inside each training pipeline. The public specimen ID replaces the original material code throughout.

```shell
python validation/hardness/extract_features.py --dataset-root ../LeatherLib_Dataset --output-dir ../features
python validation/hardness/make_splits.py --output-dir ../splits
python validation/hardness/train.py --features-file ../features/inputs.csv --split 19 --workers 1 --output-dir ../fit19
python validation/hardness/plot_fig7.py --output-dir ../figure_reference
```

The first command uses the catalog and the archived optical responses in `reference/loading_sites.json`. Add `--check-source-anchors` to compare against the 300 native P02 recordings. Omitting `--features-file` uses the original feature table. Omit `--split 19` to run all 50 splits. Split 19 was chosen after evaluation to illustrate a high-performing case. The plotting command uses the reference experiment by default. Pass `--results-dir` with the complete 50-split output to plot a new run.

The trainer writes the observed results before comparing them with the reference files. A difference produces a nonzero exit, `validation.json` and per-table difference files. The comparison uses absolute tolerance 1e−12 and requires identical held-out labels. Platform-specific comparisons on macOS arm64 differed from the archived results for 4 of 11,250 predictions with refitted features and 1 of 11,250 with the archived features. The reference files remain unchanged apart from mapping identifiers and removing administrative fields.

## Optional video processing for hardness classification

Regenerating the hardness response measurements from video requires the separately supplied FM SDK 1.3.1.2, a matching instrument serial provided via `LEATHERLIB_FM_SERIAL`, the SDK's Windows Python 3.11 environment and the original MP4 recordings. The maintained adapter verifies SDK resource hashes and applies the recorded sensor geometry. It performs file processing only. The repository contains no vendor libraries or instrument serial numbers.

```shell
python validation/hardness/optical/recompute_responses.py --dataset-root ../LeatherLib_Dataset --sdk-dir /path/to/FM_SDK --output-dir ../optical
python validation/hardness/optical/verify_responses.py --output-dir ../optical
python validation/hardness/extract_features.py --dataset-root ../LeatherLib_Dataset --loading-sites ../optical/loading_sites.json --output-dir ../fresh_features
```

The optical adapter is optional for reading the dataset, timing, repeatability and feature fitting from the supplied responses. Numerical reference inputs and calibration arrays are distributed under CC BY 4.0.

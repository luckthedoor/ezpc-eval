# E03 and E05: truth of the displayed phrases, and part occlusion

This folder holds the code for two experiments on EZPC explanations of CLIP RN50 zero-shot
classification on the CUB-200-2011 test split (5,794 images).

- **E03, Top-10 truth rate.** For the species that EZPC predicts, are the ten displayed phrases
  true for that image? 111 phrases, which cover 80% of the displayed slots, have a lenient and a
  strict rule written against the CUB attribute labels. The truth rate of the displayed Top-10 is
  compared with the same Top-10 attached to a random image and to another image of the same
  species. The same metrics are also applied to the image-score-only list (Top-10 of the image
  concept scores c_x, without the species scores). A post-hoc check keeps only the slots whose truth
  varies within a species and reports the largest difference that is possible there (ceiling).
- **E05, part occlusion.** Occlude the CUB part that a phrase names and measure how much the
  phrase's score drops. Selectivity is the drop when the named part is occluded minus the mean drop
  when other, distant parts are occluded. The main statistic is the selectivity on images that have
  the attribute minus the selectivity on images that do not, across species and within species,
  for EZPC's matrix A, the initial text-concept matrix Φ and a linear attribute probe (positive
  control). A decision rule fixed before the full run maps the intervals to a verdict. Two
  exploratory follow-ups use the same extracted features: a per-phrase reanalysis (present minus
  absent computed per phrase before averaging, plus a comparison with other-colour phrases of the
  same part) and an eye-colour exclusion analysis (attributes 141 and 148 removed).

Both experiments read outputs of `../E01_E02_E07` (image features, evaluation results, probe
training record) and its `config/` folder. Run that folder's feature extraction and evaluation first.

## Files

| Path | Purpose |
|---|---|
| `e03/e03_truth_rate.py` | Truth rate of the displayed Top-10 slots (lenient, strict), random-image and same-species baselines, per-phrase table |
| `e03/e03_rules.json` | Rules for the 111 phrases: category and lenient/strict expressions over CUB attribute ids (reviewed version; `changes` lists the 9 edits made to the draft) |
| `e03/e03_image_score_list.py` | Same metrics on the displayed list, the image-score-only list (c_x Top-10) and the true-species list |
| `e03/e03_within_species.py` | Post-hoc: slots whose truth varies within a species, difference to the same-species baseline and its ceiling |
| `e05/e05_extract.py` | Builds the occluded 224×224 inputs (12 part groups, mean-colour fill and Gaussian blur) and saves CLIP RN50 features in chunks of 200 images |
| `e05/e05_analyze.py` | Selectivity (present − absent) for probe, A and Φ, across and within species; auxiliary decision-correspondence statistics |
| `e05/e05_decision.py` | Verdict from the pre-registered rule, with probe, A and Φ resampled jointly |
| `e05/e05_decision_rule.json` | The decision rule, fixed before the full run |
| `e05/e05_reanalysis.py` | Per-phrase reanalysis (exploratory) |
| `e05/e05_eye_exclusion.py` | Eye-colour exclusion intervals; runs the unmodified first part of `e05_reanalysis.py` (checked by sha256) |
| `e05/pilot64_ids.txt` | Input: the 64 images of the pilot extraction and its reproduction gate |
| `e05/pilot70_ids.txt` | Input: the 70 images seen while designing E05; excluded in one sensitivity analysis |
| `e05/lowgate_ids.txt` | Reference copy of an output: the 9 images whose re-extracted feature had cosine < 0.9995 to `features.npz` in the reported run (see below) |
| `scripts/run_e03.sh` | Runs the three E03 scripts |
| `scripts/prep_data.sh`, `scripts/prep_data.py` | E05 data preparation: checks CUB_200_2011 (downloads and extracts the official archive if it is missing), records an image file list with hashes, checks input hashes |
| `scripts/run_e05.sh`, `scripts/run_e05.py` | E05 main run (one GPU): pilot extraction with gate, full extraction, gate report, analyses and decisions |
| `scripts/extract_record_only.py` | Runs `e05_extract.py` unchanged except that the per-chunk gate stop becomes a log line (full extraction only; checked by sha256) |
| `scripts/gate_report.py` | Per-image reproduction cosine of the full extraction and the list of images below 0.9995 |
| `scripts/filter_chunks.py` | Copies extraction chunks without a given list of image ids |
| `scripts/run_reanalysis.sh`, `scripts/run_reanalysis.py` | Runs the per-phrase reanalysis on the full extraction |
| `scripts/run_eye_exclusion.sh`, `scripts/run_eye_exclusion.py` | Runs the eye-colour exclusion analysis and compares it with the reanalysis output |
| `scripts/common_paths.py` | Input paths from environment variables and expected sha256 values |

`extract_record_only.py` pins the sha256 of `e05/e05_extract.py`, and `run_reanalysis.py`,
`run_eye_exclusion.py` and `e05_eye_exclusion.py` pin the sha256 of `e05/e05_reanalysis.py`.
If one of these two files is edited, the pinned values must be updated.

## Inputs

| Input | Used by | Source |
|---|---|---|
| `best_A.pth` | E03, E05 | Public EZPC checkpoint, Hugging Face model repository oonat/ezpc-checkpoints, revision 898661b8, file `checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth` (sha256 b90ee284a62ea8c6…) |
| `RN50_concept_matrix.pt` (Φ), `RN50_classname_embs.pt` | E03 (`RN50_classname_embs.pt` only), E05 | Public EZPC embeddings, Hugging Face dataset oonat/ezpc-embeddings, revision fe6152c1, `CUB-200-2011/embeddings/` (sha256 55dedd882b044502…, 7ee003b84516eb53…) |
| `cub_classes.txt` | E03 | EZPC code repository, `data/CUB-200-2011/config/cub_classes.txt` at commit f4fb3669 (sha256 a7bc058a7a945cf8…). This is not the `classes.txt` of `../E01_E02_E07/config` |
| `clip/RN50.pt` | E05 extraction | OpenAI CLIP RN50 weights (sha256 afeb0e10f9e5a86d…); the asset preparation of `../E01_E02_E07` stores them as `<assets>/clip/RN50.pt` |
| CUB-200-2011 | E03, E05 | Official Caltech archive `CUB_200_2011.tgz` (md5 97eceeb196236b17998738112f37df78), standard `CUB_200_2011` layout. E03 reads `attributes/image_attribute_labels.txt` and `image_class_labels.txt`; E05 reads `images/`, `images.txt`, `parts/part_locs.txt`, `bounding_boxes.txt`, `attributes/image_attribute_labels.txt`, `train_test_split.txt` |
| `features.npz` | E03, E05 | RN50 features of all 11,788 images, written by the feature extraction of `../E01_E02_E07` |
| `image_results.npz`, `probe_training.json` | E03 (`image_results.npz` only), E05 | Evaluation output of `../E01_E02_E07` |
| `vocabulary.txt` | E03 | `../E01_E02_E07/config/` (5,077 EZPC concept phrases in column order) |
| `study.json`, `concepts.csv` | E05 | `../E01_E02_E07/config/`. From `study.json` only `seed`, `probe.max_iter` and `probe.class_weight` are read |

The first four files go into one assets folder (the same folder that `../E01_E02_E07` prepares,
plus `cub_classes.txt`). Paths are given by environment variables; the Python scripts also accept
them as options (`--assets-dir`, `--cub-root`, `--eval-dir`, `--features`, `--config-dir`,
`--rn50`), which take precedence.

| Variable | Meaning | Default |
|---|---|---|
| `EZPC_ASSETS` | Assets folder (`best_A.pth`, `RN50_concept_matrix.pt`, `RN50_classname_embs.pt`, `cub_classes.txt`, `clip/RN50.pt`) | required |
| `CUB_ROOT` | `CUB_200_2011` folder | required |
| `E01_OUTPUT_DIR` | Evaluation output of `../E01_E02_E07` (`image_results.npz`, `probe_training.json`) | required |
| `E01_FEATURES` | `features.npz` | `$E01_OUTPUT_DIR/features.npz` |
| `EZPC_CONFIG_DIR` | Folder with `vocabulary.txt`, `study.json`, `concepts.csv` | `../E01_E02_E07/config` (relative to this folder) |
| `EZPC_RN50` | CLIP RN50 weights | `$EZPC_ASSETS/clip/RN50.pt` |
| `OUT_DIR` | Output folder of the shell scripts | `./outputs/e03`, `./outputs/e05` |
| `EZPC_WORK_DIR` | E05 work folder: data record, extraction chunks (about 0.5 GB) | `$OUT_DIR/work` |
| `PYTHON` | Python interpreter used by the shell scripts | `python3` |
| `EZPC_CUB_TGZ` | Optional, an already downloaded `CUB_200_2011.tgz` | none |
| `E05_REANALYSIS_JSON` | Reanalysis output read by the eye-colour exclusion step | `$OUT_DIR/reanalysis/e05_reanalysis_full.json` |
| `EZPC_PIN_E01_SHA` | `1` also requires the sha256 of the `../E01_E02_E07` outputs used for the reported run | off |
| `OMP_NUM_THREADS` (and OpenBLAS/MKL) | Library threads | 4 in `run_e05.sh`, 1 in the CPU steps |

`scripts/common_paths.py` checks the sha256 of the public tensors, the CLIP weights and five CUB
metadata files. The outputs of `../E01_E02_E07` are not pinned by default because a new run of that
folder writes different file bytes. `EZPC_EYE_REF_SHA` optionally pins the sha256 of the
reanalysis output that the eye-colour exclusion step compares against. Variables used only for
small test inputs: `EZPC_FIXTURE=1` (no hash checks), `EZPC_PILOT_IDS`, `EZPC_FULL_IDS`,
`EZPC_POOLED_ONLY=1`, `EZPC_LOWGATE_TH`, `EZPC_RULE`, `EZPC_REANALYSIS_EMB`,
`EZPC_REANALYSIS_CHUNKS`, `EZPC_REANALYSIS_ARGS`, `EZPC_EXPECT_IMAGES`, `EZPC_EXPECT_TEST`,
`EZPC_TGZ_MD5`.

## Running

All analysis scripts are run with `python -I` (isolated mode). The shell scripts do this; keep it
when calling a script by hand. Environment variables other than `PYTHON*` are still read under `-I`.

```bash
export EZPC_ASSETS=/path/to/assets
export CUB_ROOT=/path/to/CUB_200_2011
export E01_OUTPUT_DIR=/path/to/e01_evaluate_output
export E01_FEATURES=/path/to/features.npz        # only if it is not in E01_OUTPUT_DIR
```

### E03 (CPU, a few minutes)

```bash
bash scripts/run_e03.sh                          # writes ./outputs/e03/
# or one script at a time
python -I e03/e03_truth_rate.py e03/e03_rules.json e03_truth_rate.json
python -I e03/e03_image_score_list.py e03/e03_rules.json e03_image_score_list.json
python -I e03/e03_within_species.py e03/e03_rules.json e03_within_species.json
```

### E05

Use the same `OUT_DIR` and `EZPC_WORK_DIR` for all four steps.

1. `bash scripts/prep_data.sh` (CPU). Checks CUB_200_2011, or downloads and extracts the official
   archive into `CUB_ROOT` when `CUB_ROOT/images.txt` is missing. Writes the image file list and
   `data_manifest.json`; the expected status is `DATA_READY`.
2. `bash scripts/run_e05.sh` (one GPU, about 33 minutes on an RTX A5000).
   1. Pilot extraction of the 64 images in `e05/pilot64_ids.txt`. `e05_extract.py` stops if the
      re-extracted feature of an original image has cosine < 0.9995 to `features.npz`.
   2. Full extraction of the 5,794 test images through `extract_record_only.py`; the per-image
      cosine is recorded instead of stopping.
   3. `gate_report.py` writes `gate_report.json` and `lowgate_ids.txt` (images below 0.9995).
   4. `e05_analyze.py` on all images, without the 70 images of `e05/pilot70_ids.txt`, and without
      the images of `lowgate_ids.txt`.
   5. `e05_decision.py` with `e05/e05_decision_rule.json` on the same three image sets.
3. `bash scripts/run_reanalysis.sh` (CPU, a few minutes). Per-phrase reanalysis of
   `$EZPC_WORK_DIR/full`.
4. `bash scripts/run_eye_exclusion.sh` (CPU, a few minutes). Needs the output of step 3
   (`E05_REANALYSIS_JSON`). Checks that the all-attribute results reproduce the reanalysis and
   computes the intervals without attributes 141 and 148.

`lowgate_ids.txt` is an output of step 2.3 and an input of steps 2.4 and 2.5 in the same run. The
copy in `e05/` is the list of the reported run. To apply exactly that list to a new extraction:

```bash
python -I scripts/filter_chunks.py $EZPC_WORK_DIR/full $EZPC_WORK_DIR/full_excl_ref e05/lowgate_ids.txt
python -I e05/e05_analyze.py --emb-dir $EZPC_WORK_DIR/full_excl_ref --out e05_result_excl_lowgate_ref.json
python -I e05/e05_decision.py --emb-dir $EZPC_WORK_DIR/full --rule e05/e05_decision_rule.json \
    --exclude-ids e05/lowgate_ids.txt --out e05_decision_excl_lowgate_ref.json
```

## Outputs

| Step | Files |
|---|---|
| E03 | `e03_truth_rate.json`, `e03_image_score_list.json`, `e03_within_species.json` |
| E05 data preparation | `$OUT_DIR/data_manifest.json`, `$EZPC_WORK_DIR/data_manifest.json`, `$EZPC_WORK_DIR/file_list.tsv` |
| E05 main run | `$OUT_DIR`: `pilot64_result.json`, `gate_report.json`, `lowgate_ids.txt`, `e05_result_{all,excl70,excl_lowgate}.json`, `e05_decision_{all,excl70,excl_lowgate}.json`, `run_log.json`, one `.log` per step. `$EZPC_WORK_DIR`: `pilot64/`, `full/` (29 chunks and `config.json`), `full_excl70/`, `full_excl_lowgate/`, `lowgate_ids.txt` |
| E05 reanalysis | `$OUT_DIR/reanalysis/e05_reanalysis_full.json`, `emb_file_list.tsv`, logs |
| E05 eye-colour exclusion | `$OUT_DIR/eye_exclusion/e05_eye_exclusion.json`, logs |

## Environment used

- E05 extraction and analyses: Python 3.12.14, numpy 2.5.2, scipy 1.18.1, torch 2.7.1+cu126,
  torchvision 0.22.1+cu126, scikit-learn 1.7.2, one NVIDIA RTX A5000. The Pillow version was not
  recorded.
- E03: Python 3.9.11, numpy 1.26.4, torch 2.8.0 (CPU), scikit-learn 1.6.1, scipy 1.13.1.

## Seeds and resampling

| Computation | Seed | Repeats | Resampling unit |
|---|---|---|---|
| E03 intervals | 20261111 | 1,000 | image |
| E05 analysis (`e05_analyze.py`) | 20261111 | 2,000 | species |
| E05 decision (`e05_decision.py`, seed and repeats from the rule file) | 20261111 | 2,000 | species; probe, A and Φ resampled jointly |
| E05 reanalysis and eye-colour exclusion (same weights in both) | 20261112 | 2,000 | species |
| Linear attribute probe refit | `study.json` seed + attribute id | – | – |

The 95% intervals are the 2.5% and 97.5% quantiles of the resampled values. The reproduction gate
threshold is a cosine of 0.9995.

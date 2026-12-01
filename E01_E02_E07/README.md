# E01, E02, E07: concept scores and explanation ranks against CUB attributes

This folder contains the Python package `ezpc_eval`, which evaluates the public EZPC checkpoint for CLIP RN50 on CUB-200-2011 (lambda = 5) against the CUB part-color attribute annotations. Notation: x is the CLIP image feature, t_k the text feature of species k, A the learned concept matrix (1024 x 5,077 vocabulary phrases) and Phi the untrained concept matrix (the CLIP text directions of the phrases). The image concept score is `c_x = x A`, the species concept score is `c_k = t_k A`, and the contribution of phrase j to the explanation of species k is `q_j = c_x[j] * c_k[j]`. EZPC shows the 10 phrases with the largest q.

The study uses 32 part-color phrases that map to 27 CUB attributes (`config/concepts.csv`, `scope = primary`). A, Phi and CLIP are not retrained.

| Experiment | Question | Measure |
|---|---|---|
| E01 | Does the image concept score c_x separate images with and without the CUB attribute? | Within-species AUROC (attribute present vs absent in the same species), averaged over species with equal weight. Compared with Phi on the same images and with a linear probe (logistic regression) trained on the same CLIP features with the CUB attribute labels. |
| E02 | Does the attribute change the explanation? | For the true species, the rank of the phrase's contribution q among all 5,077 phrases, compared between images where the attribute is present and absent (rank gap = mean rank absent - mean rank present), and the difference in Top-10 inclusion. |
| E07 | Same color on a different part: do the scores separate a part-color phrase from images that show that color on another part? | For 27 predefined pairs (for example black bill vs black wing), AUROC of the same positives against "hard" negatives (target absent, named other part has the color) minus AUROC against control negatives (both absent), within species. A direct AUROC between the two negative groups is also reported. |

All three experiments are computed by one `evaluate` run and share the same images, eligibility rules and scores.

## Files

| Path | Content |
|---|---|
| `src/ezpc_eval/__main__.py` | Command line: `audit`, `prepare-assets`, `extract`, `evaluate` |
| `src/ezpc_eval/common.py` | Loading of `config/`, hash-checked loading of the EZPC tensors |
| `src/ezpc_eval/assets.py` | Runtime checks, hash-verified downloads, safe CUB archive extraction |
| `src/ezpc_eval/cub.py` | CUB annotation loader, CLIP crop geometry, eligibility, E07 groups (`stress_groups`) |
| `src/ezpc_eval/features.py` | RN50 feature extraction and feature-cache loading |
| `src/ezpc_eval/scoring.py` | A and Phi scores, full-vocabulary ranks, Top-10, linear probe |
| `src/ezpc_eval/metrics.py` | AUROC with ties, species-cluster bootstrap intervals, mid-ranks |
| `src/ezpc_eval/evaluate.py` | `evaluate_e01`, `evaluate_e02`, `evaluate_e07`, output writing |
| `src/ezpc_eval/audit.py` | Image counts per phrase and species, selection masks |
| `config/study.json` | Thresholds, seed, bootstrap count, probe settings, the 27 E07 pairs (`stress_pairs`) |
| `config/concepts.csv` | 37 candidate phrases: vocabulary column, CUB attribute, CUB part ids, scope |
| `config/vocabulary.txt` | The 5,077 EZPC vocabulary phrases in tensor column order |
| `config/classes.txt` | The 200 species names in the order of the released text embeddings |
| `config/assets.json` | Pinned download locations and SHA-256/MD5 values of all external inputs |
| `config/runtime.example.json`, `config/runtime.env.example` | Format of the runtime files written by `tools/prepare_runtime.py` |
| `scripts/` | Bash launchers for one workstation with one GPU, and `verify_environment.py` |
| `tools/prepare_runtime.py` | Writes `config/runtime.json` and `config/runtime.env` from command-line paths |
| `tools/recompute_results.py` | Recomputes the E01/E02/E07 tables from the saved per-image scores with NumPy only |
| `tests/` | Unit tests (`unittest`) |
| `third_party/` | OpenAI CLIP source (installable) and EZPC reference source, with MIT licenses; see `third_party/ORIGIN.md` |

## Required inputs

- Public EZPC tensors for CUB/RN50: `best_A.pth` (A), `RN50_concept_matrix.pt` (Phi), `RN50_classname_embs.pt` (species text features) and `class_split.pt` (160 seen and 40 unseen species).
- OpenAI CLIP RN50 weight, stored as `clip/RN50.pt` inside the assets folder.
- CUB-200-2011 with images, attribute labels, part locations and `attributes.txt`.

`prepare-assets` checks these files against `config/assets.json`. With `--allow-download` it fetches missing files from the pinned locations listed there (EZPC tensors from the authors' public dataset and checkpoint repositories, the RN50 weight from the OpenAI CLIP release, the CUB archive from the Caltech data repository, and the attribute-name file from a public mirror) and verifies them. It then copies the six CUB metadata files to `<assets-dir>/cub_metadata`, which is all that `evaluate` needs. This folder does not need outputs from any other folder.

Paths are given once to `tools/prepare_runtime.py`:

| Argument | Meaning |
|---|---|
| `--assets-dir` | Folder for the EZPC tensors, the RN50 weight and the verified CUB metadata copy |
| `--cache-dir` | Folder for the feature cache (`features.npz`, `features.json`) |
| `--cub-root` | The `CUB_200_2011` folder (extract mode). If it has no images, `prepare-assets` extracts the archive into it |
| `--threads` | CPU threads for NumPy/BLAS/PyTorch (default 4) |
| `--allow-download` | Allow downloads of missing inputs |
| `--python` | Interpreter to run (default: the one running the tool) |

The tool writes absolute paths to `config/runtime.json` and the interpreter to `config/runtime.env`; all launchers read these two files. `EZPC_PILOT_IMAGES` (default 64) sets the image count for `scripts/pilot.sh`. Use `CUDA_VISIBLE_DEVICES` to choose the GPU.

## Running

Install PyTorch and torchvision for your CUDA driver, then, from this folder:

```bash
pip install -r requirements.txt          # also installs ./third_party/CLIP
python tools/prepare_runtime.py --mode extract --threads 4 --allow-download \
    --assets-dir "$EZPC_ASSETS_DIR" --cache-dir "$EZPC_CACHE_DIR" --cub-root "$EZPC_CUB_ROOT"
bash scripts/run_full.sh
```

`run_full.sh` runs these steps in order; each step can also be run alone:

1. `scripts/verify_environment.py`: checks CUDA with a small matrix product, the free space and filesystem of the CUB folder, and the runtime file; warns if torch/torchvision differ from the reference versions.
2. `bash scripts/prepare_assets.sh`: verifies or downloads the inputs.
3. `bash scripts/extract_features.sh`: repeats the asset check, then encodes all 11,788 CUB images with CLIP RN50 on the GPU (Resize 224, CenterCrop 224) and writes the feature cache.
4. `bash scripts/evaluate.sh`: CPU only. Computes scores, ranks and probes and writes E01, E02 and E07.
5. Optional check: `python tools/recompute_results.py` (default input `outputs/evaluate`; add `--output <empty folder>` to also write summary tables). It needs NumPy only (`requirements-analysis.txt`) and recomputes all point estimates and species-bootstrap intervals in `e01.csv`, `e02.csv` and `e07.csv` from `image_results.npz` and the coverage masks. It does not refit probes or recompute the paired pooled interval in `e01_A_vs_Phi.csv`.

`bash scripts/pilot.sh` is a 64-image smoke test (`pilot_features.npz`, `outputs/diagnostic/`); its numbers are not results.

To evaluate an existing feature cache without images or a GPU, write the runtime files with `python tools/prepare_runtime.py --mode cached --assets-dir "$EZPC_ASSETS_DIR" --cache-dir "$EZPC_CACHE_DIR"` and run `bash scripts/evaluate.sh`. `features.json` records SHA-256 values of `assets.py`, `common.py`, `cub.py`, `features.py` and `config/assets.json`, and `evaluate` refuses a cache written by different versions of these files, so the cache must come from the `extract` step of this code.

No step overwrites earlier work: `prepare_runtime.py` stops if runtime files exist, `extract` stops if the cache exists, and `evaluate` needs an empty `outputs/evaluate/`. Move these away before a new run.

`python -m ezpc_eval audit --cub-root ... --assets-dir ... --out ...` (with `PYTHONPATH=src`) writes annotation-only image counts without any model scores.

Unit tests: `PYTHONPATH=src python -m unittest discover -s tests`. The crop-geometry test needs torchvision.

## Outputs

| Location | Written by | Content |
|---|---|---|
| `<cache-dir>/features.npz` | `extract` | `image_ids` (11,788 CUB ids, 1-based), `embeddings` (11,788 x 1,024 float32, L2-normalized), `dimensions` (original width, height), `image_sha256`. Row i is not image id i; join on `image_ids`. |
| `<cache-dir>/features.json` | `extract` | Model, versions, normalization protocol, code and asset hashes, cache SHA-256 |
| `outputs/assets/asset_preparation.json`, `outputs/features/feature_extraction.json` | `prepare-assets`, `extract` | Status records |
| `outputs/evaluate/e01.csv`, `e01_species.csv`, `e01_A_vs_Phi.csv` | `evaluate` | E01 pooled and within-species AUROC per phrase, method (A, Phi, linear_probe; species_frequency only in the `seen_frequency_common` group) and species group (all, seen, unseen); per-species AUROC; A minus Phi differences |
| `outputs/evaluate/e02.csv`, `e02_species.csv` | `evaluate` | E02 rank gap and Top-10 gap per phrase and species group, split by the sign of c_k (`positive_primary` is the main analysis); per-species values |
| `outputs/evaluate/e07.csv`, `e07_species.csv` | `evaluate` | E07 hard and control AUROC and their difference (`matched_species_primary`), the direct negative-group AUROC (`matched_absent_groups`) and a pooled descriptive row; per-species values |
| `outputs/evaluate/attribute_summary.csv` | `evaluate` | Descriptive ranges over phrases that map to the same attribute |
| `outputs/evaluate/image_results.npz` | `evaluate` | One row per test image (5,794) and one column per phrase (32): `image_ids`, `columns`, `attribute_ids`, `species`, `seen_species`, `attribute_labels`, `eligible`, `image_scores_A`, `image_scores_Phi`, `image_scores_linear_probe`, `image_scores_species_frequency`, `full_vocabulary_rank`, `top10_membership`, `top10_boundary_tie`, `top10_columns` |
| `outputs/evaluate/probe_training.json` | `evaluate` | For each of the 27 attributes: training and validation image ids, validation AUROC per C, chosen C, fit status |
| `outputs/evaluate/coverage/` | `evaluate` | `concept_counts.csv`, `species_counts.csv`, `e07_counts.csv`, `image_index.csv`, `audit.json`, and `selection.npz` (eligibility masks, and E07 group codes in `stress_groups`: 0 not used, 1 positive, 2 hard negative, 3 control negative) |
| `outputs/evaluate/run_manifest.json` | `evaluate` | Status, full study settings, package versions, SHA-256 of code, configuration and every output file |
| `outputs/environment_check.json` | `verify_environment.py` | GPU and storage check |

The `E03_E05` folder of this repository reads three of these files: `features.npz` from `<cache-dir>/` (written by `extract`), and `image_results.npz` and `probe_training.json` from `outputs/evaluate/` (written by `evaluate`). It also reads `config/study.json`, `config/concepts.csv` and `config/vocabulary.txt` from this folder, so keys and columns in these files must not be renamed.

## Reference environment

| Item | Version or value |
|---|---|
| Python | 3.12.14 |
| PyTorch / torchvision | 2.7.1+cu126 / 0.22.1+cu126 |
| NumPy / SciPy / scikit-learn | 2.5.2 / 1.18.1 / 1.7.2 |
| Pillow | 12.3.0 |
| CUDA / GPU | 12.6 / NVIDIA RTX A5000 |
| OpenAI CLIP | commit d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 (vendored in `third_party/CLIP`) |
| Feature extraction | batch 64, 4 data-loader workers, 4 threads, cuDNN deterministic, TF32 off |

`requirements.txt` keeps the version ranges of the original study. Other versions run, but the linear probe and float16 image features can differ in low-order digits.

## Seeds, eligibility and resampling

- Base seed 20261028 (`study.json`). Every species-bootstrap interval for a phrase uses `numpy.random.default_rng(20261028 + CUB attribute id)`.
- Intervals are 95% percentile intervals from 1,000 resamples of species (species are the resampling unit). The A minus Phi pooled difference in E01 uses a paired species-cluster bootstrap with the same count and seed; if any resample has only one label, no interval is reported.
- Linear probe: `StandardScaler` + liblinear `LogisticRegression` (max_iter 3000, no class weights), trained only on official training images of the 160 seen species. C is chosen from 0.01, 0.1, 1, 10 on 20% of the training species held out with `GroupShuffleSplit`; both use `random_state = 20261028 + attribute id`. Test labels are never used for training or tuning.
- An image is eligible for a phrase if the CUB certainty of the attribute is at least 3 and one of the phrase's part points is visible and lies at least 2 pixels inside the 224 x 224 center crop. A species enters a within-species comparison if it has at least 5 eligible images with and 5 without the attribute. E07 also requires a certain (certainty at least 3) label and a visible part point for the named other part, and at least 5 positives, 5 hard and 5 control negatives per species (the direct negative-group comparison needs only the two negative groups). Summaries with fewer than 5 species are marked as limited.
- Ranks are mid-ranks over all 5,077 phrases; the displayed Top-10 breaks ties by vocabulary column index, and ties at the 10th place are flagged per image.
- The pilot run draws its images with `numpy.random.default_rng(20261028)`.

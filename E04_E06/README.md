# E04 and E06: explanation-map localization and part-color sentences

This folder holds the code for two experiments of the EZPC evaluation on CUB-200-2011 (CLIP RN50, public EZPC
checkpoint, lambda = 5).

| Experiment | Question |
|---|---|
| E04 explanation map | Does the peak of a concept's explanation map lie on the CUB part that the concept names? |
| E06 part-color sentences | For one image, does the matching score prefer the correct two-part color sentence over a swapped-color or absent-color foil? Includes the phrase-order control and the crop, template and sanity checks. |

Three spaces are compared throughout: the original CLIP space (`clip`), the untrained concept matrix Phi
(`phi`, the CLIP text embeddings of the 5,077 EZPC concept phrases) and the trained EZPC matrix A (`A`).

## Files

| Path | Purpose |
|---|---|
| `xai/e04_localize.py` | E04. Explanation maps, peak location, PCK@0.1 / PCK@0.2, baselines, bootstrap CIs. `--size 448` gives the 14x14 variant. |
| `xai/e06_binding.py` | E06 main run. True sentence vs swapped-color and absent-color foils. `--template` and `--tag` give the template variants. |
| `xai/e06_order.py` | E06 phrase-order control. Scores for AB vs BA order and for neutral rewordings (article, conjunction). Also defines the image/part-pair sampling (`build_rows`) shared with `e06_binding.py` and `data_stats.py`. |
| `xai/e06_order_analysis.py` | E06 phrase-order control, second step: image-level bootstrap CIs, paired differences between spaces, per part-pair table. |
| `xai/e06_sanity.py` | E06 sanity checks: one-phrase color, color-only and class-name discrimination. |
| `xai/e06_crops.py` | E06 crop check: one-phrase discrimination on a square crop around the part vs on the full image. |
| `xai/cub_meta.py` | CUB-200-2011 loader: test image order, labels, per-image part colors used as ground truth, phrase builder. |
| `xai/backbone.py` | CLIP RN50 loader and batched image encoding. |
| `xai/stats.py` | Image-level cluster bootstrap. |
| `xai/paths.py` | Command-line arguments and environment variables for all input and output locations. |
| `xai/figures.py` | Figures and markdown tables for E04 and E06 from the result folders (CPU only). |
| `xai/concept_attr.py` | Auxiliary. Concept-to-attribute mapping (`map_concepts`, imported by E04) and, when run, early previews of E01 and E02 plus a Top-10 label check. See below. |
| `xai/data_stats.py` | Auxiliary. Data counts for E04/E06 and the check behind the failed text-query maps of E04. See below. |
| `scripts/env.sh` | Shared settings sourced by every script. |
| `scripts/setup_env.sh` | One-time environment setup and download of the public EZPC assets. |
| `scripts/run_e04.sh` | E04, 224 input then 448 input. |
| `scripts/run_e06.sh` | E06: order control, main run, template variants, sanity checks, crops. |
| `scripts/run_eval_ckpt.sh` | Auxiliary. EZPC's own `test.py` on the public checkpoint and on Phi. |
| `scripts/run_concept_attr.sh`, `scripts/run_data_stats.sh`, `scripts/run_figures.sh` | Wrappers for the auxiliary scripts and the figures. |

## What the experiments compute

### E04 explanation-map localization

- Units. A test image and a (part, color) attribute such that the CUB label gives that part exactly one color with
  certainty 3 or 4 and the part is visible (`cub_meta.load_cub`), the attribute is covered by at least one EZPC
  concept that names exactly one CUB color word and one part word and no pattern word (`concept_attr.map_concepts`;
  82 concepts, 53 attributes; forehead and nape have no concept), and at least one keypoint of the part falls inside
  the 224x224 center crop. This gives 21,370 rows from 5,436 test images.
- Spatial features. The image is resized (short side 224, bicubic) and center-cropped as in CLIP preprocessing.
  The RN50 layer4 grid (7x7) is passed patch by patch through the value and output projections of the attention
  pool (`v_proj`, `c_proj`), the MaskCLIP-style dense feature used by the EZPC code, and L2-normalized.
- Explanation map (reported). Patch concept scores Z = P M with M = A or Phi. Each patch is normalized over the
  concept axis as in the EZPC heatmap code: divide by the largest absolute concept score of that patch, then subtract
  the mean over concepts. The map of an attribute is the mean of its mapped concept columns (`concept_norm/A`,
  `concept_norm/phi`).
- Peak and distance. The map is upsampled bilinearly to 224x224 and its argmax is the peak. The distance is the
  Euclidean distance from the peak to the nearest visible keypoint of the part (wings, legs and eyes count either
  side), divided by the diagonal of the CUB bounding box. Keypoints and box are mapped into the same 224 crop
  coordinates, so the normalizer is the box diagonal after the resize (the box is not clipped to the crop).
  PCK@0.1 and PCK@0.2 are the fractions of rows with distance below 0.1 and 0.2; the median distance is also
  reported.
- Baselines. A fixed point at the image center (112, 112) and at the bounding-box center. A random-point baseline
  (mean distance of 64 uniform points per row) is stored as a distance only.
- Variants run in the same pass and kept in the output: the unnormalized concept column (`concept/A`,
  `concept/phi`) and maps that use a sentence such as "a black bill" as query (`text/clip`, `text/phi`, `text/A`).
  These did not work: their peaks gather in one corner patch regardless of the phrase (`data_stats.py` holds the
  check), so they are not used as evidence.
- 448 variant. The same field of view is fed at 448x448 (14x14 map). Coordinates and distances stay in 224 crop
  units, so the numbers are directly comparable.
- Extra columns: whether the peak is closer to the target part than to every other visible part, whether it lies
  inside the CUB segmentation mask (only when `segmentations/` is present), and whether it is closer to the target
  than to another part of the same color. Results are also split into the 160 seen and 40 unseen species of the
  EZPC class split.

### E06 part-color sentence discrimination

- Pairs. For every test image, all pairs of ground-truth parts with different colors, at most 10 per image (sampled
  with `random.Random(0)`): 40,468 pairs from 4,880 images.
- Sentences. List format "a red crown, black wings" (main) and bird format "a bird with a red crown and black
  wings". Foils: swap (the two colors exchanged), ctrl1 (first part given a color absent from the image), ctrl2
  (both parts given absent colors). A color counts as present if any `has_*_color` attribute of the image marks it,
  at any certainty.
- Score. s(x, t) = (v M) . (t M) with M in {I, Phi, A}; v is the public EZPC test embedding of the image and t the
  CLIP text embedding of "a photo of {sentence}". The metric is the fraction of pairs where the true sentence scores
  higher than the foil. `avg` (main) compares the means over the two phrase orders, `AB` uses one order.
- Template variants: no prefix (`{}`) and "a photo of a bird, {}.".
- Phrase-order control (`e06_order.py`, same pairs). Compares s(AB) with s(BA) through: z = |s(AB) - s(BA)| divided
  by the standard deviation of the image's scores over a pool of 2,000 sentences, the percentile shift inside that
  pool, the ratio of the order effect to the swap effect, the verdict flip rate (true-vs-swap decision differs
  between the two orders), and the overlap of the top-10 contributing concepts (Phi, A). Neutral rewordings that keep
  the order serve as the reference: article "the" ("the red crown, the black wings") and conjunction ("A and B" or
  "a bird with A, B").
- Sanity checks (`e06_sanity.py`). One phrase "a red crown" vs an absent color (S1) and vs the color of another part
  of the same image (S2), color only "a red bird" vs an absent color (S3), and the true class name vs the other 199
  class names (S4). It also records how much of the difference between two text vectors survives the projection.
- Crop check (`e06_crops.py`). A square crop centered on the part keypoint with side r times the box diagonal
  (r = 0.35, 0.2, 0.5; area outside the image is black), encoded with CLIP, and the S1/S2 comparisons repeated on the
  crop and on the full image.

### Auxiliary scripts

- `concept_attr.py` builds the concept-to-attribute mapping that E04 imports. Run on its own, it writes early
  previews of E01 (attribute AUROC of the image concept score, overall and within species, with a logistic-regression
  probe on CLIP train embeddings and a species-frequency baseline) and E02 (rank of a mapped concept's contribution
  within species, attribute present vs absent), and a Top-10 label check (share of top-10 explanation concepts that
  CUB labels contradict or support, share of ImageNet-vocabulary concepts). These previews are not the code behind the
  reported E01, E02 or E03 numbers.
- `data_stats.py` recounts, with the same selection logic as the experiments, the images, pairs and part-color
  labels used by E04 and E06, and runs the text-query map check of E04 (how often the peak is the same patch for all
  phrases, and the share of the first singular value in Phi and A). It needs a CUDA GPU.
- `run_eval_ckpt.sh` runs the EZPC repository's `test.py` (no training) on the public checkpoint A and on Phi for
  CUB-200-2011 / RN50, to confirm that the checkpoint reproduces the published numbers before the experiments.

## Required inputs

| Variable | Content | Default |
|---|---|---|
| `EZPC_CODE` | Checkout of the EZPC reference implementation. The code imports `load_dataset_config`, `get_text_embs` and `_encode_text` from its `utils` module; `run_eval_ckpt.sh` runs its `test.py`; `setup_env.sh` installs its `environment.yml` packages and the repository itself. The commit of the checkout used for these runs was not recorded; other parts of this release refer to commit f4fb366. | none, must be set |
| `EZPC_ASSETS` | EZPC data root with the layout of the repository's `data/` folder: `CUB-200-2011/embeddings/` (public EZPC embeddings: `RN50_test_embeddings.pt`, `test_ids.pt`, `RN50_concept_matrix.pt`, `RN50_classname_embs.pt`, `splits/class_split.pt`), `CUB-200-2011/config/` (`cub_classes.txt`, `cub_filtered.txt`) and `ImageNet/config/imagenet_filtered.txt`, the last two from the EZPC repository. | `$EZPC_CODE/data` |
| `CUB_ROOT` | CUB-200-2011: `images/`, `images.txt`, `image_class_labels.txt`, `train_test_split.txt`, `bounding_boxes.txt`, `parts/part_locs.txt`, `attributes/image_attribute_labels.txt`, `attributes.txt` (also found under `attributes/` or one level up), and optionally `segmentations/` (used in the original runs, only for the mask column of E04). | `$EZPC_ASSETS/CUB-200-2011` |
| `EZPC_CKPT` | Public EZPC checkpoint `best_A.pth` (CUB-200-2011, RN50, lambda 5). | `$EZPC_CODE/checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth` |
| `CLIP_CACHE` | Download cache for the CLIP RN50 weights, fetched by the `clip` package on first use. | the package default |
| `OUT_DIR` | Root of all outputs. | `results` |
| `PYTHON` | Interpreter of the environment below. | `python` |

The public assets are the Hugging Face dataset `oonat/ezpc-embeddings` (folder `CUB-200-2011/`) and the model
repository `oonat/ezpc-checkpoints` (folder `checkpoints/CUB-200-2011_backbone_RN50*`); `setup_env.sh` downloads
both. CUB-200-2011 itself is not downloaded by the scripts. The rows of `RN50_test_embeddings.pt` must follow the
order of the test images in `train_test_split.txt`; `e06_order.py` asserts the label order and re-encodes 32 images
to check it. E04 and the crop check read the CUB images; the other E06 parts use the cached embeddings and the CUB
annotations.

Every Python script also takes the locations as arguments (`--ezpc_code`, `--ezpc_assets`, `--cub_root`, `--ckpt`,
`--out` or `--res`); see `--help`.

## Running

Set the variables (or edit `scripts/env.sh`), then run from this folder:

```
export EZPC_CODE=../ezpc            # EZPC checkout; the other locations default from it
bash scripts/setup_env.sh           # once, inside a fresh Python 3.10 environment
bash scripts/run_eval_ckpt.sh       # optional starting-point check
bash scripts/run_e04.sh             # E04: 224 input, then 448 input (or: run_e04.sh 224 | 448)
bash scripts/run_e06.sh             # E06: order, binding, templates, sanity, crops (or one of these names)
bash scripts/run_data_stats.sh      # optional counts and the text-query map check
bash scripts/run_concept_attr.sh    # optional previews
bash scripts/run_figures.sh         # figures and tables into $OUT_DIR/figures
```

`run_e06.sh order` runs `e06_order.py` and then `e06_order_analysis.py`, which reads the order control's `rows.csv`.
All other steps are independent. Each experiment script expects one CUDA GPU (`--device cuda` is the default of
the Python scripts); the figures run on CPU.

## Outputs

| Folder | Files |
|---|---|
| `$OUT_DIR/e04/`, `$OUT_DIR/e04_448/` | `summary.json` (per map: median distance, PCK@0.1, PCK@0.2 and extra columns with 95% CIs; paired PCK@0.2 differences; seen/unseen split; per part), `rows.json` (one record per image and attribute), `examples/` (heatmap examples for the figures: cropped images and `examples.json`) |
| `$OUT_DIR/e06/` | `summary.json`, `rows.csv` (main template), `summary_noprefix.json`, `rows_noprefix.csv`, `summary_birdprefix.json`, `rows_birdprefix.csv`, `sanity.json`, `crops_r0.35.json`, `crops_r0.2.json`, `crops_r0.5.json` |
| `$OUT_DIR/e06_order/` | `summary.json`, `rows.csv` (from `e06_order.py`), `analysis.json`, `part_pairs.csv` (from `e06_order_analysis.py`) |
| `$OUT_DIR/concept_attr/` | `concept_attr.json` (mapping, `e01`, `e02`, `top10_check`), `e02_groups.json` |
| `$OUT_DIR/data_stats.json` | data counts (`e06_pairs`, concepts, part colors) and `text_map_check` |
| `$OUT_DIR/eval_ckpt/{A,Phi}/` | `CUB-200-2011_RN50_results.txt` written by EZPC's `test.py` |
| `$OUT_DIR/figures/` | `e04_pck.png`, `e04_by_part.png`, `e04_heatmaps_e04.png`, `e04_heatmaps_e04_448.png`, `e04_split_table.md`, `e06_bars.png`, `e06_crops.png`, `e06_crops_table.md`, `e06_order_baseline.png`, `e06_order_pairs.png` |

## Environment

- One NVIDIA RTX A5000 GPU.
- Python 3.10 with `setuptools<70`, the pip packages listed in the EZPC repository's `environment.yml` (they
  provide PyTorch, the OpenAI `clip` package with torchvision, and `open_clip`), and the EZPC repository installed
  in editable mode, as done by `scripts/setup_env.sh`. Exact package versions were not recorded separately for these
  runs. Other parts of this release use OpenAI CLIP commit d05afc4.
- NumPy 1.x. Under NumPy 2 the promotion rules for NumPy scalars change: in `e04_localize.py` the peak distances
  would be computed in float32 instead of float64, which can move rows across the PCK thresholds, and writing
  `rows.json` fails. The original runs used NumPy 1.x semantics.
- `figures.py` needs matplotlib and Pillow; its labels are in Korean and use the Noto Sans CJK JP font when
  installed.
- `setup_env.sh` uses the Hugging Face command line tool `hf`.

## Seeds and resampling

- Confidence intervals: 95% percentile intervals from an image-level cluster bootstrap (`stats.ImageBootstrap`):
  images are resampled with replacement and all rows of a drawn image are kept; 1,000 resamples, seed 0. Differences
  between spaces or maps are computed on the same resamples (paired).
- E04: random-baseline points `np.random.default_rng(0)`; heatmap example selection `np.random.default_rng(1)` with
  probability 0.01 per row and at most 4 per part (figures only).
- E06: pair sampling and absent-color draws `random.Random(0)`; order-control sentence pool
  `torch.Generator().manual_seed(0)`; sanity and crop foil draws `random.Random(0)`.
- `concept_attr.py`: the species-frequency baseline adds an unseeded `torch.rand` jitter of size 1e-6 to break ties,
  so this auxiliary number can vary slightly between runs.

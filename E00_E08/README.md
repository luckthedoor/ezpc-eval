# E00 and E08: prediction preservation and the lambda sweep

This folder holds the code for two experiments on CUB-200-2011 with CLIP RN50 and EZPC.

| Experiment | Purpose |
|---|---|
| E00 | Prediction preservation. How often EZPC (scores v_x A A^T t_k^T) predicts the same species as CLIP zero-shot (v_x t_k^T) on the public evaluation embeddings of the 5,794 CUB test images, together with the accuracy of both models and of the untrained A = Phi^T. |
| E08 | Lambda sweep. Retrain the concept matrix A for lambda in {0, 0.01, 0.1, 1, 5, 10, 100, 1000} with everything else fixed, and measure accuracy, agreement with CLIP and concept-attribute AUROC for each lambda. |

Here v_x is a normalised image embedding, t_k the text embedding of "a photo of {species}", Phi (m x d, m = 5,077,
d = 1024) the matrix of concept text embeddings, and A (d x m) the learned concept matrix.

## Files

| Path | Content |
|---|---|
| `code/e00_agreement.py` | E00. Loads the public embeddings and checkpoint, optionally re-extracts CLIP RN50 embeddings from the original images, checks the image order, computes all E00 metrics and writes the outputs. Also provides `evaluate_source`, which E08 reuses. |
| `code/e08_lambda_sweep.py` | E08. Trains A for each lambda, evaluates it with `evaluate_source`, maps concepts to CUB attributes, computes AUROC, baselines, paired differences against lambda = 0 and the trade-off summary. |
| `code/ezpc_train.py` | Re-implementation of the EZPC training loop (the authors' `train.py` and `model.py`), used by E08. |
| `code/attr_eval.py` | Concept-to-attribute mapping rules, CUB attribute labels, AUROC functions and the two baselines (species prior, linear probe). Used by E08. |
| `code/verify_common.py` | Auxiliary check (not run for the reported results). Imports the EZPC authors' original modules and builds the folder layout their code expects. |
| `code/verify_retrain.py` | Auxiliary check (not run for the reported results). Retrains A with the authors' original training code. See "Auxiliary checks" below. |
| `configs/cub_classes.txt` | The 200 CUB species names in class-id order. |
| `configs/cub_filtered.txt`, `configs/imagenet_filtered.txt` | EZPC concept phrases. Their union, deduplicated and sorted, gives the 5,077 rows of Phi in order. |
| `configs/LICENSE_EZPC` | MIT license of the EZPC code release; the three files above are copied unchanged from that release. |
| `scripts/run_e00.sh`, `scripts/run_e08.sh` | Launchers for a single workstation with one GPU, configured through environment variables. |

## Required inputs

### Public EZPC embeddings (CLIP RN50)

From the EZPC authors' embedding release (Hugging Face dataset `oonat/ezpc-embeddings`), folder
`CUB-200-2011/embeddings/`. Set `EZPC_ASSETS` to the folder that contains `CUB-200-2011/embeddings/`.

| File | Content | Used by |
|---|---|---|
| `RN50_test_embeddings.pt` | Image embeddings of the 5,794 CUB test images, in CUB image-id order | E00, E08 |
| `test_ids.pt` | Species label (0-199) of each row of the test embeddings | E00, E08 |
| `RN50_classname_embs.pt` | Text embeddings of "a photo of {species}" for the 200 species | E00, E08 |
| `RN50_concept_matrix.pt` | Phi, 5,077 x 1024 concept text embeddings | E00, E08 |
| `splits/class_split.pt` | Seen (160) / unseen (40) species split | E00, E08 |
| `splits/RN50_seen_test_embs.pt`, `splits/RN50_unseen_test_embs.pt`, `splits/seen_test_ids.pt` | Test embeddings split by seen / unseen species; E00 only checks that they are the full test file split in order | E00 |
| `splits/RN50_seen_train_embs.pt` | Training embeddings of the seen species. E08 trains A on these rows; the reported run had 4,795 rows. The code does not assert the count; it records it as `n_seen_train` in `e08_results.json`. | E08 |
| `RN50_train_embeddings.pt`, `train_ids.pt` | Embeddings of all 5,994 CUB training images and a label file. Optional; E08 uses them only for the training-order check of the linear-probe baseline (see below). | E08 |

### Public EZPC checkpoint (lambda = 5)

From the EZPC authors' checkpoint release (Hugging Face model repository `oonat/ezpc-checkpoints`), the file
`checkpoints/CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000/best_A.pth` (A, 1024 x 5,077).
The scripts look for it at that relative path under `EZPC_ASSETS`; set `EZPC_CKPT` to use another location.

### CUB-200-2011

The official archive `CUB_200_2011.tgz` (md5 97eceeb196236b17998738112f37df78). Set `CUB_ROOT` to the extracted
`CUB_200_2011` folder. E00 reads `images.txt`, `image_class_labels.txt`, `train_test_split.txt` and, for re-extraction,
`images/`. E08 additionally reads `attributes/image_attribute_labels.txt` and `attributes.txt`; the latter is
searched in `CUB_ROOT/attributes/`, in `CUB_ROOT` and in its parent folder (the official archive puts it next to
`CUB_200_2011/`).

### CLIP RN50 (E00 re-extraction only)

The OpenAI CLIP package (`import clip`). `clip.load("RN50")` reads `RN50.pt` from `CLIP_CACHE` if it is there and
downloads it otherwise. With `SKIP_EXTRACT=1`, E00 evaluates only the public embeddings and needs neither CLIP nor the
image files.

### Outputs of E00 used by E08

`run_e08.sh` passes `$OUT_DIR/E00/ours_RN50_embeddings.pt` (override with `OURS_EMBS`). It is used only for the
linear-probe baseline. Without it the baseline is skipped and everything else is unchanged.

## How to run

```bash
export EZPC_ASSETS=data/ezpc_assets      # contains CUB-200-2011/embeddings/ and checkpoints/...
export CUB_ROOT=data/CUB_200_2011
export OUT_DIR=results                   # optional, default: results/ inside this folder
export PYTHON=python DEVICE=cuda         # optional
export CLIP_CACHE=data/clip_cache        # optional

bash scripts/run_e00.sh                  # writes $OUT_DIR/E00
bash scripts/run_e08.sh                  # writes $OUT_DIR/E08, run after E00

E08_SMOKE=1 bash scripts/run_e08.sh      # smoke test: lambda 0 and 5, 100 epochs, 200 bootstrap samples,
                                         # 200 probe steps, writes $OUT_DIR/E08_smoke

# re-evaluate with an edited concept-attribute map, reusing the trained A
E08_ARGS="--reuse_ckpt_dir $OUT_DIR/E08/ckpt --attr_map my_concept_attr_map.csv" bash scripts/run_e08.sh
```

Other variables: `NUM_WORKERS` (E00 data loading, default 8), `SKIP_EXTRACT=1` (E00 without re-extraction). The
scripts check that the input files exist, print the torch version and warn if it is not 2.2.0. Both Python programs
also run directly; see `--help`.

On one RTX A5000, E00 including re-extraction took under a minute, and E08 about 3 minutes per lambda (about
25 minutes in total).

## E00 details

- Candidate sets. GZSL (main): every image is classified among all 200 species and results are split into seen,
  unseen and all images. ZSL (auxiliary): seen images among the 160 seen species, unseen images among the 40 unseen
  species.
- Models: CLIP, EZPC with the public A, and A = Phi^T.
- Metrics: accuracy and harmonic mean H (compared with the published EZPC values 0.457 / 0.473 / 0.465), top-1
  agreement with CLIP, the 2 x 2 table of correct and wrong predictions with an exact McNemar test, accuracy on the
  disagreeing images, agreement given that CLIP is right or wrong, top-5 overlap, Spearman correlation of the 200
  class scores, Kendall tau among CLIP's top 50 classes, KL(CLIP || other) with temperature 1 (cosine scores used as
  logits, as in the EZPC code), agreement by quintile of CLIP's top-1 margin, and the number of distinct predicted
  species.
- Image order. The public embeddings carry no image ids. E00 checks that `test_ids.pt` equals the CUB test labels in
  `train_test_split.txt` order. With re-extraction it also checks, for every public test embedding, that its nearest
  re-extracted embedding is the one at the same position. If the nearest neighbours form a different permutation
  with matching labels, that permutation is used instead. The per-image CSV then gets the CUB image id and path.

## E08 details

Training (`ezpc_train.py`, same as the authors' code): A is initialised to Phi^T. The loss is mse(A, Phi^T) +
lambda * KL(softmax(v T^T) || softmax(v A A^T T^T)) with `batchmean` reduction and no temperature. The class texts
are those of all 200 species. Adam with lr 0.01 runs for 10,000 epochs with batch size 1,000,000, so every epoch is
one full batch. After every step each column of A is renormalised to unit length. The seed is 1234 (Python, NumPy,
torch, deterministic cuDNN). The A kept is the one at the end of the epoch whose mean total loss (computed before
that epoch's update) is lowest, as in the authors' code. Because training is full batch from a fixed start, each
lambda is trained once.

Built-in checks: for lambda = 0 the trained A must equal Phi^T with unit-normalised columns (max abs difference
< 1e-5). For lambda = 5 the retrained A must have mean column cosine >= 0.99 with the public A and |H - 0.465| < 0.005.

Agreement and accuracy are computed with the same `evaluate_source` as in E00, on the public test embeddings, for
Phi^T, every lambda and the public A.

### Concept-attribute AUROC used here

This definition belongs to E08 only. It is not the within-species AUROC of E01, which filters labels and aggregates
differently, so E08 values are compared only across lambda.

- Mapping (`attr_eval.build_concept_map`). Only CUB `has_<part>_color::<color>` attributes are used. A concept is
  mapped when its phrase has exactly one part word and one color, no modifier noun (spot, stripe, tip, ...), no "or"
  and no "-ish" color. Part words are normalised (beak -> bill, chest -> breast, cap -> crown, feet -> leg,
  body/plumage -> primary), and tail maps to upper_tail OR under_tail. In the reported run 95 concepts were mapped to
  60 attribute targets. `concept_attr_map.csv` lists the candidates, and an edited copy can be passed with `--attr_map`.
- Labels from `image_attribute_labels.txt`. An image is positive if the attribute (any attribute of an OR target) is
  marked present. An image is left out for a target only when none of its attributes is present and all are marked
  certainty 1 ("not visible"). Part locations are not checked. A target is used only if the test set has at least 50
  positive and 50 negative images (`--min_pos 50`).
- Score: the image concept score c_x = v_x A[:, j] on the public test embeddings.
- `auroc_overall`: Mann-Whitney AUROC over all valid test images pooled, with ties given average ranks.
- `auroc_within`: positive-negative pairs from the same species only. Species with at least 3 positives and at
  least 3 negatives (`--min_each_class 3`) are used. The U statistics and pair counts of all those species are summed
  before dividing, so species are weighted by their number of pairs rather than averaged.
- `auroc_seen` and `auroc_unseen`: the overall AUROC restricted to images of seen or unseen species.
- `auroc_hardneg`: positives against hard negatives. A hard negative is an image where the target attribute is
  visible and absent but the same color is present on another part (primary color excluded). This is computed only
  with at least 20 hard negatives and 20 positives, and not for primary-color targets.
- Aggregation. Concepts that map to the same target are averaged first, then the mean is taken over targets. The 95%
  CI resamples targets. The paired comparison with lambda = 0 uses per-target differences: mean, bootstrap CI,
  Wilcoxon signed-rank p and the numbers of targets that decrease or increase.
- Baselines that do not depend on lambda. `species_prior` gives each test image the frequency of the attribute in
  the training images of its true species (its within-species AUROC is 0.5 by construction). `linear_probe` is a
  logistic regression on standardised training-image embeddings for all targets at once (1,000 Adam steps, lr 0.01,
  weight decay 1e-4, seed 0), evaluated on the public test embeddings.
- Trade-off: Spearman correlations between lambda, agreement and AUROC over the trained lambdas, and whether each of
  them is monotone in lambda.

### Training-image order check (linear-probe baseline)

The linear probe needs CUB image ids for the training embeddings. `resolve_probe_train` in `e08_lambda_sweep.py`
first checks whether `train_ids.pt` equals the CUB training labels in `train_test_split.txt` order. If not, it matches
each row of `RN50_train_embeddings.pt` to the nearest E00 re-extracted training embedding of the same species, as
given by `train_ids.pt`. The match is accepted only if it is one-to-one and every cosine exceeds 0.8. Otherwise the
probe is trained on the E00 re-extracted embeddings of all 5,994 training images. In the reported run the public
training files did not pass this check (2,674 distinct matches for 5,994 rows, cosine mean 0.77, minimum 0.48), so
the probe used the re-extracted embeddings. For the same reason it cannot be confirmed that
`splits/RN50_seen_train_embs.pt` contains only seen-species images. E08 still trains on that file as published,
because the goal is to reproduce the public A (lambda = 5) and change only lambda.

## Auxiliary checks (not run for the reported results)

`verify_retrain.py` retrains A with the EZPC authors' own `model.EZPC` and `train.optimize_param` instead of
`ezpc_train.py`. It needs the authors' source code at commit f4fb366, which is not included here (`--repo`), and the
E00 file `ours_RN50_embeddings.pt` (`--ours_embs`). `verify_common.py` imports the authors' modules, replacing
`clip`, `open_clip`, `matplotlib` and `tqdm` with empty stubs when they are not installed, and builds the
`dataset_root` layout their code expects as symbolic links under `--local`.

- `--task 0`, `1`, `2`: lambda = 0.1, 5, 100 on `splits/RN50_seen_train_embs.pt`, for comparison with the E08
  checkpoints `ckpt/A_lam_*.pt`. No comparison code is included; the script only saves A.
- `--task 3`: lambda = 5 on a rebuilt seen-species set. Each row of `RN50_train_embeddings.pt` gets the species of
  its nearest re-extracted training embedding (over all species), and rows with a seen species and cosine above
  `--min_cos` (0.9) are kept, provided at least 95% of all rows pass the cosine threshold. Otherwise the E00
  re-extracted seen-species training embeddings are used.

Outputs: `A_task<k>_lam_<lambda>_<mode>.pth` and `info_task<k>_lam_<lambda>_<mode>.json` in `--out_dir`.

## Outputs

E00 (`$OUT_DIR/E00`):

| File | Content |
|---|---|
| `e00_summary.md` | Summary tables (Korean) |
| `e00_results.json` | All metrics and input checks |
| `per_image_{official,ours}_gzsl.csv` | Per test image: predictions, correctness, agreement, ranks, margins, CUB image id and path |
| `per_class_{official,ours}_gzsl.csv` | Per species: accuracy, agreement, number of images predicted as that species |
| `ours_RN50_embeddings.pt` | Re-extracted CLIP RN50 embeddings of all 11,788 images with image ids, labels and train/test flags, plus species and concept text embeddings (only with re-extraction) |

The `ours` files exist only with re-extraction.

E08 (`$OUT_DIR/E08`):

| File | Content |
|---|---|
| `e08_summary.md` | Summary tables (Korean) |
| `e08_results.json` | All metrics, checks, baselines, trade-off, training logs without history, and the full E00-style metrics |
| `e08_per_lambda.csv` | One row per model (phi, each lambda, the public A) |
| `e08_per_concept.csv` | AUROC and cos(A_j, Phi_j) per model and mapped concept |
| `e08_per_image_preds.csv` | Prediction of every model for every test image |
| `concept_attr_map.csv` | Mapping candidates with test positive and negative counts and the `keep` flag |
| `ckpt/A_lam_<lambda>.pt`, `train_log_lam_<lambda>.json` | Trained A and its loss log for each lambda |
| `e08_tradeoff.png` | Agreement against AUROC (skipped if matplotlib is missing) |

## Environment used for the reported results

- PyTorch 2.2.0 with CUDA 12.1 and cuDNN 8 (the official PyTorch 2.2.0 runtime container image), with NumPy and
  Pillow from that image
- SciPy 1.11.4 and matplotlib 3.8.2 (E08)
- OpenAI CLIP package `openai-clip` 1.0.1, with ftfy 6.3.1, regex and tqdm (E00 re-extraction)
- One NVIDIA RTX A5000 (24 GB)

## Seeds and resampling

- E00: `--seed 1234` (torch seed and the NumPy generator for the bootstrap). 95% CIs use 2,000 image-level bootstrap
  resamples (percentile method) for accuracy, accuracy difference and top-1 agreement. One generator is shared, in a
  fixed order, across the seen, unseen and all groups and the models. The McNemar test is exact. Kendall tau uses
  CLIP's top 50 classes.
- E08 training: seed 1234 for every lambda. Evaluation: `evaluate_source` with seed 1234 and 2,000 image-level
  bootstrap resamples for the agreement CI. A second NumPy generator with seed 1234 drives the target-level
  bootstrap (2,000 resamples) for the AUROC CIs and the paired differences against lambda = 0. The linear probe uses
  torch seed 0.
- Smoke mode lowers the bootstrap to 200 resamples and the probe to 200 steps, and trains 100 epochs.

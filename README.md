# Do EZPC's concept explanations reflect the image?

Code for the experiments in our course report "Do EZPC's concept explanations reflect the features of the actual image?
Verifying the visual grounding of concept explanations for CLIP predictions".

EZPC explains a CLIP zero-shot prediction by splitting the class score into contributions of 5,077 concept phrases and
showing the ten largest. We test whether these explanations follow the individual image, using the CUB-200-2011
attribute labels and part locations, CLIP RN50 and the public EZPC checkpoint (lambda = 5). Most comparisons are made
between images of the same species, so that species information alone cannot make an explanation look correct.

## Experiments

| ID | Question | Folder |
|---|---|---|
| E00 | Does EZPC predict the same species as CLIP? | `E00_E08` |
| E01 | Does the image concept score separate images with and without an attribute within a species? | `E01_E02_E07` |
| E02 | Does a phrase's contribution rank rise when the attribute is present? | `E01_E02_E07` |
| E03 | Are the displayed Top-10 phrases true for the image? | `E03_E05` |
| E04 | Does the explanation map peak on the part that the phrase names? | `E04_E06` |
| E05 | Does occluding the named part lower the phrase's score? | `E03_E05` |
| E06 | Do the scores prefer a correct part-color sentence over swapped or unlabeled colors? | `E04_E06` |
| E07 | Does the same color on a different part confuse the scores? | `E01_E02_E07` |
| E08 | How does the weight lambda of the prediction-preservation loss change agreement with CLIP and attribute discrimination? | `E00_E08` |

Each folder has its own README with the required inputs, commands, outputs, package versions and seeds.

## Run order

1. `E01_E02_E07`: extract CLIP RN50 features from the CUB images and run the evaluation. This also writes the features,
   per-image scores and linear-probe records that `E03_E05` reads.
2. `E03_E05`.
3. `E04_E06` and `E00_E08` do not depend on the other folders.

## Inputs

The repository contains code and small configuration files only. The following inputs are not included:

- CUB-200-2011 images and annotations (attributes with certainty, part locations, bounding boxes, train/test split).
- The public EZPC release for CLIP RN50: the concept matrix Phi for 5,077 phrases, the class-name text embeddings, the
  seen/unseen class split, the image embeddings and the trained A (lambda = 5).
- The OpenAI CLIP RN50 weights.

Experiment outputs are not included either. Each folder's README says where it expects these files and how to set the
paths through environment variables or command-line arguments.

## Hardware and software

All experiments ran on a single NVIDIA RTX A5000 GPU. The Python and package versions differ between folders and are
listed in each folder's README.

## Third-party code

- OpenAI CLIP (MIT license) is included in `E01_E02_E07/third_party/CLIP`.
- EZPC (MIT license): reference sources are in `E01_E02_E07/third_party/EZPC` and the concept phrase lists in
  `E00_E08/configs`, each with its license. `E04_E06` and the auxiliary checks in `E00_E08` import a checkout of the
  EZPC code; the folder READMEs name the commit.

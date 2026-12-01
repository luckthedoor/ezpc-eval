# Third-party sources

This folder holds the parts of two public MIT-licensed projects that the evaluation code needs or follows. Each subfolder keeps its original LICENSE file unmodified.

| Folder | Source and pinned version | Use |
|---|---|---|
| `CLIP/` | OpenAI CLIP repository, commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` | Installable `clip` package used to re-extract RN50 image features (`pip install ./third_party/CLIP`). Includes the tokenizer vocabulary. `clip.py`, `model.py` and `simple_tokenizer.py` must match the SHA-256 values in `../config/assets.json`; `features.py` checks this before extraction. |
| `EZPC/` | Official EZPC reference implementation by the EZPC authors, commit `f4fb36694aa159f08258e872b458de7ffba9e7b8` | Reference copy of the model definition (`model.py`) and of the released CUB data handling and CLIP feature extraction (`dataset.py`, `data/extract_clip_features.py`). It is not an entry point; the evaluation runs from `../src/ezpc_eval/`, which follows the same feature normalization. |

The pinned EZPC tensors, the CLIP RN50 weight and the CUB-200-2011 archive are not stored here. Their download locations and SHA-256/MD5 values are in `../config/assets.json`.

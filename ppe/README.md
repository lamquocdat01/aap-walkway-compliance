# PPE (helmet) detection: data pipeline, Kaggle notebooks and model versions

The second business case of the project: detect workers **without a safety helmet**
(factory behaviours 1 and 5, cameras at Outbound and at the raw-material dock).
This folder documents how the PPE model of the AAP platform was built, from
`yolo26s_PPE_01` to the current `yolo26s_PPE_04`, and ships the code that did it.

No images, videos or model weights are stored here. Datasets and weights are
downloaded from their public sources (see [Data](#data)).

## What is in this folder

| Path | What it is | Origin |
|---|---|---|
| `benchmark/` | Two-tier leakage audit, PPE-Unified re-split, eight-point validator, **Kaggle training notebooks** and result files | Snapshot of [`lamquocdat01/ppe-unified-benchmark`](https://github.com/lamquocdat01/ppe-unified-benchmark) at tag `v5.1-ivc` (commit `fb49fbd`), without its `paper/` folder. MIT licence, see `benchmark/LICENSE` |
| `aap_finetune/` | The earlier fine-tuning attempt (PPE_01 to PPE_02): Kaggle notebook, dataset download and merge, fine-tune and comparison scripts | AAP platform, `notebooks/` and `tools/` |
| `integration/ppe_classes.py` | Name-based class id resolution used by the helmet checker | AAP platform, `ai_engine/core/ai_modules/` |
| `results/` | `PPE04_vs_PPE01_eval.md` and its raw JSON: the comparison that justified switching models | AAP platform, `ai_engine/results/` |

`benchmark/SHA256SUMS` is the upstream file and still lists the `paper/` files that
are not copied here. The upstream repository is the reference; this snapshot is for
the course submission.

## Pipeline, mapped to the rubric (C1)

| Rubric item | Step | Code |
|---|---|---|
| Data ingestion and preprocessing | Three public Roboflow sources (7,035 + 5,140 + 30,911 images, CC BY 4.0); taxonomy unified to 12 classes (6 compliance/violation pairs); cross-source MD5 de-duplication; background images capped at 10%; letterbox to 640 x 640 | `benchmark/audit_v2/`, `benchmark/scripts/stratified_resplit.py` |
| Feature engineering | DINOv2 ViT-S/14 embeddings, 64-bit flip-invariant pHash and frame adjacency, used to group near-duplicate images into scenes (1,770 groups) | `benchmark/audit_v2/features.py`, `pairs.py`, `calibrate.py` |
| Model training and evaluation | Group-aware 70/20/10 split (seed 42); YOLO26s and RT-DETR-L, 30 epochs, 640 px, repeat-factor sampling, on Kaggle T4; eight-point validator must pass before a release | `benchmark/notebooks/`, `benchmark/kaggle/`, `benchmark/validator/` |
| Experiment tracking (equivalent) | Per-file manifest, `SHA256SUMS`, corrections log, per-run `state.json`, result CSV/JSON and per-image predictions committed under `benchmark/results/` | `benchmark/results/` |

MLflow is used for the Walkway pipeline of this repository (`pipeline/`). The PPE
runs were tracked with the files above; logging them to MLflow is future work.

## Kaggle notebooks

All training ran on Kaggle because no local GPU was available.

| Notebook | Purpose |
|---|---|
| `benchmark/notebooks/01_CNN_YOLO26_FRCNN_VGG_ResNet.ipynb` | YOLO26s, Faster R-CNN, VGG16/ResNet50: hyper-parameter search on validation, final run |
| `benchmark/notebooks/03_Transformer_RTDETR_ViT.ipynb` | RT-DETR-L and ViT classifiers |
| `benchmark/notebooks/E2_LeakyVsClean_YOLO26s.ipynb`, `E2b_...RTDETR.ipynb` | Measures the score inflation caused by train/test leakage |
| `benchmark/notebooks/E3_CrossDataset_SH17.ipynb` | Out-of-domain test on SH17 |
| `benchmark/notebooks/E4_MultiSeed_YOLO26s.ipynb` | Seeds 0, 1, 2. **`PPE_04` is the seed-2 checkpoint of this notebook** |
| `benchmark/notebooks/E5` to `E9` | Ablations (repeat-factor sampling, resolution) and per-class evaluation |
| `benchmark/kaggle/make_t4_notebooks.py`, `make_t4_2_notebooks.py` | Generate the notebooks for the v1 versus v1.1 retraining |
| `aap_finetune/kaggle_ppe_finetune.ipynb` | The earlier PPE_01 to PPE_02 fine-tune (kept for the record, see below) |

How to run one: create a Kaggle notebook with a T4 GPU, add the dataset as input,
then "Save & Run All". Each notebook has a `QUICK_TEST` switch for a smoke run of a
few minutes. A Kaggle session ends after 12 hours, so the notebooks write
`state.json` and `last.pt`; upload them as a dataset and add it as input to resume.

Notebooks that download from Roboflow need `ROBOFLOW_API_KEY`. Store it in
**Kaggle Secrets** or in the environment. Never write a key into a notebook or script.

## Model versions

| Version | Training data | Training | Result |
|---|---|---|---|
| `PPE_01` (Feb 2026) | One Roboflow dataset (source C), 8 classes | YOLO26s, 50 epochs, Kaggle | Validation mAP@50 0.946, but the validation split leaks. On SHEL5K: 0.697, recall 0.518 |
| `PPE_02`, `PPE_03` | SH17, CHV, SHEL5K and Construction-PPE merged to the 8-class schema | Fine-tune from PPE_01, 10 layers frozen, AdamW, 30 epochs, about 12 h on a Kaggle P100 | mAP@50 = 0.000 on every test set. Unusable, removed from the platform. The project notes record a training collapse and no root cause |
| `PPE_04` (Aug 2026) | PPE-Unified v1: sources A, B and C, 12 classes, 12,566 training images, group-aware split | Trained from the YOLO26s base, 30 epochs, hyper-parameters tuned on validation, test split used once | mAP@50 0.897 on the 8 classes shared with PPE_01 (PPE_01: 0.796) |

### Which data was used for training and for testing

| Measurement | Train set | Test set | mAP@50 |
|---|---|---|---|
| PPE_01 at training time | Source C, augmented before splitting | Validation split of source C | 0.946 (inflated) |
| PPE_01, independent | same | SHEL5K, 750 test images, classes helmet and no_helmet | 0.697 |
| PPE_04 | PPE-Unified v1 train, 12,566 images | PPE-Unified v1 test, 1,795 images, 5,114 boxes | 0.794 (12 classes) |
| Out of domain | no further training | SH17, 300 images | 0.128 (PPE_01), 0.172 (PPE_04) |
| System level | no further training | Videos `PPE_Check.mp4`, `Production.mp4` | alert counts |

### PPE_04 against PPE_01 (same test split, AP@50)

| | PPE_01 | PPE_04 |
|---|---|---|
| 8 shared classes | 0.796 | **0.897** |
| helmet | 0.728 | **0.950** |
| no_helmet | 0.742 | **0.930** |
| Source A (construction sites) | 0.650 | **0.948** |
| Source B (hard images) | 0.146 | **0.525** |
| Source C (the data PPE_01 was trained on) | **0.977** | 0.935 |

Both models are YOLO26s with about 10 M parameters, so latency does not change.
Full report: [`results/PPE04_vs_PPE01_eval.md`](results/PPE04_vs_PPE01_eval.md) (in Vietnamese).

## Difficulties met

- **Dataset choice.** Source C is augmented before it is split, so one original
  image appears 3 to 16 times across train and test. Every source uses its own
  label names. SH17 is non-commercial, so it can be a test set only.
- **Training on Kaggle.** Sessions stop after 12 hours; checkpoint and resume are
  mandatory. Two fine-tuning runs (PPE_02, PPE_03) produced unusable models.
- **Evaluation.** A validation score of 0.946 became 0.697 on an independent test
  set. Scores drop sharply out of domain (SH17), so fine-tuning on real camera
  images is still needed.
- **Integration.** Class ids differ between models: in PPE_04, id 2 is `vest` and
  id 6 is `goggles`, where PPE_01 has `helmet` and `no_helmet`. Hard-coded ids fail
  silently, so ids are resolved by class name (`integration/ppe_classes.py`,
  covered by `tests/unit/test_ppe_classes.py`).

## Known limitations

- The PPE-Unified **v1** split used for PPE_04 passes identifier and MD5 checks but
  still shares near-duplicate scenes between train and test. On the stricter
  **v1.1** split the same architecture reaches mAP@50 0.580 instead of about 0.80.
  The 0.794 above is therefore optimistic. See `benchmark/README.md` (erratum).
- The per-class thresholds (helmet 0.30, no_helmet 0.15) were calibrated on PPE_01
  and have not been swept again for PPE_04.
- The Jetson edge box still runs PPE_01; the TensorRT engine for PPE_04 is not built.
- The scripts in `aap_finetune/` expect the AAP platform layout (`ai_engine/models/`,
  `data/training/`) and are provided as a record, not as a runnable package.

## Data

- PPE-Unified v1-fix and v1.1 (CC BY 4.0): https://doi.org/10.34740/KAGGLE/DSV/21512695
- PPE-Unified v1: https://www.kaggle.com/datasets/quocdatlam/ppe-unified-v1
- Sources and attribution: see `benchmark/README.md`, section "Source data & attribution".

# Pretrained Model Cards

Per-model documentation for the 6 pretrained segmentation models: training data, input modality, labels, validation metrics and known limitations. Download & import: [README](README.md#pretrained-models--sample-data). (中文版：[docs/models.md](../models.md))

> **Standing notice**: all models below are research/education prototypes — **not medical devices, prohibited from clinical use**. All are nnU-Net v2 (`3d_fullres`, fold 0). The weights are research-only; resale or use in commercial medical services is prohibited.

## Data sources & licensing

All 6 models were trained on the public [Medical Segmentation Decathlon (MSD)](http://medicaldecathlon.com/) dataset, licensed **CC-BY-SA 4.0** (attribution and share-alike required). When citing the data, also cite:

- Simpson et al., *The Medical Segmentation Decathlon*, Nature Communications 13, 4128 (2022); data paper: [arXiv:1902.09063](https://arxiv.org/abs/1902.09063)
- Isensee et al., *nnU-Net*, Nature Methods 18, 203–211 (2021)

The MSD test-set labels are not public, so apart from hippocampus the validation metrics **will be added after measurement on held-out validation sets**; this document never reports unmeasured numbers.

## Model overview

| Model (`--name`) | Description | Dataset | Modality | Labels |
|---|---|---|---|---|
| `hippocampus-nnunet` | Hippocampus MRI segmentation | MSD Task04 (Vanderbilt University Medical Center) | MRI | Anterior / Posterior |
| `Task02_Heart` | Left atrium MRI segmentation | MSD Task02 (King's College London) | MRI | left atrium |
| `Task05_Prostate` | Prostate zonal MRI segmentation | MSD Task05 (Radboud University Medical Centre) | MRI (T2+ADC dual-channel) | PZ / TZ |
| `Task07_Pancreas` | Pancreas & lesion CT segmentation | MSD Task07 (Memorial Sloan Kettering Cancer Center) | CT (portal venous) | pancreas / cancer |
| `Task09_Spleen` | Spleen CT segmentation | MSD Task09 (Memorial Sloan Kettering Cancer Center) | CT | spleen |
| `Task10_Colon` | Colon cancer primary CT segmentation | MSD Task10 (Memorial Sloan Kettering Cancer Center) | CT | colon cancer primaries |

> Model names ≠ diagnostic conclusions: these models output **organ/structure masks**. For example, `Task10_Colon` segments the annotated primary-tumour region — it cannot diagnose colon cancer. Diagnosis, staging and care decisions belong to clinicians.

## hippocampus-nnunet

- **Dataset**: MSD Task04_Hippocampus, 394 3D MRI volumes (263 training + 131 testing), Vanderbilt University Medical Center;
- **Target**: the anterior (Anterior) and posterior (Posterior) parts of the hippocampus, two adjacent small structures;
- **Input**: single-channel MRI;
- **Validation metrics** (52-case held-out set, measured with `medsegreport validate`):

| Metric | Anterior | Posterior | Combined |
|---|---|---|---|
| Dice | 0.902 | 0.885 | **0.912** |
| IoU | 0.823 | 0.795 | 0.840 |
| Hausdorff95 (mm) | 1.21 | 1.15 | 1.03 |

- **Known limitations**: single-center MSD training distribution; performance on atrophic, post-surgical or lesion-bearing hippocampi is unevaluated; no left/right laterality labels (each volume is one hemisphere's anterior/posterior parts).

## Task02_Heart

- **Dataset**: MSD Task02_Heart, 30 3D MRI volumes (20 training + 10 testing), King's College London;
- **Target**: left atrium;
- **Input**: single-channel MRI;
- **Validation metrics**: to be added after measurement;
- **Known limitations**: only 20 training cases with high variability; cross-vendor/cross-sequence generalization limited.

## Task05_Prostate

- **Dataset**: MSD Task05_Prostate, 48 4D MRI volumes (32 training + 16 testing), Radboud University Medical Centre;
- **Target**: prostate transitional zone (TZ) and peripheral zone (PZ);
- **Input**: T2-weighted + ADC dual-channel (upload the pair in channel order);
- **Training**: nnUNetTrainer official default, 1000 epochs;
- **Validation metrics**: to be added after measurement;
- **Known limitations**: large inter-subject variability in MSD prostate labels, some cases without lesion annotation; performance on other datasets (e.g. Prostatex) unevaluated.

## Task07_Pancreas

- **Dataset**: MSD Task07_Pancreas, 420 3D CT volumes (282 training + 139 testing), Memorial Sloan Kettering Cancer Center;
- **Target**: pancreas and pancreatic tumour;
- **Input**: single-channel CT (portal venous phase);
- **Training**: nnUNetTrainer official default, 1000 epochs;
- **Validation metrics**: to be added after measurement;
- **Known limitations**: extreme class imbalance (small pancreas), limited small-lesion recall; degraded performance on non-portal-venous-phase CT.

## Task09_Spleen

- **Dataset**: MSD Task09_Spleen, 61 3D CT volumes (41 training + 20 testing), Memorial Sloan Kettering Cancer Center;
- **Target**: spleen;
- **Input**: single-channel CT;
- **Validation metrics**: to be added after measurement;
- **Known limitations**: large foreground size variation; robustness to post-splenectomy anatomy or large masses unevaluated.

## Task10_Colon

- **Dataset**: MSD Task10_Colon, 190 3D CT volumes (126 training + 64 testing), Memorial Sloan Kettering Cancer Center;
- **Target**: colon cancer primaries;
- **Input**: single-channel CT;
- **Training**: nnUNetTrainer official default, 1000 epochs;
- **Validation metrics**: to be added after measurement;
- **Known limitations**: heterogeneous lesion appearance, possible false negatives; **the model only segments annotated primary-tumour regions — a negative result does not exclude colonic pathology**.

## Reproducing & evaluating

- Training/validation entry points: the `/train` page or CLI `medsegreport train` / `medsegreport validate` ([docs/en/cli.md](cli.md));
- Metrics: Dice / IoU / Hausdorff95 (`medsegreport/train/metrics.py`), per-case and mean written to `runs/<run>/metrics.json`;
- After measuring on your own data, PRs updating this file with per-model metrics are welcome.

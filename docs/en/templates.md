# Report Template Guide

Report drafts are driven by a two-level template system that mirrors how a radiologist reads and writes:

- **Department template**: the role, disease spectrum, terminology, style and constraints ("who writes, with what framing");
- **Exam-type template**: the output fields ("what sections to write"), e.g. findings / impression / differential / basis / uncertainty & review advice.

When generating a report, pick one "department + exam type" pair. In the CLI this is `<department>:<exam>`, e.g. `neuro:hippocampus_mri`. (中文版：[docs/templates.md](../templates.md))

## Built-in templates

7 departments and 7 paired exam types ship read-only in `configs/templates/`, all including "findings / impression / differential / basis / uncertainty & review advice" fields, with per-organ regional quantification or lesion quantification hints:

| Department ID | Department | Exam type ID | Exam type |
|---|---|---|---|
| `general` | General radiology | `general_segmentation` | General lesion imaging (default) |
| `neuro` | Neuroradiology | `hippocampus_mri` | Hippocampus MRI lesion draft |
| `cardiac` | Cardiovascular imaging | `cardiac_mri` | Left atrium MRI morphology draft |
| `colon` | Colorectal imaging | `colon_ct` | Colon cancer CT primary draft |
| `pancreas` | Pancreatic imaging | `pancreas_ct` | Pancreas CT parenchyma & lesion draft |
| `prostate` | Prostate imaging | `prostate_mri` | Prostate MRI zonal lesion draft |
| `spleen` | Splenic imaging | `spleen_ct` | Spleen CT lesion draft |

The default pair `general:general_segmentation` also renders legacy reports; old reports need no migration.

## Template manager page

Open `http://127.0.0.1:7866/templates` (top-bar "report template manager"):

- Create / edit / delete your own department and exam-type templates;
- JSON import/export for backup and cross-environment sharing;
- Built-in templates are read-only and serve as starting points;
- The inference page keeps only template **selection** and pair preview; editing happens in the manager page.

## Storage location

- User templates live in `~/.config/medsegreport/templates/` (directory 0700, files 0600), outside the repository;
- Override with `MEDSEGREPORT_USER_TEMPLATES`.

## Selecting templates in the CLI

```bash
medsegreport report --quant runs/<run>/quant.json --template neuro:hippocampus_mri
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0 \
  --template neuro:hippocampus_mri
```

## Compliance boundaries (system-enforced, templates cannot override)

- Outputs must list the diagnostic basis and uncertainties, and present themselves as draft support that cannot replace a clinician's diagnosis;
- Fabricating history, symptoms, laboratory results or normal reference ranges is prohibited;
- The `review_required=true` marker and the disclaimer are always preserved;
- The current input only contains segmentation imaging and quantification — no history or lab data — so results are imaging-led diagnostic leanings and differentials, prohibited from direct use in care decisions.

# Inference Workbench User Guide

For everyday users: a walkthrough of every area of the workbench at `http://127.0.0.1:7866`. Installation and quick start: [README](README.md). (中文版：[docs/usage.md](../usage.md))

## Workflow overview

```
Pick a model → upload volume → infer (mask + quantification) → curate & select slices → generate report draft → download results
```

## 1. Pick a model

The "published models" list is maintained automatically by the server: imported pretrained models appear by name — **just pick one**. Pretrained models show a Chinese display name in the dropdown (e.g. "海马体 MRI（hippocampus-nnunet）") so non-medical users can identify them; custom-trained models fall back to their raw name, and you can set one at import with `medsegreport import-model --display-name "<display name>"`. Refresh the page to see newly imported models.

On first start, the service auto-downloads pretrained models and sample cases from ModelScope (a "sample resource preparation" card at the top shows the progress bar; a one-click retry is available on failure). Models appear in the list as downloads complete. When models are imported but sample cases are missing, startup and retry also fetch the missing samples.

## 2. Upload & infer

- **Sample case (default)**: selecting a model auto-fills its sample case (e.g. `hippocampus_002_0000.nii.gz` for hippocampus; prostate comes with T2 and ADC channel files). Keep it checked and click "Upload & infer" — no data preparation needed;
  - If a model has no sample case, the page shows a hint: pretrained models get a "download sample data" button; custom-trained models require uploading your own NIfTI;
- **Your own case**: uncheck "use sample case" and pick 3D NIfTI files (`.nii` / `.nii.gz`, ≤512 MB total);
  - **Single-channel models**: pick one file;
  - **Multi-channel models** (e.g. prostate T2+ADC): pick multiple files in channel order, or one 4D NIfTI;
- After clicking "Upload & infer", the Web produces the mask and quantification only — **the LLM is never called automatically**. Whether to generate a report is your explicit decision in step 4.

## 3. 3D segmentation view

After inference, the top of the "results & report" area shows an interactive 3D isosurface of the mask (marching cubes per label, colors matching the 2D slice wall):

- Left-drag to rotate, mouse wheel to zoom;
- Toggle label visibility per label;
- The axis-arrow indicator in the lower-left corner follows the camera (+X sagittal red / +Y coronal green / +Z axial blue, negative directions as dark stubs).

Large volumes are automatically downsampled; the status bar states when downsampling/truncation kicks in. Regular cases need no downsampling and render in sub-seconds. Assets are generated and cached on first access; later views hit the cache.

## 4. Curate and select slices

Combined filters follow radiologist reading habits:

- **Plane**: axial (Z) / coronal (Y) / sagittal (X);
- **Interval sampling**: sample every N slices; the wall shows at most 36 slices per query; skipped lesion-peak slices are re-inserted with an orange highlight;
- **Lesion area**: each slice shows lesion voxel count and ratio; supports a minimum-area threshold, descending-area sort and peak-slice highlight (the wall defaults to descending area, switchable to slice order);
- **Enlarge & verify**: open a thumbnail and browse slice by slice with the slider or "prev/next"; switch overlay / image / mask display.

Selections are capped by "max slices sent to the LLM" (0–10), editable and saveable directly in the curation area.

## 5. Generate the report draft

1. Pick a **department template** and an **exam-type template** (see [docs/en/templates.md](templates.md); the default pair is "general radiology + general lesion imaging");
2. Confirm the selected slices and click "**generate report with selected slices**";
3. The selected slice images are sent to your configured LLM service; the draft is rendered per the template fields (findings / impression / differential / basis / uncertainty & review advice).

The slices actually used are recorded in `report.json` under `selected_slices` for auditability.

> The report always carries a "human review required" marker and a disclaimer; it is a draft, not a substitute for a clinician. Without an LLM configured the report status is `disabled` (mask & quantification are unaffected); on call failure it is `failed` (details in the log) — mask downloads still work.
>
> **Reports without slices**: if no slices were selected (or the CLI auto-report sent none), the LLM writes findings/impression/differential **from quantification only** — it has not seen any image. Such drafts are markedly less reliable; the draft itself states that no original images or key slices were provided. For image-reading drafts, generate the report **after selecting slices**. Verify via `selected_slices` in `report.json` (empty = no images sent).

## 6. Download area

At the very bottom of the "results & report" area (after the draft — no scrolling up):

| File | Contents |
|---|---|
| `mask.nii.gz` | Segmentation mask (same shape and affine as the input) |
| `quant.json` | Quantification: per-label volume, ratio, bounding box, centroid, connected components |
| `report.json` | Report draft and the slices sent to the LLM |
| `report.pdf` | Full report PDF (case info, quantification table, draft, disclaimer, slice images) |
| "Export selected slices ZIP" | Selected slices bundled (`selected_slices.zip`) for offline review |

## 7. Do the same from the CLI

Everything the page can do, the CLI can do too; `medsegreport infer` generates a report draft by default (`--no-report` to skip). Command reference: [docs/en/cli.md](cli.md).

## FAQ

- **"Sample resource preparation" shows a failure**: the server cannot reach ModelScope; check the network and click "retry auto-download", or download and import manually per [README](README.md#manual--offline-model-installation) (`MEDSEGREPORT_AUTO_DOWNLOAD=0` disables auto-download entirely).
- **Report status `disabled`**: no LLM configured/enabled; configure per [docs/en/llm.md](llm.md) and retry. Mask & quantification are unaffected.
- **Report status `failed`**: the LLM call failed (network / auth / response format); check `runs/logs/medsegreport.log` for details, fix and regenerate.
- **Generic draft full of "no original images provided"**: no slices were sent (`selected_slices` empty in `report.json`). Select slices in the wall and regenerate — see "Reports without slices" above.
- **Upload failed**: verify 3D NIfTI, total size ≤512 MB, and channel order for multi-channel inputs.
- **3D view mentions downsampling/truncation**: the volume triggered automatic downsampling or the triangle cap; the view stays interactive — expected behavior.
- **New model not visible**: refresh after importing; confirm with `medsegreport list`.

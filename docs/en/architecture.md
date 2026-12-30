# MedSegReport Architecture

(中文版：[docs/architecture.md](../architecture.md))

## Design goals

MedSegReport is a self-contained 3D medical image segmentation + LLM report drafting system that keeps only the "3D segmentation train/validate/infer + LLM report draft" main line. It stays lightweight not by deleting features but by **narrowing the boundary and removing parallel systems**:

- A single Python package `medsegreport`; a single FastAPI process serves both API and static pages (inference `/`, training `/train`, template manager `/templates`);
- The filesystem is the only state source (no database, no Redis/Celery, no account system);
- Segmentation and reporting are decoupled by the `QuantResult` contract; model backends are decoupled by the `SegBackend` contract;
- Validation reuses the inference path, so "validation metrics" and "actual inference" behave identically;
- Zero npm / zero frontend build chain; pages are native HTML/JS.

## End-to-end data flow

```mermaid
flowchart LR
  A[Raw MSD/nnU-Net dataset] -->|prepare| B[data/datasets/&lt;name&gt;]
  B -->|splits.json| C[train]
  C -->|SegBackend.fit| D[runs/&lt;run&gt;/model/&lt;version&gt;]
  D -->|import-model / train export| E[data/models/&lt;name&gt;/&lt;version&gt;]
  E -->|SegBackend.predict| F[mask.nii.gz]
  F --> G[quantify → quant.json]
  F --> H[SliceSource on-demand render + PNG cache]
  F --> V[visual3d per-label isosurfaces<br/>cached visual3d.json]
  G --> L[Web slice curation wall<br/>axis/interval/area/slice-by-slice preview]
  H --> L
  V --> M[Web 3D segmentation view<br/>native WebGL rotate/zoom/label toggles]
  L -->|clinician-selected slices + max_slices setting| I[report.service]
  T[Template pair<br/>department spec + exam field schema] --> I
  G --> I
  I -->|OpenAI-compatible /chat/completions<br/>text + image_url + template system prompt| J[report.json draft<br/>sections + template + selected_slices]
  G --> P[report.pdf presentation layer<br/>shared by Web/CLI]
  J --> P
  L --> P
  B -->|ground truth| K[validate → metrics.json]
  E -->|same predict path| K
```

## Repository layout

```text
MedSegReport/
├── README.md
├── pyproject.toml / .env.example / .gitignore
├── configs/default.yaml               # YAML defaults
├── configs/templates/                 # built-in read-only templates (departments/, exams/)
├── docs/                              # Chinese docs + docs/en/ English mirror
├── medsegreport/
│   ├── cli.py                         # CLI entry (incl. llm-config / llm-test)
│   ├── config.py                      # YAML + home-dir private config + .env + env vars
│   ├── logging_conf.py                # centralized logging (stderr + rotating runs/logs file)
│   ├── contracts.py                   # all Pydantic contracts
│   ├── storage.py                     # data/model/run directories + atomic writes
│   ├── data/
│   │   ├── dataset.py                 # NIfTI IO, geometry & label validation
│   │   └── prepare.py                 # MSD/nnU-Net raw-format import
│   ├── models/
│   │   ├── base.py                    # SegBackend Protocol & backend resolution
│   │   └── nnunet.py                  # nnU-Net v2 training wrapper + inference + weight import
│   ├── train/
│   │   ├── runner.py                  # train / validate orchestration
│   │   └── metrics.py                 # Dice / IoU / Hausdorff95
│   ├── infer/
│   │   ├── pipeline.py                # end-to-end inference orchestration
│   │   ├── quantify.py                # volume, ratio, bbox, centroid, components
│   │   ├── slices.py                  # slice curation, unified windowing & PNG cache
│   │   └── visual3d.py                # per-label marching-cubes isosurfaces, downsampling & asset cache
│   ├── report/
│   │   ├── llm.py                     # OpenAI-compatible multimodal HTTP client, retries & request logs
│   │   ├── pdf.py                     # PDF presentation layer (CJK CID fonts, tables, sections, slice images)
│   │   ├── prompt.py                  # template system prompt, structured prompt & schema parsing
│   │   ├── service.py                 # report assembly, slice selection, degradation & disclaimers
│   │   └── templates.py               # two-level template loading/validation/saving/import-export & pairing
│   ├── static/
│   │   ├── index.html                 # inference workbench (slice wall, templates, 3D view, report, downloads)
│   │   ├── visual3d.js                # native WebGL isosurface renderer (orbit camera, label toggles)
│   │   ├── templates.html             # standalone template manager page (two-level CRUD/import-export)
│   │   ├── train.html                 # training page (dataset import, training, validation)
│   │   ├── common.css / common.js     # shared styles and job polling/API helpers
│   └── web/
│       ├── app.py                     # FastAPI + single-GPU job lock + slice/report endpoints
│       ├── dataset_upload.py          # dataset zip upload & import
│       └── jobs.py                    # CPU/GPU single-job queue
├── tests/                             # unittest suites (_env.py isolates local config & logs)
├── scripts/                           # ops scripts: dataset_watcher (auto import & train), retrain_official (official-default retraining)
├── data/                              # gitignored: datasets/, models/
└── runs/                              # gitignored: one directory per run + logs/medsegreport.log
```

## Core contracts

### 1. Data & model contracts (`contracts.py`)

- `DatasetSpec`: `channels` (`"0": "MRI"` etc.), `modality`, `labels` (name → integer), `dataset_id` (nnU-Net `DatasetXXX` identifier), `num_training`, `source`. Multi-channel/multi-class are reserved at the contract level.
- `SplitSpec`: `train` / `val` / `test` case-ID lists, stored in `data/datasets/<name>/splits.json`.
- `ModelSpec`: `backend`, `dataset`, `dataset_id`, `configuration`, `folds`, `checkpoint`, `labels`, `device`, stored in `data/models/<name>/<version>/model.yaml`; the optional `display_name` is the Chinese label shown in the workbench dropdown (written from the bootstrap manifest for pretrained models, settable via `import-model --display-name`, falling back to the raw name).

On-disk channel convention: MedSegReport's unified layout is `images/<case>_000.nii.gz`, `_001.nii.gz`; importing nnU-Net raw format maps `_0000` to `_000`, and training maps back to nnU-Net's `_0000`. In-memory convention: `(C, X, Y, Z)` float32 image, `(X, Y, Z)` int16 label/mask.

### 2. Backend contract (`models/base.py`)

```python
class SegBackend(Protocol):
    name: str
    def fit(self, dataset_dir, splits, spec, model_dir, cfg, workspace) -> ModelSpec: ...
    def predict(self, image_paths, weights_dir, out_mask, spec) -> None: ...
```

`nnunet` is the only registered implementation; other backend names (e.g. `unet3d`) raise `NotImplementedError` as a reserved extension point. Any backend only needs to output an int16 NIfTI mask with the same shape and affine as the input; downstream quantification, slices and reporting are fully reused.

### 3. Segmentation → report contract (`QuantResult` / `SliceItem` / `ReportResult`)

`quant.json` is the quantitative bridge between segmentation and the LLM, containing:

- `case_id`, `shape`, `spacing_mm`, `modality`, `model` (name/version/backend);
- `labels[]`: `label`, `name`, `voxels`, `volume_ml` (= voxels × voxel volume / 1000), `volume_ratio`, `bbox_vox`, `centroid_mm`, `components`;
- `key_slices[]`: default slice indices (axial/coronal/sagittal by foreground area) and PNG relative paths;
- `disclaimer`: fixed disclaimer text.

The workbench's slice curation and sending are bridged by three contracts:

- `SliceItem` extends `KeySlice` with `coordinate_mm`, `area_ratio`, `is_peak`, `mode`; `SliceQueryResult` describes one axis's curation result (`axis`, `depth`, `step`, `min_area`, `sort`, `total`, `peak_index`, `limit`, `items`).
- `ReportResult.selected_slices` records the `KeySlice` list actually sent to the LLM (axis/layer/area/PNG path) for auditability; the CLI auto-report records default key slices, the Web records clinician-selected slices.
- `ReportTemplateRef` and `ReportSection`: `report.template` records the department/exam template name and version; `report.sections` stores `key/title/content/required/hint` in template schema order (diagnostic templates include `findings/lesion_summary/diagnosis/differential/basis/uncertainty` etc.); `diagnosis` maps to `ReportResult.impression`, and legacy reports without `sections` fall back to the `findings/impression/recommendation/uncertainty` four fields in Web/PDF rendering for compatibility.
- The LLM sees only the quantification JSON and the selected slice PNGs — never the full 3D volume — reducing token cost and privacy exposure.

### 3.5 3D visualization contract (`Visual3dAsset` / `Visual3dLabelMesh`)

The cached asset returned by `GET /api/runs/{run_id}/visual3d` (`runs/<run>/visual3d/visual3d.json`):

- `case_id`, `shape`, `spacing_mm`, `factor` (actual downsampling step, 1 = full resolution), `truncated` (over triangle-cap marker);
- `labels[]`: per label `name`, `label`, `color` (matching the 2D wall's `COLORS`), `vertices`, `triangles`, plus base64 buffers `positions` (float32, mm), `normals` (float32), `indices` (uint32);
- Generation: `visual3d.py` runs `skimage.measure.marching_cubes` (level=0.5) per binary label; vertex normals accumulated from triangle geometry; per-axis > 256 voxels triggers block-max downsampling; total triangle cap 300000 (step up downsampling first, then proportional truncation with the marker); the asset is atomically written to cache after first generation.

### 4. LLM configuration contract & logging

- Config fields: `enabled`, `base_url`, `model`, `api_key`, `timeout`, `max_slices`, `send_images`, `thinking` (`auto`/`enabled`/`disabled`).
- Merge priority: env vars (incl. `.env`) > user-private config `~/.config/medsegreport/llm.json` (0700/0600, override with `MEDSEGREPORT_USER_CONFIG`) > `configs/default.yaml` / built-in defaults.
- Entry points: CLI `medsegreport llm-config` / `llm-test`; Web `PUT|DELETE /api/llm/config`, `POST /api/llm/test`; `/api/state` returns only the masked key (`api_key_masked`) and its source.
- Default preset: `https://api.deepseek.com` + `deepseek-flash` + `thinking: disabled` + `send_images: true`; `thinking: auto` omits the `thinking` field for compatibility with any OpenAI-compatible service.
- Logging: `medsegreport/logging_conf.py` configures `medsegreport.*` to stderr and `runs/logs/medsegreport.log` (5 MB × 3 rotation), controlled by `MEDSEGREPORT_LOG_LEVEL` / `MEDSEGREPORT_LOG_FILE`; all logs and exceptions have plaintext keys replaced before output.

## Key design decisions

1. **Backend isolation**: nnU-Net training resolves the console entry point via `importlib.metadata` and invokes it with the current interpreter; `nnUNet_raw/preprocessed/results` all point into `runs/<run_id>/nnunet/`, never polluting global nnU-Net directories.
2. **Model version directory = nnU-Net inference directory**: `data/models/<name>/<version>/` contains `plans.json`, `dataset.json`, `fold_<n>/checkpoint_*.safetensors` and is passed directly to `nnUNetPredictor.initialize_from_trained_model_folder` — no conversion needed.
3. **Predictor caching**: a single `validate` reuses one `NNUNetBackend` instance and loads the model once.
4. **Report degradation & credential isolation**: LLM config can be saved via Web/CLI to `~/.config/medsegreport/llm.json` (0700/0600); APIs, CLI and logs return only masked keys; priority env > local > YAML. Without an LLM the report is `disabled`; network/auth/JSON failures yield `failed` with logged errors. Neither ever blocks `mask.nii.gz` / `quant.json` output.
5. **Concurrency control**: one non-blocking GPU lock in the Web process — at most one training/validation/inference job at a time; job state written to `runs/<run_id>/meta.json`, polled via `/api/jobs/{id}`.
6. **Compliance boundary**: all reports carry fixed `review_required=true` and a disclaimer; only anonymized data is processed; images are sent as base64 data URIs to the OpenAI-compatible endpoint — the user must verify the target service's compliance policy.
7. **Observability & transient-failure recovery**: CLI/Web key operations and exception stacks go to `runs/logs/medsegreport.log`; LLM requests are correlated by a short request ID across start/retry/success/failure records with URL, model, image count & bytes, duration and exception type (e.g. `RemoteProtocolError: ...`); only `httpx.TransportError` retries once (max 2 attempts); HTTP 4xx/5xx are not retried to avoid duplicate billing and error masking.
8. **Slice rendering decoupled from sending**: pure functions in `medsegreport/infer/slices.py` (full-volume windowing, area profiles, index selection, single-image rendering) separated from `SliceSource` (NIfTI reading, caching); the Web exposes only curation/rendering/manual-report endpoints; the wall shows at most 36 slices per query, cached in `runs/<run>/slice_cache/`. Full-volume unified windowing makes slice grayscales comparable; voxel-spacing-aware scaling avoids anisotropic stretching; the send cap reuses `llm.max_slices`; Web inference never auto-calls the LLM (`with_report=False`) — the clinician triggers explicitly; the CLI keeps default auto-reporting.
9. **PDF as an independent presentation layer**: `medsegreport/report/pdf.py` consumes only `QuantResult`, `ReportResult` and cached PNGs and returns PDF bytes — no FastAPI/CLI/LLM dependency; Web `GET /api/runs/{id}/report.pdf` and CLI `medsegreport pdf` call the same `render_report_pdf`, keeping text and sent-slice lists consistent with no stale copies. Chinese text uses reportlab's built-in `UnicodeCIDFont("STSong-Light")`, no bundled font files.
10. **Two-level templates with a diagnosis-oriented schema**: `medsegreport/report/templates.py` decouples "department spec (role/spectrum/terminology/style/constraints)" from "exam field schema (key/title/required/hint)"; pairing produces the system prompt and validates output. `build_system_prompt` enforces the global framing ("simulate a radiologist, produce imaging-led leanings and differentials with basis and uncertainty"); templates cannot override the red lines (no fabricated history/exams, human review, disclaimer). Built-in templates are read-only in `configs/templates/`; user/hospital templates live in `~/.config/medsegreport/templates/` (0700/0600, `MEDSEGREPORT_USER_TEMPLATES` override), edited via the `/templates` page with JSON import/export; the inference page only selects and previews. The Web report area and PDF render `sections` generically; the download area is fixed at the bottom; new templates require no code changes.
11. **3D view = pure data adapter + native WebGL presentation**: `infer/visual3d.py` consumes only the mask and `quant.json`, producing per-label marching-cubes assets cached in the run directory (no FastAPI/frontend dependency, no touching of the inference/report chain); `static/visual3d.js` renders with native WebGL (orbit camera + Phong lighting + uint32 index extension with Uint16 fallback + a lower-left small-viewport axis-arrow indicator: three 3D cone arrows with dark stubs for negative directions, camera-linked and not occluding the segmentation) — no third-party JS libraries, keeping the zero build chain. Isosurfaces over volume rendering: discrete labels, small meshes, exact reuse of `COLORS` and a light GPU load. Interaction: drag-rotate, wheel-zoom, label toggles; generation runs on request threads with downsampling/cap constraints and cache hits, never occupying the GPU lock.

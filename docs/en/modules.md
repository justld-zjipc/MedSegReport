# MedSegReport Module Map

A code module map for contributors. Features and usage: [README](README.md); architecture and design decisions: [architecture.md](architecture.md). (中文版：[docs/modules.md](../modules.md))

## Code modules

| File | Responsibility |
|---|---|
| `medsegreport/config.py` | YAML defaults + home-dir private config + `.env` + env vars: merging, validation, saving, masked display |
| `medsegreport/logging_conf.py` | Centralized logging: stderr + rotating `runs/logs/medsegreport.log`, level & path env vars |
| `medsegreport/contracts.py` | All Pydantic contracts (dataset/model/run, slice curation, quantification, report, 3D assets) |
| `medsegreport/storage.py` | `data/`, `models/`, `runs/` path resolution, atomic JSON writes, dataset/model enumeration |
| `medsegreport/data/dataset.py` | NIfTI reading, channel stacking, shape/affine/label validation, mask saving |
| `medsegreport/data/prepare.py` | MSD/nnU-Net raw-format import & split generation |
| `medsegreport/models/base.py` | `SegBackend` Protocol and `get_backend` |
| `medsegreport/models/nnunet.py` | Weight import, nnU-Net v2 training wrapper, predictor caching & inference |
| `medsegreport/train/metrics.py` | Dice, IoU, Hausdorff95 and mean summaries |
| `medsegreport/train/runner.py` | `train` / `validate` orchestration and `meta.json` status records |
| `medsegreport/infer/quantify.py` | Per-label volume, ratio, bounding box, centroid, connected components |
| `medsegreport/infer/slices.py` | Slice curation pure functions, full-volume unified windowing & aspect-ratio rendering, three display modes, `SliceSource` on-demand rendering & cache |
| `medsegreport/infer/visual3d.py` | 3D visualization pure data adapter: per-label marching cubes, downsampling, triangle cap, base64 mesh buffers, run-dir cache |
| `medsegreport/infer/pipeline.py` | Inference → quantification → key slices → report orchestration (CLI auto-reports by default) |
| `medsegreport/report/llm.py` | OpenAI-compatible HTTP client (text + `image_url`), `thinking`/`send_images`, transport retries & request logs |
| `medsegreport/report/templates.py` | Two-level templates (department spec + exam schema) loading/validation/saving/import-export & pairing |
| `configs/templates/` | Built-in read-only department & exam templates |
| `medsegreport/report/prompt.py` | Diagnosis-oriented global constraints + department spec + field schema system prompt, schema parsing & legacy field mapping |
| `medsegreport/report/service.py` | Report assembly, selected-slice sending, template audit trail, disabled/failed degradation |
| `medsegreport/report/pdf.py` | Standalone PDF presentation layer: CJK CID fonts, quantification table, draft, disclaimer & sent slice images, shared by Web/CLI |
| `medsegreport/cli.py` | Subcommand entry: `prepare`/`import-model`/`train`/`validate`/`infer`/`report`/`pdf`/`llm-config`/`llm-test`/`list`/`serve` |
| `medsegreport/web/app.py` | FastAPI endpoints, page routes, single-GPU job lock, slice/3D asset/report/PDF/template endpoints |
| `medsegreport/web/dataset_upload.py` | Training-page dataset zip upload, validation & import scheduling |
| `medsegreport/web/jobs.py` | CPU/GPU background job registry & polling |
| `medsegreport/static/index.html` | Inference workbench: model selection, LLM config, upload & inference, 3D view, slice wall, report & downloads |
| `medsegreport/static/visual3d.js` | Native WebGL isosurface renderer: orbit camera, label toggles, axis-arrow indicator |
| `medsegreport/static/templates.html` | Standalone template manager page: two-level CRUD, JSON import/export |
| `medsegreport/static/train.html` | Training page: dataset import, training, validation |
| `medsegreport/static/common.css` / `common.js` | Shared styles and `api`/`watchJob`/`startJob` helpers |
| `scripts/dataset_watcher.py` | Resident background script: watches `data/datasets/*.tar`, auto-imports, trains and publishes models (state in `runs/dataset_watcher_state.json`) |
| `scripts/retrain_official.py` | Batch-retrains given datasets with nnU-Net official defaults (1000 epochs) and republishes (resumable) |
| `tests/` | unittest suites (`_env.py` isolates local config & logs, files split per module) |

## Common commands

```bash
python -m unittest discover -s tests -v     # unit tests
medsegreport list                           # datasets & published models
medsegreport serve --host 127.0.0.1 --port 7866
medsegreport llm-config --show              # LLM config (key masked)
medsegreport infer --image <case.nii.gz> --model <model> --version <version>
medsegreport report --quant runs/<run>/quant.json --template <department>:<exam>
medsegreport pdf --run runs/<run-id>        # export report.pdf (also a download button on the Web)
tail -f runs/logs/medsegreport.log          # follow the run log
```

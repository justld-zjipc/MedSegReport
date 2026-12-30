# MedSegReport

[中文](../../README.md) | English

A **3D medical image segmentation + multimodal LLM report drafting** toolkit for research and education.

Upload a 3D NIfTI volume → nnU-Net v2 segmentation → interactive slice curation and 3D view → generate a Chinese report draft (imaging findings, diagnostic impression, differential diagnosis) based on the selected slices → export to PDF. The CLI and the Web workbench share the same backend.

> **Important notice**: this project is a research and teaching prototype. It is **not** a medical device and has neither clinical trials nor regulatory approval. All outputs are AI-generated drafts that **must be reviewed by a clinician** and must not be used directly for diagnosis or treatment decisions. Only use anonymized data. When generating a report, the selected slice images are sent to the OpenAI-compatible LLM service you configure — verify its data-compliance policy yourself. The Web workbench listens on localhost only by default; LAN deployment requires an access token (see [docs/en/deployment.md](deployment.md)).

| Inference workbench (3D view + slice curation + report draft) | Report template manager |
|---|---|
| ![Inference workbench](../assets/workspace-infer.png) | ![Template manager](../assets/templates.png) |

## Hardware & system requirements

| Tier | CPU | RAM | GPU (NVIDIA, optional) | Disk | Intended use |
|---|---|---|---|---|---|
| Minimum | 4 cores | 16 GB | 8 GB VRAM | 20 GB | Inference and report generation with small models (e.g. hippocampus) |
| Recommended | 8+ cores | 32 GB | 24 GB (reference: RTX 4090) | 50 GB | Inference with all pretrained models; custom training (default 1000 epochs) |

- Without an NVIDIA GPU, inference falls back to CPU (significantly slower, especially for large CT volumes);
- Disk usage: pretrained models + sample cases ≈ 1.3 GB (auto-downloaded on first start); training datasets and `runs/` artifacts grow with usage;
- Software: Python **3.12+**. Installation below.

## Installation

```bash
conda create -n medsegreport python=3.12 -y && conda activate medsegreport
cd MedSegReport    # repository root

# 1) Install PyTorch for your CUDA version (example: CUDA 12.1; others: https://pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu121
# No NVIDIA GPU: pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2) Install the project (nnunetv2, fastapi and other dependencies are installed automatically)
pip install -e .     # developers: pip install -e ".[dev]"
```

## Quick start

```bash
medsegreport serve    # open http://127.0.0.1:7866
```

On first start, all pretrained models and sample cases (about 1.3 GB, with sha256 integrity checks, imported model by model) are automatically downloaded from ModelScope. A "sample resource preparation" card at the top of the page shows the download progress. When models are already imported but sample cases are missing, startup and "retry auto-download" only fetch the missing samples; completed parts are skipped (idempotent). After that:

1. **Pick a model** from the model list (the hippocampus model is the smallest and ready first);
2. **Use the sample case** — selecting a model auto-fills its sample case (prostate comes with T2+ADC dual channels); click "Upload & infer"; uncheck to upload your own NIfTI files instead;
3. **Generate the report** — follow [docs/en/usage.md](usage.md) to curate slices, select them, generate the draft and export the PDF (configure the LLM first in the "LLM configuration" card, see [docs/en/llm.md](llm.md)).

The whole flow is two commands: `pip install -e .` and `medsegreport serve`.

### Manual / offline model installation

For servers without internet access, disable auto-download and import manually:

```bash
MEDSEGREPORT_AUTO_DOWNLOAD=0 medsegreport serve

pip install modelscope    # or install with pip install -e ".[modelscope]"
modelscope download --model dudulang/MedSegReport-weights --local_dir ./msr-weights
cd msr-weights && sha256sum -c sha256sums.txt && cd ..
unzip msr-weights/models/hippocampus-nnunet-0.1.0.zip -d msr-weights/import/hippocampus-nnunet-0.1.0
medsegreport import-model --source msr-weights/import/hippocampus-nnunet-0.1.0 \
  --name hippocampus-nnunet --version 0.1.0 --dataset hippocampus
```

## Pretrained models & sample data

Pretrained models and sample cases are published on ModelScope: **[dudulang/MedSegReport-weights](https://www.modelscope.cn/models/dudulang/MedSegReport-weights)**. They are downloaded and imported automatically on first server start (see "Quick start"); the table below is for manual/offline import. Sample cases land in `data/samples/<model>/` and are auto-filled in the workbench.

| Model (zip) | `--name` | Description | `--dataset` | Modality |
|---|---|---|---|---|
| hippocampus-nnunet-0.1.0.zip | `hippocampus-nnunet` | Hippocampus MRI segmentation (smallest, try first) | `hippocampus` | MRI |
| Task02_Heart.zip | `Task02_Heart` | Left atrium MRI segmentation | `Task02_Heart` | MRI |
| Task05_Prostate.zip | `Task05_Prostate` | Prostate zonal MRI segmentation (T2+ADC dual-channel) | `Task05_Prostate` | MRI |
| Task07_Pancreas.zip | `Task07_Pancreas` | Pancreas & lesion CT segmentation | `Task07_Pancreas` | CT |
| Task09_Spleen.zip | `Task09_Spleen` | Spleen CT segmentation | `Task09_Spleen` | CT |
| Task10_Colon.zip | `Task10_Colon` | Colon cancer primary CT segmentation | `Task10_Colon` | CT |

Per-model training data, labels, validation metrics and known limitations: [docs/en/models.md](models.md).

### Segmentation examples

All examples below are real outputs of the pretrained models (mask overlaid on the image slice, produced by `medsegreport infer`; colon uses a bundled dataset case, the others use the bundled sample cases):

| Hippocampus (MRI) | Left atrium (MRI) |
|---|---|
| ![Hippocampus](../assets/segment-hippocampus.png) | ![Left atrium](../assets/segment-Task02_Heart.png) |
| **Prostate (MRI, T2)** | **Pancreas (CT)** |
| ![Prostate](../assets/segment-Task05_Prostate.png) | ![Pancreas](../assets/segment-Task07_Pancreas.png) |
| **Spleen (CT)** | **Colon (CT)** |
| ![Spleen](../assets/segment-Task09_Spleen.png) | ![Colon](../assets/segment-Task10_Colon.png) |

## Documentation

| I want to… | Read |
|---|---|
| Understand every area of the workbench (upload / 3D view / slice curation / report / download) | [docs/en/usage.md](usage.md) |
| See training data, metrics and limitations per model (model cards) | [docs/en/models.md](models.md) |
| Configure the LLM (DeepSeek / OpenAI / Ollama / local services) | [docs/en/llm.md](llm.md) |
| Customize report templates | [docs/en/templates.md](templates.md) |
| Deploy on LAN, access tokens, environment variables, troubleshooting | [docs/en/deployment.md](deployment.md) |
| Run inference and reports from the command line | [docs/en/cli.md](cli.md) |
| Understand the internal design | [docs/en/architecture.md](architecture.md) · [docs/en/modules.md](modules.md) |
| 中文文档 | [README.md](../../README.md) |

## Weights & data licensing

- The code is licensed under **Apache-2.0** (see [LICENSE](../../LICENSE));
- The pretrained weights were trained on the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) (MSD), whose data is licensed **CC-BY-SA 4.0**. The weights are therefore **for research and education only**; sharing and derivatives must give attribution and use the same license. Clinical use or commercial medical services are prohibited;
- Per-model data sources and citations: [docs/en/models.md](models.md).

## Tests

```bash
python -m unittest discover -s tests -v
```

- The end-to-end flow (model import → inference → quantification → slice curation → report draft → PDF export → 3D view) was verified on real hippocampus data in a browser;
- 52-case hippocampus validation set: `combined_dice=0.912`, `Anterior_dice=0.902`, `Posterior_dice=0.885`;
- Real `deepseek-flash` calls verified: connection test `OK`, structured Chinese diagnostic drafts generated from real quantification results and the sent slices.

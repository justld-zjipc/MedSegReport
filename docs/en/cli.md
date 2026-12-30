# CLI Command Reference

The CLI and the Web workbench share the same backend; the CLI suits scripting and headless environments. All subcommands support `--help`. (中文版：[docs/cli.md](../cli.md))

## Serve & inspect resources

```bash
medsegreport serve                              # start the Web workbench (default 127.0.0.1:7866)
medsegreport serve --host 0.0.0.0 --port 7866   # LAN deployment (enable a token first, see docs/en/deployment.md)
medsegreport list                               # list imported datasets and models
```

## Import a pretrained model

By default the server auto-downloads and imports pretrained models on first start (`MEDSEGREPORT_AUTO_DOWNLOAD=0` disables this). Use this command for offline environments or targeted imports:

```bash
medsegreport import-model --source <unzipped dir> --name <name> --version <version> --dataset <dataset>
# Optional: set a Chinese display name for the workbench dropdown (omit to show the raw name)
medsegreport import-model --source <unzipped dir> --name <name> --version <version> --dataset <dataset> \
  --display-name "<display name>"
# Example (the quick-start hippocampus model):
medsegreport import-model --source msr-weights/import/hippocampus-nnunet-0.1.0 \
  --name hippocampus-nnunet --version 0.1.0 --dataset hippocampus
```

Parameter table for all 6 pretrained models: [README](README.md#pretrained-models--sample-data).

## Inference & reports

```bash
# Infer and generate a report draft automatically (default behavior)
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0

# Inference only, no report
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0 --no-report

# Pick a report template
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0 \
  --template neuro:hippocampus_mri

# Regenerate a draft from existing quantification
medsegreport report --quant runs/<run>/quant.json
medsegreport report --quant runs/<run>/quant.json --template neuro:hippocampus_mri
```

Differences from the Web: `infer` calls the LLM automatically with default key slices; the Web workbench lets a clinician curate slices and trigger generation manually. Both share the same report service.

> **Note**: slice sending for the CLI auto-report depends on configuration (`send_images` etc.) and is not clinician-curated like the Web. When no slices were sent (`selected_slices` empty in `report.json`), the draft is written from quantification only and its findings/impression/differential **have not seen any image** — for demo and review reference only. For image-reading drafts, use the Web workbench and select slices first ([docs/en/usage.md](usage.md)).

## Export PDF

```bash
medsegreport pdf --run runs/<run-id>                     # writes <run>/report.pdf by default
medsegreport pdf --quant runs/<run>/quant.json --out /path/to/report.pdf
```

The PDF contains case & model info, the quantification table, the draft, the disclaimer and the sent slice images. A clear message is returned when no draft exists yet.

## LLM configuration

```bash
medsegreport llm-config --preset deepseek --enable --api-key <your key>
medsegreport llm-config --show                  # show effective config (key masked)
medsegreport llm-config --clear-key             # clear the key only
medsegreport llm-config --reset                 # remove the locally saved config
medsegreport llm-test                           # short-text connection test
```

Full field reference and choosing between the three config methods: [docs/en/llm.md](llm.md).

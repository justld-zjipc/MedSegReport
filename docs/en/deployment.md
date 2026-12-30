# Deployment & Troubleshooting Guide

(中文版：[docs/deployment.md](../deployment.md))

## Local use (default)

```bash
medsegreport serve --host 127.0.0.1 --port 7866
```

By default the server listens on `127.0.0.1` only, with no user system. **Do not expose the port to untrusted networks without a token.**

## LAN / public deployment

For LAN access (`--host 0.0.0.0`), **always enable an access token first**:

```bash
MEDSEGREPORT_WEB_TOKEN=change-me medsegreport serve --host 0.0.0.0 --port 7866
```

When enabled:

- The browser prompts for the token on first visit (stored in localStorage);
- All `/api` data endpoints (including slice images, reports and downloads) carry the token automatically;
- The static page shell is not intercepted; all data endpoints are protected.

## Environment variables

Set directly or write into the project `.env` (see `.env.example`).

| Variable | Description | Default |
|---|---|---|
| `MEDSEGREPORT_DATA_DIR` | Data root | `<repo>/data` |
| `MEDSEGREPORT_RUNS_DIR` | Runs root | `<repo>/runs` |
| `MEDSEGREPORT_LLM_ENABLED` | Enable LLM reports | `false` |
| `MEDSEGREPORT_LLM_BASE_URL` | OpenAI-compatible endpoint | `https://api.deepseek.com` |
| `MEDSEGREPORT_LLM_API_KEY` | API key | empty |
| `MEDSEGREPORT_LLM_MODEL` | Model name | `deepseek-flash` |
| `MEDSEGREPORT_LLM_TIMEOUT` | Request timeout (seconds) | `60` |
| `MEDSEGREPORT_LLM_MAX_SLICES` | Max slices sent to the LLM (0–10) | `3` |
| `MEDSEGREPORT_LLM_SEND_IMAGES` | Send selected slice PNGs | `true` |
| `MEDSEGREPORT_LLM_THINKING` | `auto` / `disabled` / `enabled` | `disabled` |
| `MEDSEGREPORT_USER_CONFIG` | Override local LLM config path | `~/.config/medsegreport/llm.json` |
| `MEDSEGREPORT_USER_TEMPLATES` | Override user templates dir | `~/.config/medsegreport/templates/` |
| `MEDSEGREPORT_LOG_LEVEL` | Log level (`DEBUG` shows config loading) | `INFO` |
| `MEDSEGREPORT_LOG_FILE` | Custom log file path | `runs/logs/medsegreport.log` |
| `MEDSEGREPORT_WEB_TOKEN` | Web access token (required for LAN) | unset |
| `MEDSEGREPORT_AUTO_DOWNLOAD` | Auto-download pretrained models & samples on first start (ModelScope, ~1.3 GB); `0`/`off` disables | `1` |

LLM config priority: environment variables (incl. `.env`) > locally saved config (Web panel / `llm-config`) > `configs/default.yaml`.

## Logging

- Key operations (config changes, inference, dataset import, LLM requests and failures) from CLI and Web are written to both the console and `runs/logs/medsegreport.log` (5 MB rotation, 3 files kept);
- LLM request logs include request ID, URL, model, image count and bytes, duration, error type and details; transport interruptions are retried once automatically;
- Plaintext API keys never appear in logs.

## Troubleshooting

| Symptom | Cause & fix |
|---|---|
| Report status `disabled` | LLM not enabled; configure per [docs/en/llm.md](llm.md) and retry — mask & quantification unaffected |
| Report status `failed` | LLM call failed; check log details (network / auth / response format), fix and regenerate |
| `RemoteProtocolError: Server disconnected without sending a response` | Server-side transport interruption; the system retried once automatically — if it still fails, check the service |
| Upload/inference failed | Confirm 3D NIfTI, multi-file total ≤512 MB, multi-channel in channel order |
| LAN unreachable | Confirm `--host 0.0.0.0` and `MEDSEGREPORT_WEB_TOKEN` set |
| Config-loading details | Restart with `MEDSEGREPORT_LOG_LEVEL=DEBUG` |

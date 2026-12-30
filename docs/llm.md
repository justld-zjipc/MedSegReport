# 大模型配置指南

报告草稿由 OpenAI 兼容的多模态大模型生成（云端 DeepSeek/OpenAI 兼容服务，或本地 Ollama/vLLM 均可）。掩膜与定量结果**不依赖**大模型，未配置时照常产出。

## 选哪种配置方式

| 你的情况 | 推荐方式 |
|---|---|
| 只想尽快用起来 | Web 页面「大模型配置」卡片：选预设 → 填 API Key → 保存并测试连接 |
| 用本地 Ollama / vLLM | CLI：`medsegreport llm-config --preset ollama --enable` |
| 服务器批量部署 / 脚本环境 | 环境变量或项目 `.env`（变量清单见 [docs/deployment.md](deployment.md)） |

三种方式产出同一份配置，优先级为：**环境变量（含项目 `.env`） > 本地保存配置 > `configs/default.yaml`**。

## Web 页面配置

1. 打开推理工作台，找到「大模型配置」卡片；
2. 选择预设（DeepSeek / 通用 OpenAI 兼容 / 本地 Ollama）；
3. 填写 API Key（本地服务可留空），点「保存并测试连接」；
4. 可在「切片筛选与挑选」区直接修改「最多送模张数」（0~10）并保存。

## CLI 配置

```bash
medsegreport llm-config --preset deepseek --enable --api-key <你的密钥>
medsegreport llm-config --show                  # 查看当前生效配置（密钥脱敏）
medsegreport llm-config --clear-key             # 只清除密钥，保留其他配置
medsegreport llm-config --reset                 # 删除本地保存的配置
medsegreport llm-test                           # 发送短文本测试连接
```

预设内容：

| 预设 | base_url | 默认模型 | thinking |
|---|---|---|---|
| `deepseek` | `https://api.deepseek.com` | `deepseek-flash` | `disabled`（推荐，加快草稿生成） |
| `openai` | `https://api.openai.com/v1` | `gpt-4o-mini` | `auto` |
| `ollama` | `http://127.0.0.1:11434/v1` | `qwen2.5vl:7b` | `auto` |

> `deepseek-flash` 为 DeepSeek API 当前公开发布的正式模型名（对应 DeepSeek-V4.1-Flash，支持图像输入）；部署前可在 [DeepSeek 模型与价格页](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)核对最新模型列表。

## 可配置字段

| 字段 | 说明 |
|---|---|
| `enabled` | 是否启用大模型报告 |
| `base_url` | OpenAI 兼容接口地址（云端或本地均可） |
| `model` | 模型名 |
| `api_key` | API Key（本地服务可留空） |
| `timeout` | 请求超时（秒） |
| `max_slices` | 最多送模切片张数（0~10） |
| `send_images` | 是否随请求发送勾选的切片 PNG |
| `thinking` | `auto` 不发送 thinking 字段 / `disabled` 关闭思考（deepseek-flash 推荐）/ `enabled` 开启思考 |

## 凭据安全

- 凭据保存在 `~/.config/medsegreport/llm.json`（目录 0700、文件 0600），位于项目目录之外；可用环境变量 `MEDSEGREPORT_USER_CONFIG` 覆盖路径。
- 接口、CLI 输出与日志只展示脱敏密钥，明文 Key 不会写入 `report.json` 或任何受 git 追踪的文件。
- 命令行传 `--api-key` 可能留在 shell 历史，建议优先用 Web 面板输入。
- 生成报告时，仅勾选的切片图与定量 JSON 会发送到大模型服务，原始完整 3D 体积不会离开本机；请自行确认目标服务的数据合规策略。

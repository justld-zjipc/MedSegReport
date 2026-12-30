# 部署与排错指南

## 本机使用（默认）

```bash
medsegreport serve --host 127.0.0.1 --port 7866
```

默认仅监听本机 `127.0.0.1`，无用户体系。**请勿将未启用令牌的端口暴露到不可信网络。**

## 局域网 / 公网部署

如需局域网访问（`--host 0.0.0.0`），**务必先启用访问令牌**：

```bash
MEDSEGREPORT_WEB_TOKEN=change-me medsegreport serve --host 0.0.0.0 --port 7866
```

启用后：

- 浏览器首次访问会弹出令牌输入框（保存在浏览器 localStorage）；
- 之后所有 `/api` 数据接口（含切片图、报告与各结果下载）自动携带令牌；
- 静态页面壳不拦截，数据接口全部受保护。

## 环境变量清单

可写入项目 `.env`（参考 `.env.example`），也可直接设置。

| 变量 | 说明 | 默认 |
|---|---|---|
| `MEDSEGREPORT_DATA_DIR` | 数据根目录 | `<项目根目录>/data` |
| `MEDSEGREPORT_RUNS_DIR` | 运行根目录 | `<项目根目录>/runs` |
| `MEDSEGREPORT_LLM_ENABLED` | 启用大模型报告 | `false` |
| `MEDSEGREPORT_LLM_BASE_URL` | OpenAI 兼容接口地址 | `https://api.deepseek.com` |
| `MEDSEGREPORT_LLM_API_KEY` | API Key | 空 |
| `MEDSEGREPORT_LLM_MODEL` | 模型名 | `deepseek-flash` |
| `MEDSEGREPORT_LLM_TIMEOUT` | 请求超时（秒） | `60` |
| `MEDSEGREPORT_LLM_MAX_SLICES` | 最多送模切片张数（0~10） | `3` |
| `MEDSEGREPORT_LLM_SEND_IMAGES` | 是否发送勾选切片 PNG | `true` |
| `MEDSEGREPORT_LLM_THINKING` | `auto` / `disabled` / `enabled` | `disabled` |
| `MEDSEGREPORT_USER_CONFIG` | 覆盖本地 LLM 配置文件路径 | `~/.config/medsegreport/llm.json` |
| `MEDSEGREPORT_USER_TEMPLATES` | 覆盖用户模板目录 | `~/.config/medsegreport/templates/` |
| `MEDSEGREPORT_LOG_LEVEL` | 日志级别（`DEBUG` 可看配置加载详情） | `INFO` |
| `MEDSEGREPORT_LOG_FILE` | 自定义日志文件路径 | `runs/logs/medsegreport.log` |
| `MEDSEGREPORT_WEB_TOKEN` | Web 访问令牌（局域网部署必开） | 未设置 |
| `MEDSEGREPORT_AUTO_DOWNLOAD` | 首次启动自动下载预训练模型与示例病例（ModelScope，约 1.3GB）；`0`/`off` 关闭 | `1` |

大模型配置优先级：环境变量（含 `.env`） > 本地保存配置（Web 面板 / `llm-config` 写入） > `configs/default.yaml`。

## 日志

- CLI 与 Web 的关键操作（配置变更、推理、数据集导入、大模型请求与失败堆栈）同时输出到控制台和 `runs/logs/medsegreport.log`（5MB 轮转，保留 3 份）；
- 大模型请求日志含请求 ID、URL、模型、图片数量与字节数、耗时、错误类型与详情；传输中断时自动重试 1 次；
- 日志中不会记录明文 API Key。

## 常见问题对照

| 现象 | 原因与处理 |
|---|---|
| 报告状态 `disabled` | 大模型未启用；按 [docs/llm.md](llm.md) 配置后重试，掩膜与定量不受影响 |
| 报告状态 `failed` | 大模型调用失败；查看日志中的错误详情（网络 / 鉴权 / 返回格式），修复后重新生成 |
| `RemoteProtocolError: Server disconnected without sending a response` | 服务端传输中断；系统已自动重试 1 次，仍失败请检查服务端状态 |
| 上传推理失败 | 确认为 3D NIfTI、多文件总量 ≤512MB、多通道按通道顺序选择 |
| 局域网无法访问 | 确认 `--host 0.0.0.0` 且已设置 `MEDSEGREPORT_WEB_TOKEN` |
| 想看配置加载详情 | `MEDSEGREPORT_LOG_LEVEL=DEBUG` 后重启服务 |

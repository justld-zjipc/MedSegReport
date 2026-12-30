# MedSegReport 模块结构

面向贡献者的代码模块地图。功能与使用说明见 [README](../README.md)，系统架构与设计决策见 [architecture.md](architecture.md)。

## 代码模块

| 文件 | 职责 |
|---|---|
| `medsegreport/config.py` | YAML 默认值 + 主目录私有配置 + `.env` + 环境变量的合并、校验、保存与脱敏展示 |
| `medsegreport/logging_conf.py` | 集中日志：stderr + `runs/logs/medsegreport.log` 轮转、级别与路径环境变量 |
| `medsegreport/contracts.py` | 全部 Pydantic 契约（数据集/模型/运行、切片筛选、定量、报告、3D 资产） |
| `medsegreport/storage.py` | `data/`、`models/`、`runs/` 路径解析、原子写 JSON、数据集/模型枚举 |
| `medsegreport/data/dataset.py` | NIfTI 读取、通道拼接、形状/仿射/标签校验、掩膜保存 |
| `medsegreport/data/prepare.py` | MSD/nnU-Net 原始格式导入与划分生成 |
| `medsegreport/models/base.py` | `SegBackend` Protocol 与 `get_backend` |
| `medsegreport/models/nnunet.py` | 权重导入、nnU-Net v2 训练封装、预测器缓存与推理 |
| `medsegreport/train/metrics.py` | Dice、IoU、Hausdorff95 与均值汇总 |
| `medsegreport/train/runner.py` | `train`、`validate` 调度与 `meta.json` 状态记录 |
| `medsegreport/infer/quantify.py` | 逐标签体积、占比、外接框、质心、连通域统计 |
| `medsegreport/infer/slices.py` | 切片筛选纯函数、全卷统一窗宽与等比缩放渲染、三种显示模式、`SliceSource` 按需渲染与缓存 |
| `medsegreport/infer/visual3d.py` | 3D 可视化纯数据适配层：逐标签 marching cubes 等值面、降采样、三角形上限、base64 网格缓冲与 run 目录缓存 |
| `medsegreport/infer/pipeline.py` | 推理 → 定量 → 关键切片 → 报告编排（CLI 默认自动报告） |
| `medsegreport/report/llm.py` | OpenAI 兼容 HTTP 客户端（文本 + `image_url`）、`thinking`/`send_images`、传输中断重试与请求日志 |
| `medsegreport/report/templates.py` | 两层模板（科室规范 + 检查类型 schema）加载/校验/保存/导入导出与组合 |
| `configs/templates/` | 内置只读科室与检查类型模板 |
| `medsegreport/report/prompt.py` | 诊断导向全局约束 + 科室规范 + 字段 schema 的 system prompt、按 schema 解析与旧字段映射 |
| `medsegreport/report/service.py` | 报告组装、指定切片送模、模板留痕、禁用/失败降级 |
| `medsegreport/report/pdf.py` | 独立 PDF 呈现层：中文 CID 字体、定量表、报告草稿、免责声明与送模切片图，供 Web/CLI 复用 |
| `medsegreport/cli.py` | 子命令入口：`prepare`/`import-model`/`train`/`validate`/`infer`/`report`/`pdf`/`llm-config`/`llm-test`/`list`/`serve` |
| `medsegreport/web/app.py` | FastAPI 接口、页面路由、单 GPU 任务锁、切片/3D 资产/报告/PDF/模板接口 |
| `medsegreport/web/dataset_upload.py` | 训练页数据集 zip 上传、校验与导入调度 |
| `medsegreport/web/jobs.py` | CPU/GPU 后台任务登记与轮询 |
| `medsegreport/static/index.html` | 推理工作台：模型选择、大模型配置、上传推理、3D 分割视图、切片筛选墙、报告与下载区 |
| `medsegreport/static/visual3d.js` | 原生 WebGL 等值面渲染器：轨道相机、标签显隐、坐标系箭头指示器 |
| `medsegreport/static/templates.html` | 独立报告模板管理页：两层模板 CRUD、JSON 导入导出 |
| `medsegreport/static/train.html` | 训练页：数据集导入、训练、验证 |
| `medsegreport/static/common.css` / `common.js` | 共享样式与 `api`/`watchJob`/`startJob` 工具 |
| `scripts/dataset_watcher.py` | 常驻后台脚本：扫描 `data/datasets/*.tar` 自动导入并训练、发布模型（状态 `runs/dataset_watcher_state.json`） |
| `scripts/retrain_official.py` | 按 nnU-Net 官方默认设置（1000 epochs）批量重训指定数据集并覆盖发布（可断点续训） |
| `tests/` | unittest 单元测试（`_env.py` 隔离本地配置与日志，按模块分文件） |

## 常用命令

```bash
python -m unittest discover -s tests -v     # 单元测试
medsegreport list                           # 查看数据集与已发布模型
medsegreport serve --host 127.0.0.1 --port 7866
medsegreport llm-config --show              # 查看大模型配置（密钥脱敏）
medsegreport infer --image <病例.nii.gz> --model <模型> --version <版本>
medsegreport report --quant runs/<run>/quant.json --template <科室ID>:<检查类型ID>
medsegreport pdf --run runs/<run-id>        # 导出 report.pdf（Web 端亦有下载按钮）
tail -f runs/logs/medsegreport.log          # 查看运行日志
```

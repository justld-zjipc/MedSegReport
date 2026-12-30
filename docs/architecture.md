# MedSegReport 架构说明

## 设计目标

MedSegReport 是一个独立的 3D 医疗影像分割与大模型报告草稿系统，只保留「3D 分割训练/验证/推理 + 大模型报告草稿」这一条主线。保持轻量的手段不是删功能，而是**收窄边界、减少并行体系**：

- 单一 Python 包 `medsegreport`，单一 FastAPI 进程同时提供 API 与静态页面（推理页 `/`、训练页 `/train`、模板管理页 `/templates`）；
- 文件系统作唯一状态源（无数据库、无 Redis/Celery、无账号体系）；
- 分割与报告之间由 `QuantResult` 契约解耦，模型后端之间由 `SegBackend` 契约解耦；
- 验证复用推理路径，保证「验证指标」与「实际推理」行为一致；
- 零 npm / 零前端构建链，页面为原生 HTML/JS。

## 端到端数据流

```mermaid
flowchart LR
  A[原始 MSD/nnU-Net 数据集] -->|prepare| B[data/datasets/&lt;name&gt;]
  B -->|splits.json| C[train]
  C -->|SegBackend.fit| D[runs/&lt;run&gt;/model/&lt;version&gt;]
  D -->|import-model / train 导出| E[data/models/&lt;name&gt;/&lt;version&gt;]
  E -->|SegBackend.predict| F[mask.nii.gz]
  F --> G[quantify → quant.json]
  F --> H[SliceSource 按需渲染 + 缓存 PNG]
  F --> V[visual3d 逐标签等值面<br/>缓存 visual3d.json]
  G --> L[Web 切片筛选墙<br/>轴/间隔/病灶面积/逐层预览]
  H --> L
  V --> M[Web 3D 分割视图<br/>原生 WebGL 旋转/缩放/标签显隐]
  L -->|医生勾选切片 + max_slices 设置| I[report.service]
  T[模板组合<br/>科室规范 + 检查类型字段 schema] --> I
  G --> I
  I -->|OpenAI 兼容 /chat/completions<br/>文本 + image_url + 模板 system prompt| J[report.json 草稿<br/>sections + template + selected_slices]
  G --> P[report.pdf 呈现层<br/>Web/CLI 共用]
  J --> P
  L --> P
  B -->|ground truth| K[validate → metrics.json]
  E -->|同一 predict 路径| K
```

## 目录结构

```text
MedSegReport/
├── README.md
├── pyproject.toml / .env.example / .gitignore
├── configs/default.yaml               # YAML 默认值
├── configs/templates/                 # 内置只读模板（departments/、exams/）
├── docs/
│   ├── architecture.md                # 本文件
│   ├── modules.md                     # 代码模块结构与常用命令
├── medsegreport/
│   ├── cli.py                         # 命令行入口（含 llm-config / llm-test）
│   ├── config.py                      # YAML + 主目录私有配置 + .env + 环境变量
│   ├── logging_conf.py                # 集中日志（stderr + runs/logs 轮转文件）
│   ├── contracts.py                   # 全部 Pydantic 契约
│   ├── storage.py                     # 数据/模型/运行目录与原子写
│   ├── data/
│   │   ├── dataset.py                 # NIfTI 读写、几何与标签校验
│   │   └── prepare.py                 # MSD/nnU-Net 原始格式导入
│   ├── models/
│   │   ├── base.py                    # SegBackend Protocol 与后端解析
│   │   └── nnunet.py                  # nnU-Net v2 训练封装 + 推理 + 权重导入
│   ├── train/
│   │   ├── runner.py                  # train / validate 调度
│   │   └── metrics.py                 # Dice / IoU / Hausdorff95
│   ├── infer/
│   │   ├── pipeline.py                # 推理端到端编排
│   │   ├── quantify.py                # 体积、占比、外接框、质心、连通域
│   │   ├── slices.py                  # 切片筛选、统一窗宽渲染与 PNG 缓存
│   │   └── visual3d.py                # 逐标签 marching cubes 等值面、降采样与资产缓存
│   ├── report/
│   │   ├── llm.py                     # OpenAI 兼容多模态 HTTP 客户端、传输重试与请求日志
│   │   ├── pdf.py                     # PDF 呈现层（中文 CID 字体、定量表、sections、送模切片图）
│   │   ├── prompt.py                  # 模板 system prompt、结构化 prompt 与 schema 解析
│   │   ├── service.py                 # 报告组装、指定切片送模、降级与免责
│   │   └── templates.py               # 两层模板加载/校验/保存/导入导出与组合
│   ├── static/
│   │   ├── index.html                 # 推理工作台（切片筛选墙、模板选择、3D 视图、报告与底部下载区）
│   │   ├── visual3d.js                # 原生 WebGL 等值面渲染器（轨道相机、标签显隐、按需重绘）
│   │   ├── templates.html             # 独立报告模板管理页（两层模板 CRUD/导入导出）
│   │   ├── train.html                 # 训练页（数据集导入、训练、验证）
│   │   ├── common.css / common.js     # 共享样式与任务轮询/API 工具
│   └── web/
│       ├── app.py                     # FastAPI + 单 GPU 任务锁 + 切片/报告接口
│       ├── dataset_upload.py          # 数据集 zip 上传与导入
│       └── jobs.py                    # CPU/GPU 单任务队列
├── tests/                             # unittest 单元测试（_env.py 隔离本地配置与日志）
├── scripts/                           # 运维脚本：dataset_watcher（自动导入训练）、retrain_official（官方默认重训）
├── data/                              # gitignore：datasets/、models/
└── runs/                              # gitignore：每次运行一个目录 + logs/medsegreport.log
```

## 核心契约

### 1. 数据与模型契约（`contracts.py`）

- `DatasetSpec`：`channels`（`"0": "MRI"` 等）、`modality`、`labels`（名称→整数）、`dataset_id`（nnU-Net `DatasetXXX` 标识）、`num_training`、`source`。多通道/多类别在契约层已预留。
- `SplitSpec`：`train` / `val` / `test` 病例 ID 列表，存于 `data/datasets/<name>/splits.json`。
- `ModelSpec`：`backend`、`dataset`、`dataset_id`、`configuration`、`folds`、`checkpoint`、`labels`、`device`，存于 `data/models/<name>/<version>/model.yaml`；可选 `display_name` 为工作台下拉框的中文显示名（预训练模型由 bootstrap 清单写入，自定义模型可经 `import-model --display-name` 设置，缺省回退原名）。

磁盘通道约定：MedSegReport 统一布局为 `images/<case>_000.nii.gz`、`_001.nii.gz`；导入 nnU-Net 原始格式时自动把 `_0000` 映射为 `_000`，训练时再反向映射回 nnU-Net 要求的 `_0000`。内存约定为 `(C, X, Y, Z)` float32 影像、`(X, Y, Z)` int16 标签/掩膜。

### 2. 后端契约（`models/base.py`）

```python
class SegBackend(Protocol):
    name: str
    def fit(self, dataset_dir, splits, spec, model_dir, cfg, workspace) -> ModelSpec: ...
    def predict(self, image_paths, weights_dir, out_mask, spec) -> None: ...
```

`nnunet` 为唯一已注册实现；其他后端名（如 `unet3d`）抛出 `NotImplementedError`，作为扩展点保留。任意后端只需输出与原影像同形、同仿射的 int16 NIfTI 掩膜，下游定量、切片与报告模块完全复用。

### 3. 分割 → 报告契约（`QuantResult` / `SliceItem` / `ReportResult`）

`quant.json` 是分割与大模型之间的定量桥梁，包含：

- `case_id`、`shape`、`spacing_mm`、`modality`、`model`（名称/版本/后端）；
- `labels[]`：`label`、`name`、`voxels`、`volume_ml`（= 体素数 × 体素体积 / 1000）、`volume_ratio`、`bbox_vox`、`centroid_mm`、`components`；
- `key_slices[]`：轴向/冠状/矢状按前景面积选出的默认切片索引与 PNG 相对路径；
- `disclaimer`：固定免责声明。

工作台的切片筛选与送模由三个契约衔接：

- `SliceItem` 继承 `KeySlice`，补充 `coordinate_mm`、`area_ratio`、`is_peak`、`mode`；`SliceQueryResult` 描述单轴筛选结果（`axis`、`depth`、`step`、`min_area`、`sort`、`total`、`peak_index`、`limit`、`items`）。
- `ReportResult.selected_slices` 记录本次实际送入大模型的 `KeySlice` 列表（含轴/层号/面积/PNG 路径），便于复核留痕；CLI 自动报告时记录默认关键切片，Web 手动报告时为医生勾选的切片。
- `ReportTemplateRef` 与 `ReportSection`：`report.template` 记录本次科室/检查类型模板的名称与版本，`report.sections` 按模板字段 schema 顺序保存 `key/title/content/required/hint`（诊断型模板含 `findings/lesion_summary/diagnosis/differential/basis/uncertainty` 等）；`diagnosis` 映射至 `ReportResult.impression`，旧报告无 `sections` 时 Web/PDF 自动回退到 `findings/impression/recommendation/uncertainty` 四字段，保证兼容。
- 大模型只看到定量 JSON 与选中的切片 PNG，不接触原始完整 3D 体积，降低 token 成本与隐私暴露面。

### 3.5 3D 可视化契约（`Visual3dAsset` / `Visual3dLabelMesh`）

`GET /api/runs/{run_id}/visual3d` 返回的缓存资产（`runs/<run>/visual3d/visual3d.json`）：

- `case_id`、`shape`、`spacing_mm`、`factor`（实际降采样步长，1 = 全分辨率）、`truncated`（超三角形上限标记）；
- `labels[]`：每标签 `name`、`label`、`color`（与 2D 切片墙 `COLORS` 一致）、`vertices`、`triangles`，以及 base64 缓冲 `positions`（float32 毫米坐标）、`normals`（float32）、`indices`（uint32）；
- 生成：`visual3d.py` 对每个二值标签做 `skimage.measure.marching_cubes`（level=0.5），顶点法线由三角形几何累积；单轴 > 256 体素按块最大值降采样，三角形总数上限 300000（先升档降采样，仍超则按比例截断并标记）；首次生成后原子写缓存，后续请求直接命中。

### 4. 大模型配置契约与日志

- 配置字段：`enabled`、`base_url`、`model`、`api_key`、`timeout`、`max_slices`、`send_images`、`thinking`（`auto`/`enabled`/`disabled`）。
- 合并优先级：环境变量（含项目 `.env`） > 用户私有配置 `~/.config/medsegreport/llm.json`（目录 0700、文件 0600，可用 `MEDSEGREPORT_USER_CONFIG` 覆盖） > `configs/default.yaml` / 内置默认值。
- 配置入口：CLI `medsegreport llm-config` / `llm-test`；Web `PUT|DELETE /api/llm/config`、`POST /api/llm/test`，`/api/state` 仅返回脱敏密钥（`api_key_masked`）与来源信息。
- 默认预设 `https://api.deepseek.com` + `deepseek-flash` + `thinking: disabled` + `send_images: true`；`thinking: auto` 时不发送 `thinking` 字段，便于兼容任意 OpenAI 兼容服务。
- 日志：`medsegreport/logging_conf.py` 统一配置 `medsegreport.*` 日志到 stderr 与 `runs/logs/medsegreport.log`（5MB × 3 轮转），由 `MEDSEGREPORT_LOG_LEVEL`、`MEDSEGREPORT_LOG_FILE` 控制；所有日志与异常信息在输出前替换明文密钥。

## 关键设计决策

1. **后端隔离**：nnU-Net 训练通过 `importlib.metadata` 解析 console entry point 并用当前解释器调用，`nnUNet_raw/preprocessed/results` 全部指向 `runs/<run_id>/nnunet/`，不会污染全局 nnU-Net 目录。
2. **模型版本目录即 nnU-Net 推理目录**：`data/models/<name>/<version>/` 内含 `plans.json`、`dataset.json`、`fold_<n>/checkpoint_*.safetensors`，可直接传给 `nnUNetPredictor.initialize_from_trained_model_folder`，无需额外转换。
3. **预测器缓存**：单次 `validate` 复用同一个 `NNUNetBackend` 实例，只加载一次模型。
4. **报告降级与凭据隔离**：大模型配置可通过 Web/CLI 保存到用户主目录 `~/.config/medsegreport/llm.json`（0700/0600），接口、CLI 与日志只返回脱敏密钥，配置优先级为环境变量（含 `.env`）> 本地保存 > YAML 默认值；未启用时报告状态为 `disabled`，网络/鉴权/JSON 解析失败时为 `failed` 并记录错误。任何情况都不阻塞 `mask.nii.gz` 与 `quant.json` 的产出。
5. **并发控制**：Web 进程内一把非阻塞 GPU 锁，同一时刻只执行一个训练/验证/推理任务；任务状态写 `runs/<run_id>/meta.json`，页面轮询 `/api/jobs/{id}`。
6. **合规边界**：所有报告固定 `review_required=true` 与免责声明；仅处理匿名化数据；图像以 base64 data URI 发送到 OpenAI 兼容接口，使用者需自行确认目标服务的数据合规策略。
7. **可观测性与瞬时故障恢复**：CLI/Web 关键操作与异常堆栈统一写入 `runs/logs/medsegreport.log`，LLM 请求以短请求 ID 关联开始/重试/成功/失败记录，包含 URL、model、图片数与字节数、耗时、异常类型（如 `RemoteProtocolError: Server disconnected without sending a response`）；仅对 `httpx.TransportError` 自动重试 1 次（最多 2 次尝试），HTTP 4xx/5xx 不重试，避免重复计费与错误掩盖。
8. **切片渲染与送模解耦**：`medsegreport/infer/slices.py` 中纯函数（全卷窗宽、面积剖面、索引筛选、单图渲染）与 `SliceSource`（NIfTI 读取、缓存）分离，Web 只提供筛选/渲染/手动报告三个接口，切片墙每次最多 36 张并缓存到 `runs/<run>/slice_cache/`。全卷统一窗宽使层间灰度可比，按体素间距等比缩放避免非等距体素拉伸；送模张数上限由现有 `llm.max_slices` 统一控制，Web 推理默认不自动调用大模型（`with_report=False`），由医生勾选后显式触发，CLI 仍保持默认自动报告。
9. **PDF 作为独立呈现层**：`medsegreport/report/pdf.py` 只消费 `QuantResult`、`ReportResult` 与缓存 PNG，返回 PDF 字节，不依赖 FastAPI、CLI 或大模型客户端；Web `GET /api/runs/{id}/report.pdf` 与 CLI `medsegreport pdf` 均调用同一 `render_report_pdf`，保证图文与送模清单一致且不产生过期副本。中文通过 `reportlab` 内置 `UnicodeCIDFont("STSong-Light")` 输出，不额外引入大字体文件。
10. **两层模板与诊断导向 schema**：`medsegreport/report/templates.py` 将「科室规范（角色/疾病谱/术语/风格/约束）」与「检查类型字段 schema（key/标题/必填/写作提示）」解耦，组合后生成 system prompt 并校验模型输出；`build_system_prompt` 以「模拟医生阅片、给出影像主导的诊断倾向与鉴别诊断并列出依据与不确定性」为全局口径，模板不可覆盖禁编造病史/检查、人工复核与免责声明等底线。内置模板在 `configs/templates/` 只读，用户/医院模板在 `~/.config/medsegreport/templates/`（0700/0600，可由 `MEDSEGREPORT_USER_TEMPLATES` 覆盖），由独立页面 `/templates` 编辑保存或 JSON 导入导出；推理页仅选择与预览。Web 报告区与 PDF 按 `sections` 通用渲染，下载区固定在结果区块底部，新增模板无需改代码。
11. **3D 视图 = 纯数据适配层 + 原生 WebGL 呈现层**：`infer/visual3d.py` 只消费掩膜与 `quant.json`，输出逐标签 marching cubes 等值面资产并缓存于 run 目录（不依赖 FastAPI/前端，也不触碰推理与报告链路）；`static/visual3d.js` 用原生 WebGL（轨道相机 + Phong 光照 + uint32 索引扩展与 Uint16 降级 + 左下角独立小视口的坐标系箭头指示器：三轴 3D 圆锥箭头网格 + 负方向暗色短线，随视角联动且不遮挡分割体）渲染，不引入第三方 JS 库，保持零构建链。等值面而非体渲染：标签离散、网格小、可精确复用 `COLORS` 配色且 GPU 负担轻。交互为拖拽旋转、滚轮缩放与标签显隐，生成走请求线程、受降采样/上限约束且命中缓存，不占用 GPU 锁。


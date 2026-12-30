# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 格式，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [0.1.0] - 2026-12-30

首个开源版本。

### 新增

- 3D 医疗影像分割推理（nnU-Net v2 后端），支持单通道与多通道 NIfTI 输入；
- 6 个预训练模型（海马体 / 心脏左心房 / 前列腺分区 / 胰腺 / 脾脏 / 结肠癌原发灶）与配套示例病例，
  权重发布于 ModelScope，首次启动自动下载并做 sha256 校验；
- Web 推理工作台（`medsegreport serve`）：模型选择、上传推理、3D 分割等值面视图（原生 WebGL）、
  切片筛选墙（平面 / 间隔抽帧 / 病灶面积 / 逐层放大核对）、报告草稿生成与下载区；
- CLI 全流程：`prepare` / `import-model` / `train` / `validate` / `infer` / `report` / `pdf` /
  `llm-config` / `llm-test` / `list` / `serve`；
- 大模型报告草稿：OpenAI 兼容多模态接口（DeepSeek 预设），两层报告模板（科室 + 检查类型，
  内置 7 组），`/templates` 模板管理页与 JSON 导入导出；
- 模型中文显示名：预训练模型在工作台下拉框显示「中文名（原名）」，
  自定义模型可经 `import-model --display-name` 设置，缺省回退原名；
- 报告 PDF 导出（中文支持、定量表、送模切片留痕）；
- 训练与验证：`/train` 页与 CLI，Dice / IoU / Hausdorff95 指标；
- 合规边界：报告固定「人工复核」标记与免责声明，禁止编造病史与参考值；凭据脱敏存储。

### 文档

- 中文文档：README、usage、llm、templates、deployment、cli、architecture、modules、models（模型卡）；
- 英文文档：`docs/en/` 全套镜像。

[0.1.0]: https://github.com/<YOUR_ACCOUNT>/MedSegReport/releases/tag/v0.1.0

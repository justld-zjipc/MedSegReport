# MedSegReport

中文 | [English](docs/en/README.md)

面向科研与教学的 **3D 医疗图像分割 + 多模态大模型报告草稿** 工具包。

上传 3D NIfTI 影像 → nnU-Net v2 分割 → 交互式切片筛选与 3D 视图 → 基于勾选切片生成中文报告草稿（影像诊断意见与鉴别诊断）→ 导出 PDF。命令行与 Web 工作台共用同一套后端。

> **重要声明**：本项目是科研与教学原型，不是医疗器械，未经临床试验与监管认证；所有输出均为 AI 生成草稿，须由临床医师复核，禁止直接用于诊疗决策。仅使用匿名化数据；生成报告时勾选的切片图会发送到你自行配置的 OpenAI 兼容大模型服务，请自行确认其数据合规策略。Web 工作台默认仅监听本机，局域网部署须先启用访问令牌（见 [docs/deployment.md](docs/deployment.md)）。

| 推理工作台（3D 视图 + 切片筛选 + 报告草稿） | 报告模板管理 |
|---|---|
| ![推理工作台](docs/assets/workspace-infer.png) | ![模板管理](docs/assets/templates.png) |

## 硬件与系统要求

| 配置档 | CPU | 内存 | GPU（NVIDIA，可选） | 磁盘 | 适用场景 |
|---|---|---|---|---|---|
| 最低 | 4 核 | 16 GB | 8 GB 显存 | 20 GB | 海马体等小模型推理与报告生成 |
| 推荐 | 8 核及以上 | 32 GB | 24 GB（参考环境 RTX 4090） | 50 GB | 全部预训练模型推理；自定义训练（默认 1000 epochs） |

- 无 NVIDIA GPU 可切 CPU 推理（明显更慢，大体积 CT 尤甚）；
- 磁盘占用：预训练模型 + 示例病例约 1.3GB（首次启动自动下载）；训练数据集与 `runs/` 运行产物随使用增长；
- 软件要求：Python **3.12+**，安装步骤见下。

## 安装

```bash
conda create -n medsegreport python=3.12 -y && conda activate medsegreport
cd MedSegReport    # 进入仓库根目录

# 1) 按你的 CUDA 版本安装 PyTorch（示例为 CUDA 12.1，其他版本见 https://pytorch.org）
pip install torch --index-url https://download.pytorch.org/whl/cu121
# 无 NVIDIA GPU：pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2) 安装项目（nnunetv2、fastapi 等其余依赖自动安装）
pip install -e .     # 开发者：pip install -e ".[dev]"
```

## 快速开始

```bash
medsegreport serve    # 打开 http://127.0.0.1:7866
```

首次启动会自动从 ModelScope 下载全部预训练模型与示例病例（约 1.3GB，含 sha256 完整性校验，逐模型导入；页面顶部「示例资源准备」卡片显示下载进度条）。已导入过模型但示例病例缺失时（如手动导入模型后），启动与「重试自动下载」也会只补齐缺失的示例；已完成的部分自动跳过（幂等）。完成后：

1. **选择模型**：模型列表直接选择（首次可用的海马体模型最小、最先就绪）；
2. **使用示例病例**：选中模型后自动带出对应示例病例（前列腺自动带 T2+ADC 双通道），点「上传并推理」；也可取消勾选改为自己上传 NIfTI 文件；
3. **生成报告**：按 [docs/usage.md](docs/usage.md) 筛选切片、勾选、生成报告草稿并导出 PDF（生成报告需先展开页面「大模型配置」卡片完成配置，见 [docs/llm.md](docs/llm.md)）。

全程只有两条命令：`pip install -e .` 与 `medsegreport serve`。

### 手动 / 离线安装模型

服务器无外网或需要定向导入时，禁用自动下载并手动导入：

```bash
MEDSEGREPORT_AUTO_DOWNLOAD=0 medsegreport serve

pip install modelscope    # 或安装项目时用 pip install -e ".[modelscope]"
modelscope download --model dudulang/MedSegReport-weights --local_dir ./msr-weights
cd msr-weights && sha256sum -c sha256sums.txt && cd ..
unzip msr-weights/models/hippocampus-nnunet-0.1.0.zip -d msr-weights/import/hippocampus-nnunet-0.1.0
medsegreport import-model --source msr-weights/import/hippocampus-nnunet-0.1.0 \
  --name hippocampus-nnunet --version 0.1.0 --dataset hippocampus
```

## 预训练模型与示例数据

预训练模型与示例病例发布在 ModelScope：**[dudulang/MedSegReport-weights](https://www.modelscope.cn/models/dudulang/MedSegReport-weights)**。默认由服务启动时自动下载导入（见「快速开始」）；下表供手动/离线导入时对照参数，示例病例会随自动下载落位到 `data/samples/<模型名>/` 并在工作台自动带出。

| 模型（zip） | `--name` | 中文说明 | `--dataset` | 模态 |
|---|---|---|---|---|
| hippocampus-nnunet-0.1.0.zip | `hippocampus-nnunet` | 海马体 MRI 分割（最小，推荐先用） | `hippocampus` | MRI |
| Task02_Heart.zip | `Task02_Heart` | 心脏左心房 MRI 分割 | `Task02_Heart` | MRI |
| Task05_Prostate.zip | `Task05_Prostate` | 前列腺 MRI 分区分割（T2+ADC 双通道） | `Task05_Prostate` | MRI |
| Task07_Pancreas.zip | `Task07_Pancreas` | 胰腺及癌灶 CT 分割 | `Task07_Pancreas` | CT |
| Task09_Spleen.zip | `Task09_Spleen` | 脾脏 CT 分割 | `Task09_Spleen` | CT |
| Task10_Colon.zip | `Task10_Colon` | 结肠癌原发灶 CT 分割 | `Task10_Colon` | CT |

各模型的数据来源、标签、验证指标与已知局限详见 [docs/models.md](docs/models.md)。

版本均为 `--version 0.1.0`，手动导入命令模板：

```bash
medsegreport import-model --source <解压目录> --name <上表 name> --version 0.1.0 --dataset <上表 dataset>
```

导入成功后刷新页面，模型即出现在推理工作台的模型列表中。

### 分割效果示例

以下均为实际预训练模型的真实分割输出（掩膜叠加在影像切片上，来自 `medsegreport infer`；除结肠为内置数据集病例外，其余均为随附示例病例）：

| 海马体（MRI） | 心脏左心房（MRI） |
|---|---|
| ![海马体分割](docs/assets/segment-hippocampus.png) | ![心脏左心房分割](docs/assets/segment-Task02_Heart.png) |
| **前列腺（MRI，T2 通道）** | **胰腺（CT）** |
| ![前列腺分割](docs/assets/segment-Task05_Prostate.png) | ![胰腺分割](docs/assets/segment-Task07_Pancreas.png) |
| **脾脏（CT）** | **结肠（CT）** |
| ![脾脏分割](docs/assets/segment-Task09_Spleen.png) | ![结肠分割](docs/assets/segment-Task10_Colon.png) |

## 文档导航

| 我想… | 看这里 |
|---|---|
| 看懂工作台每个区块（上传 / 3D 视图 / 切片筛选 / 报告 / 下载） | [docs/usage.md](docs/usage.md) |
| 了解每个模型的训练数据、指标与局限（模型卡） | [docs/models.md](docs/models.md) |
| 配置大模型（DeepSeek / OpenAI / Ollama / 本地服务） | [docs/llm.md](docs/llm.md) |
| 自定义报告模板 | [docs/templates.md](docs/templates.md) |
| 局域网部署、访问令牌、环境变量、日志排错 | [docs/deployment.md](docs/deployment.md) |
| 用命令行完成推理与报告 | [docs/cli.md](docs/cli.md) |
| 了解内部实现与设计决策 | [docs/architecture.md](docs/architecture.md) · [docs/modules.md](docs/modules.md) |
| 阅读 English documentation | [docs/en/README.md](docs/en/README.md) |

## 权重与数据许可

- 本项目代码采用 **Apache-2.0** 许可（见 [LICENSE](LICENSE)）；
- 预训练权重的训练数据来自 [Medical Segmentation Decathlon](http://medicaldecathlon.com/)（MSD），原始数据许可为 **CC-BY-SA 4.0**，因此**权重仅限科研与教学用途**，分享或演绎须署名并以相同方式共享，禁止用于临床诊疗或商业医疗服务；
- 逐模型数据来源与引用条目见 [docs/models.md](docs/models.md)。

## 测试与验证

```bash
python -m unittest discover -s tests -v
```

- 端到端流程（导入模型 → 推理 → 定量 → 切片筛选与挑图 → 报告草稿 → PDF 导出 → 3D 视图）在真实海马体数据与浏览器中验证通过。
- 52 例海马体验证集：`combined_dice=0.912`、`Anterior_dice=0.902`、`Posterior_dice=0.885`。
- 真实 `deepseek-flash` 调用验证：连接测试 `OK`，基于真实定量结果与送模切片生成结构化中文诊断草稿。

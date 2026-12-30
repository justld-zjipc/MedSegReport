# 预训练模型卡

本文档逐个说明项目发布的 6 个预训练分割模型：训练数据来源、输入模态、分割标签、验证指标与已知局限。下载与导入方法见 [README](../README.md#预训练模型与示例数据)。

> **通用声明**：以下模型均为科研与教学用途原型，**不是医疗器械，禁止用于临床诊疗**。全部模型基于 nnU-Net v2（`3d_fullres` 配置、fold 0）训练；权重仅限科研使用，禁止转售或用于商业医疗服务。

## 数据来源与许可

6 个模型的训练数据均来自公开的 [Medical Segmentation Decathlon（MSD）](http://medicaldecathlon.com/)数据集，原始数据许可为 **CC-BY-SA 4.0**（分享与演绎须署名并以相同方式共享）。引用 MSD 数据请同时引用：

- Simpson et al., *The Medical Segmentation Decathlon*, Nature Communications 13, 4128 (2022)；数据白皮书：[arXiv:1902.09063](https://arxiv.org/abs/1902.09063)
- Isensee et al., *nnU-Net*, Nature Methods 18, 203–211 (2021)

MSD 原始测试集标签不公开，故除海马体外，其余模型的**验证指标待在自有验证集上实测后补充**，本文档不提供未实测的数字。

## 模型总览

| 模型（`--name`） | 中文说明 | 数据集 | 模态 | 标签 |
|---|---|---|---|---|
| `hippocampus-nnunet` | 海马体 MRI 分割 | MSD Task04（范德堡大学医学中心） | MRI | Anterior / Posterior |
| `Task02_Heart` | 心脏左心房 MRI 分割 | MSD Task02（King's College London） | MRI | left atrium |
| `Task05_Prostate` | 前列腺 MRI 分区分割 | MSD Task05（Radboud 大学医学中心） | MRI（T2+ADC 双通道） | PZ / TZ |
| `Task07_Pancreas` | 胰腺及胰腺癌灶 CT 分割 | MSD Task07（Memorial Sloan Kettering 癌症中心） | CT（门静脉期） | pancreas / cancer |
| `Task09_Spleen` | 脾脏 CT 分割 | MSD Task09（Memorial Sloan Kettering 癌症中心） | CT | spleen |
| `Task10_Colon` | 结肠癌原发灶 CT 分割 | MSD Task10（Memorial Sloan Kettering 癌症中心） | CT | colon cancer primaries |

> 模型名 ≠ 诊断结论：上述模型输出的是**器官/结构的分割掩膜**。例如 `Task10_Colon` 分割的是结肠癌原发灶区域（基于给定标注），并不能据此诊断结肠癌；是否患病、分期与诊疗决策必须由临床医师综合判断。

## hippocampus-nnunet（海马体 MRI）

- **数据集**：MSD Task04_Hippocampus，共 394 例 3D MRI（263 训练 + 131 测试），来源 Vanderbilt University Medical Center；
- **分割目标**：海马体前部（Anterior）与后部（Posterior）两个相邻小结构；
- **输入**：单通道 MRI；
- **验证指标**（52 例自有验证集，`medsegreport validate` 实测）：

| 指标 | Anterior | Posterior | 合并 |
|---|---|---|---|
| Dice | 0.902 | 0.885 | **0.912** |
| IoU | 0.823 | 0.795 | 0.840 |
| Hausdorff95 (mm) | 1.21 | 1.15 | 1.03 |

- **已知局限**：训练分布限于 MSD 单中心数据；对萎缩、术后、占位等病变海马体的表现未评估；无左右侧别标签（每卷为单侧海马体的前后分部）。

## Task02_Heart（心脏左心房 MRI）

- **数据集**：MSD Task02_Heart，共 30 例 3D MRI（20 训练 + 10 测试），来源 King's College London；
- **分割目标**：左心房（left atrium）；
- **输入**：单通道 MRI；
- **验证指标**：待实测补充；
- **已知局限**：训练集仅 20 例、个体差异大，跨设备/跨序列泛化能力有限。

## Task05_Prostate（前列腺 MRI 分区）

- **数据集**：MSD Task05_Prostate，共 48 例 4D MRI（32 训练 + 16 测试），来源 Radboud 大学医学中心；
- **分割目标**：前列腺中央带（TZ）与外周带（PZ）；
- **输入**：T2 加权 + ADC 双通道（按通道顺序成对上传）；
- **训练**：nnUNetTrainer 官方默认 1000 epochs 重训；
- **验证指标**：待实测补充；
- **已知局限**：MSD 前列腺标注存在较大个体差异与部分无病理标签病例；对 Prostatex 等其他数据集的表现未评估。

## Task07_Pancreas（胰腺 CT）

- **数据集**：MSD Task07_Pancreas，共 420 例 3D CT（282 训练 + 139 测试），来源 Memorial Sloan Kettering 癌症中心；
- **分割目标**：胰腺（pancreas）与胰腺肿瘤（cancer）；
- **输入**：单通道 CT（门静脉期）；
- **训练**：nnUNetTrainer 官方默认 1000 epochs 重训；
- **验证指标**：待实测补充；
- **已知局限**：类别极度不均衡（胰腺体积小），小病灶召回有限；CT 期相不符（非门静脉期）时性能下降。

## Task09_Spleen（脾脏 CT）

- **数据集**：MSD Task09_Spleen，共 61 例 3D CT（41 训练 + 20 测试），来源 Memorial Sloan Kettering 癌症中心；
- **分割目标**：脾脏（spleen）；
- **输入**：单通道 CT；
- **验证指标**：待实测补充；
- **已知局限**：前景尺寸变化大；对脾切除术后、巨大占位等异常解剖的鲁棒性未评估。

## Task10_Colon（结肠癌原发灶 CT）

- **数据集**：MSD Task10_Colon，共 190 例 3D CT（126 训练 + 64 测试），来源 Memorial Sloan Kettering 癌症中心；
- **分割目标**：结肠癌原发灶（colon cancer primaries）；
- **输入**：单通道 CT；
- **训练**：nnUNetTrainer 官方默认 1000 epochs 重训；
- **验证指标**：待实测补充；
- **已知局限**：病灶外观异质性大、假阴性可能；**该模型仅分割标注过的原发灶区域，阴性结果不能排除结肠病变**。

## 复现与评估

- 训练/验证入口：Web 训练页 `/train` 或 CLI `medsegreport train` / `medsegreport validate`（见 [docs/cli.md](cli.md)）；
- 指标计算：Dice / IoU / Hausdorff95（`medsegreport/train/metrics.py`），逐病例与均值写入 `runs/<run>/metrics.json`；
- 在自有数据上实测后，欢迎向本文档提交各模型的补充指标（PR 修改本文件即可）。

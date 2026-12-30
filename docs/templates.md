# 报告模板指南

报告草稿由两层模板组合驱动，模拟医生的阅片与成文思路：

- **科室模板**：定义该科室的角色、疾病谱、术语、写作风格与约束（"以什么身份、什么口径写"）；
- **检查类型模板**：定义输出字段（"写成哪几段"），如影像所见 / 诊断意见 / 鉴别诊断 / 诊断依据 / 不确定性与复核建议。

生成报告时选一组「科室 + 检查类型」组合即可；CLI 中写作 `<科室ID>:<检查类型ID>`，如 `neuro:hippocampus_mri`。

## 内置模板

内置 7 个科室与 7 个配套检查类型（`configs/templates/`，只读），均含「影像所见 / 诊断意见 / 鉴别诊断 / 诊断依据 / 不确定性与复核建议」等字段，并按器官提供分区定量或病灶定量提示：

| 科室 ID | 科室 | 配套检查类型 ID | 检查类型 |
|---|---|---|---|
| `general` | 通用影像科 | `general_segmentation` | 通用病灶影像诊断（默认组合） |
| `neuro` | 神经影像科 | `hippocampus_mri` | 海马体 MRI 病灶诊断 |
| `cardiac` | 心血管影像科 | `cardiac_mri` | 左心房 MRI 形态诊断 |
| `colon` | 结直肠影像科 | `colon_ct` | 结肠癌 CT 原发灶诊断 |
| `pancreas` | 胰腺影像科 | `pancreas_ct` | 胰腺 CT 实质与癌灶诊断 |
| `prostate` | 前列腺影像科 | `prostate_mri` | 前列腺 MRI 分区病灶诊断 |
| `spleen` | 脾脏影像科 | `spleen_ct` | 脾脏 CT 病灶诊断 |

默认组合 `general:general_segmentation` 兼容旧版报告渲染，旧报告无需迁移。

## 模板管理页

打开 `http://127.0.0.1:7866/templates`（顶栏「报告模板管理」入口）：

- 新建 / 编辑 / 删除自己的科室与检查类型模板；
- JSON 导入导出，便于备份与跨环境共享；
- 内置模板为只读，可作为新建模板的起点；
- 推理页只保留模板**选择**与组合预览，编辑统一在管理页完成。

## 存储位置

- 用户模板保存在 `~/.config/medsegreport/templates/`（目录 0700、文件 0600），不进入代码仓库；
- 可用环境变量 `MEDSEGREPORT_USER_TEMPLATES` 覆盖该目录。

## CLI 中指定模板

```bash
medsegreport report --quant runs/<run>/quant.json --template neuro:hippocampus_mri
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0 \
  --template neuro:hippocampus_mri
```

## 合规边界（系统强制，模板不可覆盖）

- 输出须列出诊断依据与不确定性，表述为辅助草稿，不得替代临床医师诊断；
- 禁止编造病史、症状、实验室检查与正常参考范围；
- `review_required=true` 标记与免责声明固定保留；
- 当前输入仅含分割影像与定量，未提供病史与实验室检查，结果属于影像主导的诊断倾向与鉴别诊断，禁止直接用于诊疗决策。

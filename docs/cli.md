# CLI 命令参考

CLI 与 Web 工作台共用同一套后端，适合脚本化或在无浏览器环境下使用。所有子命令均支持 `--help`。

## 启动服务与查看资源

```bash
medsegreport serve                              # 启动 Web 工作台（默认 127.0.0.1:7866）
medsegreport serve --host 0.0.0.0 --port 7866   # 局域网部署（须先启用令牌，见 docs/deployment.md）
medsegreport list                               # 列出已导入的数据集与模型
```

## 导入预训练模型

默认情况下服务首次启动会自动下载导入预训练模型（`MEDSEGREPORT_AUTO_DOWNLOAD=0` 可关闭），此命令用于离线环境或定向导入：

```bash
medsegreport import-model --source <解压目录> --name <名称> --version <版本> --dataset <数据集名>
# 可选：为工作台下拉框设置中文显示名（省略则显示模型原名）
medsegreport import-model --source <解压目录> --name <名称> --version <版本> --dataset <数据集名> \
  --display-name "<中文名，如 海马体 MRI>"
# 示例（快速开始的海马体模型）：
medsegreport import-model --source msr-weights/import/hippocampus-nnunet-0.1.0 \
  --name hippocampus-nnunet --version 0.1.0 --dataset hippocampus
```

6 个预训练模型的参数对照表见 [README](../README.md#预训练模型与示例数据)。

## 推理与报告

```bash
# 推理并自动生成报告草稿（默认行为）
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0

# 只推理，不生成报告
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0 --no-report

# 指定报告模板
medsegreport infer --image case.nii.gz --model hippocampus-nnunet --version 0.1.0 \
  --template neuro:hippocampus_mri

# 基于已有定量结果重新生成报告草稿
medsegreport report --quant runs/<run>/quant.json
medsegreport report --quant runs/<run>/quant.json --template neuro:hippocampus_mri
```

与 Web 的差异：`infer` 默认自动调用大模型并使用默认关键切片；Web 工作台由医生勾选切片后手动触发生成。两者复用同一报告服务。

> **注意**：CLI 自动报告的切片送模取决于当前配置（`send_images` 等），且不会像 Web 那样由医生逐张勾选；当本次没有切片送模时（`report.json` 的 `selected_slices` 为空），草稿只基于定量 JSON 写作，其「影像所见 / 诊断意见 / 鉴别诊断」**没有看过任何影像切片**，仅供流程演示与复核参考。面向影像判读的正式报告草稿，建议使用 Web 工作台勾选切片后生成（见 [docs/usage.md](usage.md)）。

## 导出 PDF

```bash
medsegreport pdf --run runs/<run-id>                     # 默认写出 <run>/report.pdf
medsegreport pdf --quant runs/<run>/quant.json --out /path/to/report.pdf
```

PDF 包含病例与模型信息、定量表、报告草稿、免责声明与送模切片图。报告草稿尚未生成时会返回明确提示。

## 大模型配置

```bash
medsegreport llm-config --preset deepseek --enable --api-key <你的密钥>
medsegreport llm-config --show                  # 查看当前生效配置（密钥脱敏）
medsegreport llm-config --clear-key             # 只清除密钥
medsegreport llm-config --reset                 # 删除本地保存的配置
medsegreport llm-test                           # 发送短文本测试连接
```

完整字段说明与三种配置方式的选择见 [docs/llm.md](llm.md)。

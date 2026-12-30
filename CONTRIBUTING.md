# 贡献指南

感谢关注 MedSegReport！本项目定位是**科研与教学用途的 3D 医疗影像分割 + 大模型报告草稿原型**，不是医疗器械。贡献前请先阅读 [README](../README.md) 与 [docs/architecture.md](docs/architecture.md)。

## 医疗与数据合规红线（强制）

- **禁止向仓库提交任何真实患者数据**：NIfTI 影像、切片 PNG、`quant.json`、`report.json`、日志等一律不得进入 PR。仓库保持只含代码、文档与合成/公开示例的引用；
- **禁止提交任何 API Key、令牌或凭据**（`.env` 已被 `.gitignore` 排除，仍请自查 diff）；
- 修改报告生成逻辑（提示词、模板、schema 校验）时，必须保持「人工复核标记 + 免责声明 + 禁止编造病史/参考值」的合规边界不变（见 [docs/templates.md](docs/templates.md) 的「合规边界」一节）。

## 开发环境

```bash
conda create -n medsegreport python=3.12 -y && conda activate medsegreport
pip install torch --index-url https://download.pytorch.org/whl/cu121   # 或 CPU 版
pip install -e ".[dev]"
```

## 提交前检查

```bash
ruff check medsegreport tests              # 代码风格（CI 同款配置）
python -m unittest discover -s tests -v    # 单元测试，CPU 即可跑完
```

CI（`.github/workflows/ci.yml`）会在每次 push / PR 时执行上述两项，均须通过。

## 改动约定

- **先开 issue 讨论**再动手，尤其是涉及契约（`contracts.py`）、报告模板格式、Web API 的改动；
- 遵循现有代码风格与模块划分（模块职责见 [docs/modules.md](docs/modules.md)），不引入新的重量级依赖；前端保持零构建链（原生 HTML/JS）；
- 行为变更须同步更新对应文档（`README.md` / `docs/*.md` / `docs/en/*`），中英文文档需一起改；
- 新增功能尽量带单元测试；测试放在 `tests/`，通过 `tests/_env.py` 隔离本地配置与日志，不要在测试中访问网络或 GPU；
- 提交信息用一句话说清「改了什么、为什么」，PR 描述中给出验证方式（跑了哪些测试/命令）。

## 文档与模型卡

- 发布新预训练模型时，请同步更新 [docs/models.md](docs/models.md) 的模型卡（数据来源、标签、实测指标、已知局限）与 README 模型表；
- 验证指标只写实测数字，注明验证集规模；没有实测数据时明确标注「待实测补充」，不得填写估计值。

## 报告问题

- 功能异常请用 issue 模板（`.github/ISSUE_TEMPLATE/bug_report.md`），附日志 `runs/logs/medsegreport.log` 中的关键错误片段（注意先脱敏）；
- 安全问题不要走公开 issue，见 [SECURITY.md](SECURITY.md)。

"""First-run bootstrap: auto-download prebuilt models and sample cases from ModelScope.

服务级准备流程，独立于 web/jobs 的 run 任务队列：自管后台线程，进度原子写入
data/bootstrap.json 供页面轮询。下载复用已有 httpx 依赖（ModelScope resolve 直链 +
仓库自带 sha256sums.txt 校验），逐文件下载、逐模型导入，任一步失败可重试且已完成的
模型自动跳过（幂等）。禁用方式：MEDSEGREPORT_AUTO_DOWNLOAD=0。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
import zipfile
from pathlib import Path

import httpx

from ..contracts import utc_now
from ..logging_conf import get_logger
from ..storage import model_dir, samples_root, write_json_atomic

log = get_logger("models.bootstrap")

MODEL_ID = "dudulang/MedSegReport-weights"
BASE_URL = f"https://www.modelscope.cn/models/{MODEL_ID}/resolve/master"
CHECKSUM_FILE = "sha256sums.txt"
DOWNLOAD_RETRIES = 3
CHUNK_SIZE = 1 << 20

# 预训练模型清单：zip 在 ModelScope 仓库中的路径与导入参数（与 README 模型对照表一致）。
# display_name 为工作台模型下拉框显示的中文名称；自定义模型无此字段时回退显示原名。
PREBUILT_MODELS: list[dict[str, str]] = [
    {"zip": "models/hippocampus-nnunet-0.1.0.zip", "name": "hippocampus-nnunet", "version": "0.1.0",
     "dataset": "hippocampus", "dataset_id": "Dataset004_Hippocampus", "display_name": "海马体 MRI"},
    {"zip": "models/Task02_Heart-0.1.0.zip", "name": "Task02_Heart", "version": "0.1.0",
     "dataset": "Task02_Heart", "dataset_id": "Dataset999_Task02_Heart", "display_name": "心脏左心房 MRI"},
    {"zip": "models/Task05_Prostate-0.1.0.zip", "name": "Task05_Prostate", "version": "0.1.0",
     "dataset": "Task05_Prostate", "dataset_id": "Dataset999_Task05_Prostate", "display_name": "前列腺 MRI（T2+ADC）"},
    {"zip": "models/Task07_Pancreas-0.1.0.zip", "name": "Task07_Pancreas", "version": "0.1.0",
     "dataset": "Task07_Pancreas", "dataset_id": "Dataset999_Task07_Pancreas", "display_name": "胰腺 CT"},
    {"zip": "models/Task09_Spleen-0.1.0.zip", "name": "Task09_Spleen", "version": "0.1.0",
     "dataset": "Task09_Spleen", "dataset_id": "Dataset999_Task09_Spleen", "display_name": "脾脏 CT"},
    {"zip": "models/Task10_Colon-0.1.0.zip", "name": "Task10_Colon", "version": "0.1.0",
     "dataset": "Task10_Colon", "dataset_id": "Dataset999_Task10_Colon", "display_name": "结肠 CT"},
]

# 示例病例清单：目标目录以模型名命名（样本目录即模型 → 默认病例的映射）。
# 海马体仓库只提供完整数据集 zip，取其中一个演示病例。
HIPPOCAMPUS_SAMPLE_CASE = "hippocampus_002_0000.nii.gz"
SAMPLE_PLANS: list[dict[str, object]] = [
    {"model": "Task02_Heart", "paths": ["samples/Task02_Heart-case-la_015/la_015_000.nii.gz"]},
    {"model": "Task05_Prostate", "paths": [
        "samples/Task05_Prostate-case-prostate_22/prostate_22_000.nii.gz",
        "samples/Task05_Prostate-case-prostate_22/prostate_22_001.nii.gz",
    ]},
    {"model": "Task07_Pancreas", "paths": ["samples/Task07_Pancreas-case-pancreas_073/pancreas_073_000.nii.gz"]},
    {"model": "Task09_Spleen", "paths": ["samples/Task09_Spleen-case-spleen_1/spleen_1_000.nii.gz"]},
    {"model": "Task10_Colon", "paths": ["samples/Task10_Colon-case-colon_018/colon_018_000.nii.gz"]},
    {"model": "hippocampus-nnunet", "zip": "samples/hippocampus-dataset-raw.zip", "member": HIPPOCAMPUS_SAMPLE_CASE},
]

_STATE_DEFAULT = {
    "status": "idle", "stage": "", "error": "",
    "downloaded_bytes": 0, "total_bytes": 0,
    "models_done": 0, "models_total": len(PREBUILT_MODELS),
    "current_file": "", "started_at": "", "updated_at": "",
}

_lock = threading.Lock()
_thread: threading.Thread | None = None


def _state_path() -> Path:
    from ..config import data_dir

    return data_dir() / "bootstrap.json"


def read_state() -> dict:
    path = _state_path()
    if not path.is_file():
        return {**_STATE_DEFAULT}
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {**_STATE_DEFAULT}
    return {**_STATE_DEFAULT, **data} if isinstance(data, dict) else {**_STATE_DEFAULT}


def _patch(**fields: object) -> dict:
    state = {**read_state(), **fields, "updated_at": utc_now()}
    write_json_atomic(_state_path(), state)
    return state


def _sample_ready(plan: dict[str, object]) -> bool:
    """示例病例是否已落位：文件方案逐一核对，zip 方案看目录内是否已有 NIfTI 病例。"""
    dest_dir = samples_root() / str(plan["model"])
    if "zip" in plan:
        return dest_dir.is_dir() and any(
            p.is_file() and p.name.endswith((".nii.gz", ".nii")) for p in dest_dir.iterdir()
        )
    return all((dest_dir / Path(str(p)).name).is_file() for p in plan["paths"])  # type: ignore[union-attr]


def bootstrap_needed() -> bool:
    """尚未导入任何模型，或预置示例病例尚未落位时视为需要自动准备。"""
    from ..storage import list_models

    if len(list_models()) == 0:
        return True
    return any(not _sample_ready(plan) for plan in SAMPLE_PLANS)


def _auto_disabled() -> bool:
    return os.environ.get("MEDSEGREPORT_AUTO_DOWNLOAD", "1").strip().lower() in ("0", "false", "no", "off")


def maybe_start(force: bool = False) -> dict:
    """启动时调用：无已导入模型或示例病例缺失则后台开始下载导入；运行中或无需求时原样返回状态。"""
    global _thread
    if _auto_disabled():
        return read_state()
    with _lock:
        state = read_state()
        if state.get("status") == "running" and _thread is not None and _thread.is_alive():
            return state
        if not bootstrap_needed():
            return state
        _patch(status="running", stage="准备下载预训练模型与示例数据", error="",
               downloaded_bytes=0, total_bytes=0, models_done=0,
               current_file="", started_at=utc_now())
        _thread = threading.Thread(target=_run, daemon=True, name="msr-bootstrap")
        _thread.start()
    return read_state()


def _run(client: httpx.Client | None = None) -> None:
    from .nnunet import import_release

    own = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True)
    try:
        run_bootstrap(http, import_fn=import_release)
        log.info("bootstrap 完成")
    except Exception as exc:  # noqa: BLE001 —— 单点入口，任何失败都落为可重试状态
        log.exception("bootstrap 失败 error=%s", exc)
        _patch(status="failed", error=str(exc))
    finally:
        if own:
            http.close()


def _checksums(client: httpx.Client) -> dict[str, str]:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "sha256sums.txt"
        _download_file(client, CHECKSUM_FILE, dest, expected_sha="", on_progress=None, on_total=None)
        out: dict[str, str] = {}
        for line in dest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or "  " not in line:
                continue
            digest, rel = line.split(None, 1)
            out[rel.strip().lstrip("./")] = digest.strip().lower()
        return out


def _work_items(client: httpx.Client, models: list[dict], samples: list[dict]) -> list[dict[str, object]]:
    """计算待下载/待导入清单：已导入的模型与已存在的样本文件自动跳过（幂等）。"""
    items: list[dict[str, object]] = []
    for spec in models:
        if (model_dir(spec["name"], spec["version"]) / "model.yaml").is_file():
            continue
        items.append({"kind": "model", "spec": spec, "remote": spec["zip"]})
    for plan in samples:
        if _sample_ready(plan):
            continue
        if "zip" in plan:
            items.append({"kind": "sample-zip", "spec": plan, "remote": plan["zip"]})
            continue
        for remote in [str(p) for p in plan["paths"]]:  # type: ignore[union-attr]
            items.append({"kind": "sample-file", "spec": plan, "remote": remote})
    return items


def run_bootstrap(
    client: httpx.Client,
    import_fn,
    models: list[dict] | None = None,
    samples: list[dict] | None = None,
) -> None:
    """下载 → 校验 → 导入模型 → 落位示例病例。进度与状态写入 bootstrap.json。

    import_fn 与真实 import_release 同签名，models/samples 可注入以便测试。
    """
    models = PREBUILT_MODELS if models is None else models
    samples = SAMPLE_PLANS if samples is None else samples
    hashes = _checksums(client)
    items = _work_items(client, models, samples)
    sizes: dict[str, int] = {}
    done_bytes = 0

    def report(current: str, stage: str, got: int = 0) -> None:
        _patch(stage=stage, current_file=current,
               downloaded_bytes=done_bytes + got, total_bytes=sum(sizes.values()),
               updated_at=utc_now())

    tmp_root = _tmp_root()
    imported = 0
    for idx, item in enumerate(items, start=1):
        remote = str(item["remote"])
        label = Path(remote).name
        if item["kind"] == "model":
            spec = dict(item["spec"])
            stage_text = f"下载模型 {label}（{idx}/{len(items)}）"
            report(label, stage_text)
            dest = tmp_root / label
            _download_file(client, remote, dest, hashes.get(remote),
                           on_progress=lambda n, cur=label, stage=stage_text: report(cur, stage, n),
                           on_total=lambda size, cur=remote: sizes.setdefault(cur, size))
            done_bytes += sizes.get(remote, 0)
            report(label, f"导入模型 {spec['name']}")
            source = _extract_zip(dest, tmp_root / (dest.stem + "-extract"))
            import_fn(source=source, name=spec["name"], version=spec["version"],
                      dataset=spec["dataset"], dataset_id=spec["dataset_id"],
                      display_name=str(spec.get("display_name", "")),
                      note="ModelScope 预训练模型自动导入")
            dest.unlink(missing_ok=True)
            imported += 1
            _patch(models_done=imported)
        elif item["kind"] == "sample-file":
            plan = dict(item["spec"])
            stage_text = f"下载示例病例 {label}（{idx}/{len(items)}）"
            report(label, stage_text)
            dest = samples_root() / str(plan["model"]) / label
            _download_file(client, remote, dest, hashes.get(remote),
                           on_progress=lambda n, cur=label, stage=stage_text: report(cur, stage, n),
                           on_total=lambda size, cur=remote: sizes.setdefault(cur, size))
            done_bytes += sizes.get(remote, 0)
        else:  # sample-zip：下载后仅抽出演示病例
            spec = dict(item["spec"])
            stage_text = f"下载示例数据 {label}（{idx}/{len(items)}）"
            report(label, stage_text)
            dest = tmp_root / label
            _download_file(client, remote, dest, hashes.get(remote),
                           on_progress=lambda n, cur=label, stage=stage_text: report(cur, stage, n),
                           on_total=lambda size, cur=remote: sizes.setdefault(cur, size))
            done_bytes += sizes.get(remote, 0)
            _extract_sample_member(dest, str(spec["model"]), str(spec["member"]))  # type: ignore[arg-type]
            dest.unlink(missing_ok=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    _patch(status="done", stage="示例模型与病例已就绪", current_file="")


def _tmp_root() -> Path:
    from ..config import data_dir

    path = data_dir() / ".bootstrap"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _extract_zip(zip_path: Path, dest: Path) -> Path:
    """解压权重 zip 并返回含 plans.json 的目录（zip 根或一级子目录）。"""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    for cand in (dest, *sorted(dest.iterdir())):
        if cand.is_dir() and (cand / "plans.json").is_file():
            return cand
    raise ValueError(f"权重 zip 缺少 plans.json: {zip_path.name}")


def _extract_sample_member(zip_path: Path, model: str, member_name: str) -> None:
    """从示例数据 zip 中抽取一个演示病例到 samples/<model>/。"""
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        member = next((n for n in names if n.endswith("imagesTs/" + member_name)), None)
        if member is None:
            ts = sorted(n for n in names if "/imagesTs/" in n and n.endswith(".nii.gz"))
            if not ts:
                raise ValueError(f"示例数据 zip 中没有 imagesTs 病例: {zip_path.name}")
            member = ts[0]
        dest_dir = samples_root() / model
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / Path(member).name
        with zf.open(member) as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst)


def _download_file(
    client: httpx.Client,
    remote: str,
    dest: Path,
    expected_sha: str,
    on_progress,
    on_total,
    retries: int = DOWNLOAD_RETRIES,
) -> int:
    """流式下载单个文件并做 sha256 校验；传输类错误自动重试。"""
    url = f"{BASE_URL}/{remote}"
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            digest = hashlib.sha256()
            received = 0
            dest.parent.mkdir(parents=True, exist_ok=True)
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                length = resp.headers.get("content-length")
                if length and on_total:
                    on_total(int(length))
                with dest.open("wb") as out:
                    for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE):
                        out.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
                        if on_progress:
                            on_progress(received)
            if expected_sha and digest.hexdigest() != expected_sha:
                dest.unlink(missing_ok=True)
                raise ValueError(f"sha256 校验失败: {remote}")
            return received
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            dest.unlink(missing_ok=True)
            if attempt >= retries:
                break
            log.warning("下载重试 remote=%s attempt=%d error=%s", remote, attempt, exc)
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"下载失败 remote={remote}: {last_exc}")


def sample_index() -> dict[str, list[str]]:
    """模型名 → 已落位示例病例文件名列表（按文件名排序即通道顺序）。"""
    root = samples_root()
    out: dict[str, list[str]] = {}
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(p.name for p in d.iterdir()
                       if p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii")))
        if files:
            out[d.name] = files
    return out


def sample_paths(model_name: str) -> list[Path]:
    """指定模型的示例病例完整路径（多通道按文件名排序为通道顺序）。"""
    files = sample_index().get(model_name)
    if not files:
        raise ValueError(f"模型 {model_name} 暂无示例病例（自动准备未完成或该模型无样例）")
    return [samples_root() / model_name / name for name in files]

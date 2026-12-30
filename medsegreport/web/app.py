"""FastAPI app assembly: two pages (user workspace `/`, training workspace `/train`)
sharing one file-based state and job registry."""
from __future__ import annotations

import hmac
import io
import os
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..config import (
    clear_user_config,
    load_config,
    public_llm_config,
    save_user_config,
    validate_llm_patch,
)
from ..contracts import KeySlice, QuantResult, ReportResult
from ..infer.pipeline import infer_file
from ..infer.slices import (
    AXIS_BY_NAME,
    DEFAULT_TARGET,
    DISPLAY_MODES,
    MAX_WALL_SLICES,
    SORT_MODES,
    SliceSource,
    input_image_path,
)
from ..infer.visual3d import visual3d_asset
from ..logging_conf import get_logger
from ..models import bootstrap
from ..report.llm import LLMError, OpenAICompatClient
from ..report.pdf import render_report_pdf
from ..report.service import generate_report
from ..report.templates import (
    DEFAULT_DEPARTMENT,
    DEFAULT_EXAM,
    catalog,
    compose_template,
    delete_template,
    export_template,
    import_template,
    save_template,
)
from ..storage import list_datasets, list_models, new_run_id, read_json, run_dir, runs_dir, write_json_atomic
from ..train.runner import train, validate
from .dataset_upload import import_dataset_zip, make_work_dir, save_zip, validate_dataset_name
from .jobs import get_job, submit_cpu, submit_gpu

STATIC = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """启动时检测：无已导入模型则后台自动下载预训练模型与示例病例（可禁用）。"""
    bootstrap.maybe_start()
    yield


app = FastAPI(title="MedSegReport", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
ARTIFACTS = {"meta.json", "quant.json", "report.json", "metrics.json", "mask.nii.gz"}
MAX_UPLOAD = 512 * 1024 * 1024
UPLOAD_CHUNK = 8 * 1024 * 1024
log = get_logger("web.app")


@app.middleware("http")
async def _web_token_guard(request: Request, call_next):
    """Optional access token for all /api routes (enable by MEDSEGREPORT_WEB_TOKEN).

    Static page shells stay open so the browser can render the token prompt;
    every data route requires the token via `X-Auth-Token` header or `?token=`.
    """
    expected = os.environ.get("MEDSEGREPORT_WEB_TOKEN", "")
    if expected and request.url.path.startswith("/api"):
        provided = request.headers.get("x-auth-token") or request.query_params.get("token") or ""
        if not hmac.compare_digest(str(provided), expected):
            return JSONResponse({"detail": "unauthorized: 需要访问令牌"}, status_code=401)
    return await call_next(request)


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/train")
def train_page():
    return FileResponse(STATIC / "train.html")


@app.get("/templates")
def templates_page():
    return FileResponse(STATIC / "templates.html")


@app.get("/api/state")
def state():
    cfg = load_config()
    runs = []
    root = runs_dir()
    if root.exists():
        for d in sorted(root.iterdir(), reverse=True)[:20]:
            meta = d / "meta.json"
            if d.is_dir() and meta.exists():
                runs.append(read_json(meta))
    return {
        "datasets": [d.model_dump() for d in list_datasets()],
        "models": [m.model_dump() for m in list_models()],
        "runs": runs,
        "llm": public_llm_config(cfg),
        "disclaimer": cfg["disclaimer"],
    }


@app.get("/api/bootstrap")
def api_bootstrap_state():
    """First-run auto-download progress (polled by the page progress card)."""
    return bootstrap.read_state()


@app.post("/api/bootstrap/retry")
def api_bootstrap_retry():
    return bootstrap.maybe_start(force=True)


@app.get("/api/samples")
def api_samples():
    """Model name → sample case filenames (sorted names are channel order).

    `planned` 为预置示例计划覆盖的模型名，供前端区分"可自动下载"与"本就无示例"。
    """
    planned = list(dict.fromkeys(str(p["model"]) for p in bootstrap.SAMPLE_PLANS))
    return {"samples": bootstrap.sample_index(), "planned": planned}


@app.put("/api/llm/config")
def api_save_llm_config(payload: dict[str, Any] = Body(...)):
    try:
        save_user_config(payload)
    except (ValueError, TypeError) as exc:
        log.warning("大模型配置保存被拒绝 fields=%s error=%s", sorted(payload), exc)
        raise HTTPException(422, str(exc)) from exc
    return public_llm_config(load_config())


@app.delete("/api/llm/config")
def api_clear_llm_config():
    clear_user_config()
    return public_llm_config(load_config())


@app.post("/api/llm/test")
def api_test_llm(payload: dict[str, Any] = Body(default={})):
    try:
        patch = validate_llm_patch(payload)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    llm = dict(load_config()["llm"])
    llm.update(patch)
    llm["enabled"] = True
    llm["send_images"] = False
    llm["timeout"] = min(float(llm.get("timeout", 60)), 20.0)
    log.info("大模型连接测试开始 model=%s base_url=%s", llm["model"], llm["base_url"])
    try:
        reply = OpenAICompatClient(llm).chat("请只回复 OK 两个字母。")
    except LLMError as exc:
        log.warning("大模型连接测试失败 model=%s error=%s", llm["model"], exc, exc_info=True)
        raise HTTPException(400, str(exc)) from exc
    log.info("大模型连接测试成功 model=%s", llm["model"])
    return {"ok": True, "model": llm["model"], "base_url": llm["base_url"], "reply": reply[:200]}


@app.post("/api/datasets")
async def api_import_dataset(
    file: UploadFile = File(...),
    name: str = Form(...),
    dataset_id: str = Form(""),
    seed: int = Form(42),
):
    """Import an nnU-Net/MSD raw dataset zip from the training page."""
    validate_dataset_name(name)
    job_id = new_run_id("prepare")
    work = make_work_dir(job_id)
    zip_path = work / "dataset.zip"
    size = await save_zip(file, zip_path)
    log.info("数据集上传完成 job=%s name=%s bytes=%d", job_id, name, size)
    return submit_cpu(
        "prepare",
        import_dataset_zip, zip_path, name, dataset_id.strip(), seed, work,
        run_id=job_id,
    )


@app.post("/api/train")
def api_train(
    dataset: str = Form(...),
    fold: int = Form(0),
    configuration: str = Form("3d_fullres"),
    device: str = Form("cuda"),
    version: str = Form("0.1.0"),
    resume: bool = Form(False),
    trainer_class: str = Form("nnUNetTrainer"),
):
    return submit_gpu("train", train, dataset, run_id=None, version=version, fold=fold,
                      configuration=configuration, device=device, resume=resume,
                      trainer_class=trainer_class)


@app.post("/api/validate")
def api_validate(
    dataset: str = Form(...),
    model: str = Form(...),
    version: str = Form(...),
    split: str = Form("val"),
):
    return submit_gpu("validate", validate, dataset, model, version, split=split)


@app.post("/api/infer")
async def api_infer(
    file: list[UploadFile] | None = File(None),
    model: str = Form(...),
    version: str = Form(...),
    with_report: bool = Form(False),
    sample: str = Form(""),
):
    """Accept uploaded 3D NIfTI files, a 4D NIfTI, or a server-side sample case name."""
    job_id = new_run_id("infer")
    rdir = run_dir(job_id)
    rdir.mkdir(parents=True, exist_ok=True)
    temp_uploads: list[Path] = []
    input_paths: list[Path] = []
    total = 0
    try:
        if file:
            for idx, item in enumerate(file):
                name = item.filename or ""
                if not (name.endswith(".nii.gz") or name.endswith(".nii")):
                    raise HTTPException(422, "仅支持 .nii 或 .nii.gz 文件")
                dest = rdir / f"upload_{idx:04d}{'.nii.gz' if name.endswith('.nii.gz') else '.nii'}"
                with dest.open("wb") as out:
                    while True:
                        chunk = await item.read(UPLOAD_CHUNK)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > MAX_UPLOAD:
                            raise HTTPException(413, "文件为空或超过 512MB 限制")
                        out.write(chunk)
                if dest.stat().st_size == 0:
                    raise HTTPException(413, "上传内容为空")
                temp_uploads.append(dest)
            input_paths = temp_uploads
        elif sample:
            if sample != model:
                raise HTTPException(422, "示例病例与所选模型不匹配")
            try:
                input_paths = bootstrap.sample_paths(sample)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            total = sum(p.stat().st_size for p in input_paths)
        else:
            raise HTTPException(422, "请选择 NIfTI 文件，或勾选示例病例")
    except Exception:
        for path in temp_uploads:
            path.unlink(missing_ok=True)
        raise

    def run_infer():
        try:
            return infer_file(input_paths, model, version, run_id=job_id, with_report=with_report)
        finally:
            # 仅清理浏览器上传的临时文件；服务端示例病例常驻复用
            for path in temp_uploads:
                path.unlink(missing_ok=True)

    log.info("推理任务提交 job=%s model=%s/%s channels=%d with_report=%s sample=%s bytes=%d",
             job_id, model, version, len(input_paths), with_report, sample or "-", total)
    return submit_gpu("infer", run_infer, run_id=job_id)


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    return get_job(job_id)


def _requires_done_infer(run_id: str) -> tuple[Path, dict]:
    """Resolve a finished inference run directory and its quant.json."""
    rdir = run_dir(run_id).resolve()
    meta_file = rdir / "meta.json"
    quant_file = rdir / "quant.json"
    if not meta_file.is_file() or not quant_file.is_file():
        raise HTTPException(404, "运行记录不存在或尚无定量结果")
    meta = read_json(meta_file)
    if meta.get("task") != "infer" or meta.get("status") != "done":
        raise HTTPException(409, "该运行尚未完成推理")
    return rdir, read_json(quant_file)


def _make_slice_source(rdir: Path, quant: dict) -> SliceSource:
    cfg = load_config()
    labels = {str(item["name"]): int(item["label"]) for item in quant.get("labels", [])}
    return SliceSource(
        rdir, labels, quant["spacing_mm"],
        tuple(cfg.get("slice_window_percentiles", [1.0, 99.0])),
    )


def _slice_source(run_id: str) -> SliceSource:
    """Build a SliceSource from the persisted NIfTI pair and quant labels."""
    rdir, quant = _requires_done_infer(run_id)
    if input_image_path(rdir) is None or not (rdir / "mask.nii.gz").is_file():
        raise HTTPException(404, "缺少影像或掩膜文件，无法按需渲染切片")
    return _make_slice_source(rdir, quant)


@app.get("/api/runs/{run_id}/slices")
def api_slices(
    run_id: str,
    axis: str = "axial",
    step: int = 1,
    min_area: int = 0,
    sort: str = "index",
    limit: int = MAX_WALL_SLICES,
    mode: str = "overlay",
):
    """List slices of one axis filtered by sampling interval and lesion area."""
    if axis not in AXIS_BY_NAME or sort not in SORT_MODES or mode not in DISPLAY_MODES:
        raise HTTPException(422, "切片筛选参数不合法")
    try:
        return _slice_source(run_id).info(axis, step, min_area, sort, limit, mode).model_dump()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/runs/{run_id}/slice-image/{axis}/{index}")
def api_slice_image(
    run_id: str,
    axis: str,
    index: int,
    mode: str = "overlay",
    target: int = DEFAULT_TARGET,
):
    """Render (and cache) one slice PNG at the requested display mode and size."""
    if axis not in AXIS_BY_NAME or mode not in DISPLAY_MODES:
        raise HTTPException(422, "切片参数不合法")
    source = _slice_source(run_id)
    try:
        if target <= DEFAULT_TARGET:
            path = source.cache_path(axis, index, mode=mode)
            return FileResponse(
                path, media_type="image/png",
                headers={"Cache-Control": "private, max-age=3600"},
            )
        pil = source.render(axis, index, mode=mode, target=target)
    except (IndexError, ValueError) as exc:
        raise HTTPException(404, str(exc)) from exc
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/runs/{run_id}/report")
def api_generate_report(run_id: str, payload: dict[str, Any] = Body(...)):
    """Generate a report draft using the slices explicitly picked by the clinician."""
    rdir, quant_data = _requires_done_infer(run_id)
    quant = QuantResult.model_validate(quant_data)
    raw_slices = payload.get("slices", [])
    if not isinstance(raw_slices, list):
        raise HTTPException(422, "slices 需为数组")
    source: SliceSource | None = None
    if raw_slices:
        if input_image_path(rdir) is None or not (rdir / "mask.nii.gz").is_file():
            raise HTTPException(404, "缺少影像或掩膜文件，无法按需渲染切片")
        source = _make_slice_source(rdir, quant_data)
    seen: set[tuple[str, int]] = set()
    chosen: list[KeySlice] = []
    for item in raw_slices:
        if not isinstance(item, dict) or item.get("axis") not in AXIS_BY_NAME:
            raise HTTPException(422, "切片轴位不合法")
        try:
            index = int(item["index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(422, "切片索引不合法") from exc
        if (item["axis"], index) in seen:
            continue
        seen.add((item["axis"], index))
        try:
            source.cache_path(item["axis"], index, mode="overlay")
            chosen.append(source.key_slice(item["axis"], index, mode="overlay"))
        except (IndexError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    cfg = load_config()
    llm = cfg["llm"]
    max_slices = int(llm.get("max_slices", 3))
    if bool(llm.get("send_images", True)) and len(chosen) > max_slices:
        raise HTTPException(422, f"已选 {len(chosen)} 张，超过最多送模张数 {max_slices}，请减少勾选或调大网页上限")
    try:
        template = compose_template(
            str(payload.get("department_id") or DEFAULT_DEPARTMENT),
            str(payload.get("exam_id") or DEFAULT_EXAM),
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    report = generate_report(
        quant, slices_dir=rdir, cfg=cfg, quant_file="quant.json",
        selected_slices=chosen, template=template,
    )
    write_json_atomic(rdir / "report.json", report.model_dump())
    log.info("手动报告生成 run_id=%s template=%s selected=%s status=%s", run_id,
             template.ref.name, [f"{s.axis}:{s.index}" for s in chosen], report.status)
    return report.model_dump()


@app.get("/api/templates")
def api_templates():
    return catalog()


@app.post("/api/templates/import")
def api_import_template(payload: dict[str, Any] = Body(...)):
    try:
        return import_template(payload)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/templates")
def api_save_template(payload: dict[str, Any] = Body(...)):
    try:
        return save_template(payload.get("kind"), payload.get("template"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/templates/{kind}/{template_id}/export")
def api_export_template(kind: str, template_id: str):
    try:
        return export_template(kind, template_id)
    except KeyError as exc:
        raise HTTPException(404, "模板不存在") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.put("/api/templates/{kind}/{template_id}")
def api_update_template(kind: str, template_id: str, payload: dict[str, Any] = Body(...)):
    try:
        data = {**payload, "id": template_id}
        saved = save_template(kind, data)
        return saved
    except ValueError as exc:
        if "只读" in str(exc):
            raise HTTPException(403, str(exc)) from exc
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/templates/{kind}/{template_id}")
def api_delete_template(kind: str, template_id: str):
    try:
        if not delete_template(kind, template_id):
            raise HTTPException(404, "模板不存在")
    except ValueError as exc:
        raise HTTPException(403, str(exc)) from exc
    return {"ok": True}


@app.get("/api/runs/{run_id}/selected-slices.zip")
def api_selected_slices_zip(run_id: str, keys: str = ""):
    """Bundle the clinician's selected slice PNGs into a ZIP for offline review."""
    rdir, quant_data = _requires_done_infer(run_id)
    pairs: list[tuple[str, int]] = []
    for token in keys.split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 2 or parts[0] not in AXIS_BY_NAME:
            raise HTTPException(422, "切片参数不合法")
        try:
            index = int(parts[1])
        except ValueError as exc:
            raise HTTPException(422, "切片索引不合法") from exc
        if (parts[0], index) not in pairs:
            pairs.append((parts[0], index))
    if not pairs:
        raise HTTPException(422, "请先勾选至少一张切片")
    if input_image_path(rdir) is None or not (rdir / "mask.nii.gz").is_file():
        raise HTTPException(404, "缺少影像或掩膜文件，无法渲染切片")
    source = _make_slice_source(rdir, quant_data)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for axis, index in pairs:
            try:
                path = source.cache_path(axis, index, mode="overlay")
            except (IndexError, ValueError) as exc:
                raise HTTPException(404, str(exc)) from exc
            zf.write(path, arcname=path.name)
    return Response(
        content=buf.getvalue(), media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="selected_slices.zip"'},
    )


@app.get("/api/runs/{run_id}/report.pdf")
def api_report_pdf(run_id: str):
    """Export the report draft, quantitative table and picked slices as PDF."""
    rdir = run_dir(run_id).resolve()
    quant_file, report_file = rdir / "quant.json", rdir / "report.json"
    if not quant_file.is_file() or not report_file.is_file():
        raise HTTPException(404, "报告草稿尚未生成，请先勾选切片生成报告")
    try:
        blob = render_report_pdf(
            QuantResult.model_validate(read_json(quant_file)),
            ReportResult.model_validate(read_json(report_file)),
            slices_dir=rdir,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(500, f"PDF 生成失败: {exc}") from exc
    return Response(
        content=blob, media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="report.pdf"'},
    )


@app.get("/api/runs/{run_id}/visual3d")
def api_visual3d(run_id: str):
    """Cached marching-cubes isosurface asset for the interactive 3D view."""
    rdir, quant_data = _requires_done_infer(run_id)
    if not (rdir / "mask.nii.gz").is_file():
        raise HTTPException(404, "缺少掩膜文件，无法生成 3D 视图")
    try:
        asset = visual3d_asset(rdir, quant_data)
    except (OSError, ValueError) as exc:
        log.exception("3D 资产生成失败 run_id=%s error=%s", run_id, exc)
        raise HTTPException(500, f"3D 资产生成失败: {exc}") from exc
    return asset.model_dump()


@app.get("/api/runs/{run_id}/{artifact:path}")
def api_artifact(run_id: str, artifact: str):
    """Whitelisted artifact downloads; declared last so specific routes win."""
    rdir = run_dir(run_id).resolve()
    if ".." in Path(artifact).parts:
        raise HTTPException(400, "非法路径")
    target = (rdir / artifact).resolve()
    if not target.is_relative_to(rdir) or not target.is_file():
        raise HTTPException(404, "文件不存在")
    allowed = artifact in ARTIFACTS or (
        artifact.startswith("key_slices/") and artifact.endswith(".png") and "/" not in artifact[len("key_slices/"):]
    )
    if not allowed:
        raise HTTPException(403, "不允许访问该文件")
    media = "application/octet-stream"
    if target.suffix == ".json":
        media = "application/json; charset=utf-8"
    elif target.suffix == ".png":
        media = "image/png"
    elif target.name.endswith(".nii.gz"):
        media = "application/gzip"
    return FileResponse(target, media_type=media, filename=target.name)

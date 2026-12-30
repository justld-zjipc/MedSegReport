"""Render a review-ready PDF from QuantResult + ReportResult.

Pure presentation layer: takes validated contracts and the directory containing
the cached slice PNGs, returns PDF bytes. No LLM, FastAPI or CLI coupling.
"""
from __future__ import annotations

import io
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ..contracts import QuantResult, ReportResult
from ..logging_conf import get_logger
from ..storage import read_json

log = get_logger("report.pdf")
FONT = "STSong-Light"
PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * MARGIN
MAX_IMAGE_W = CONTENT_W - 16 * mm
MAX_IMAGE_H = 108 * mm
AXIS_TAG = {"axial": "Z", "coronal": "Y", "sagittal": "X"}
STATUS_LABEL = {"generated": "已生成", "disabled": "未启用", "failed": "生成失败", "none": "待生成"}


def _ensure_font() -> None:
    try:
        pdfmetrics.getFont(FONT)
    except KeyError:
        pdfmetrics.registerFont(UnicodeCIDFont(FONT))


def _style(size: float, leading: float, color=colors.HexColor("#1e293b"), space_after: float = 4) -> ParagraphStyle:
    return ParagraphStyle(
        f"msr-{size}-{leading}-{space_after}",
        fontName=FONT,
        fontSize=size,
        leading=leading,
        textColor=color,
        wordWrap="CJK",
        spaceAfter=space_after,
    )


def _para(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(MARGIN, 10 * mm, "MedSegReport · AI 生成草稿，仅供科研与教学参考，需由临床医师复核")
    canvas.drawRightString(PAGE_W - MARGIN, 10 * mm, f"第 {doc.page} 页")
    canvas.restoreState()


def render_report_pdf(
    quant: QuantResult,
    report: ReportResult,
    slices_dir: Path | None = None,
) -> bytes:
    """Build PDF bytes from validated contracts and cached slice PNGs."""
    _ensure_font()
    title_s = _style(16, 22, colors.HexColor("#0f172a"), 10)
    heading_s = _style(12, 18, colors.HexColor("#1d4ed8"), 6)
    body_s = _style(9.5, 15)
    muted_s = _style(8.5, 13, colors.HexColor("#64748b"), 4)
    caption_s = _style(8.5, 13, colors.HexColor("#475569"), 8)
    warn_s = _style(9, 14, colors.HexColor("#92400e"), 4)

    story = [_para("MedSegReport 医学影像分割报告草稿", title_s)]
    tmpl = report.template
    template_label = (
        f"{tmpl.name}（{tmpl.department_name} / {tmpl.exam_name}，v{tmpl.version}）"
        if tmpl else "通用默认模板（旧版记录）"
    )
    meta = [
        ["病例", quant.case_id, "模型", f"{quant.model.get('name', '')}/{quant.model.get('version', '')}"],
        ["后端", quant.model.get("backend", ""), "报告状态", STATUS_LABEL.get(report.status, report.status)],
        ["影像形状", "×".join(str(x) for x in quant.shape), "体素间距", "×".join(str(x) for x in quant.spacing_mm) + " mm"],
        ["前景总体积", f"{quant.total_foreground_volume_ml} mL", "生成时间", report.created_at],
        ["报告模板", template_label, "", ""],
    ]
    meta_table = Table(meta, colWidths=[26 * mm, 62 * mm, 26 * mm, CONTENT_W - 114 * mm])
    meta_table.setStyle(TableStyle([
        ("SPAN", (1, 4), (3, 4)),
        ("FONTNAME", (0, 0), (-1, -1), FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#64748b")),
        ("TEXTCOLOR", (2, 0), (2, -1), colors.HexColor("#64748b")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.extend([meta_table, Spacer(1, 10)])

    story.append(_para("一、分割定量结果", heading_s))
    rows = [["标签", "标签值", "体素", "体积 (mL)", "占比 (%)", "连通域"]]
    for item in quant.labels:
        rows.append([
            item.name, str(item.label), str(item.voxels),
            f"{item.volume_ml:.4f}", f"{item.volume_ratio * 100:.2f}", str(item.components),
        ])
    quant_table = Table(rows, colWidths=[CONTENT_W * x for x in (0.26, 0.11, 0.16, 0.19, 0.16, 0.12)], repeatRows=1)
    quant_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eff6ff")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([
        quant_table,
        _para(f"前景总体积 {quant.total_foreground_voxels} 体素 / {quant.total_foreground_volume_ml} mL", muted_s),
        Spacer(1, 8),
    ])

    story.append(_para("二、报告草稿", heading_s))
    if report.sections:
        for sec in report.sections:
            story.append(_para(sec.title, body_s))
            lines = [line.strip() for line in sec.content.splitlines()]
            for line in [line for line in lines if line] or [""]:
                story.append(_para("• " + line, body_s))
    else:
        if report.findings:
            story.append(_para("所见", body_s))
            for item in report.findings:
                story.append(_para("• " + str(item), body_s))
        for label, value in (("印象", report.impression), ("建议", report.recommendation), ("不确定性", report.uncertainty)):
            if value:
                story.append(_para(label, body_s))
                story.append(_para(value, body_s))
    if report.error:
        story.append(_para("错误信息", warn_s))
        story.append(_para(report.error, warn_s))
    if not (report.sections or report.findings or report.impression or report.recommendation
            or report.uncertainty or report.error):
        story.append(_para("暂无报告草稿内容。", muted_s))

    disclaimer = Table([[_para(report.disclaimer or quant.disclaimer, warn_s)]], colWidths=[CONTENT_W])
    disclaimer.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fef3c7")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#fcd34d")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.extend([Spacer(1, 4), disclaimer, Spacer(1, 10)])

    provider_label = f"{report.provider.get('model', '')} @ {report.provider.get('base_url', '')}".strip(" @")
    story.append(_para(f"生成服务记录（非临床内容）：大模型 {provider_label}", muted_s))
    story.append(Spacer(1, 6))

    story.append(_para("三、本次送模切片", heading_s))
    if not report.selected_slices:
        story.append(_para("本次报告未附带切片图像。", muted_s))
    else:
        for idx, item in enumerate(report.selected_slices, 1):
            path = (slices_dir / item.file) if slices_dir else None
            caption = (
                f"图 {idx}　{item.axis.upper()}/{AXIS_TAG.get(item.axis, '')} #{item.index}"
                f"　层面前景体素数 {item.foreground_voxels} vox　({item.file})"
            )
            if path and path.is_file():
                img = Image(str(path))
                scale = min(MAX_IMAGE_W / img.imageWidth, MAX_IMAGE_H / img.imageHeight, 1.0)
                img.drawWidth = img.imageWidth * scale
                img.drawHeight = img.imageHeight * scale
                story.append(KeepTogether([img, _para(caption, caption_s)]))
            else:
                story.append(_para(caption + " · 切片文件缺失", muted_s))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=16 * mm,
        title=f"MedSegReport {quant.case_id}", author="MedSegReport",
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def write_report_pdf(
    quant_path: Path,
    report_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Load quant/report JSON from disk and write the rendered PDF."""
    quant_path = Path(quant_path)
    rdir = quant_path.parent
    report_path = Path(report_path) if report_path else rdir / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"报告草稿不存在: {report_path}（请先生成报告）")
    quant = QuantResult.model_validate(read_json(quant_path))
    report = ReportResult.model_validate(read_json(report_path))
    blob = render_report_pdf(quant, report, slices_dir=rdir)
    out = Path(out_path) if out_path else rdir / "report.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    log.info("PDF 报告写出 path=%s bytes=%d slices=%d", out, len(blob), len(report.selected_slices))
    return out

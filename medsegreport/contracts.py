"""Shared data contracts between data, segmentation, quantification and reporting."""
from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class DatasetSpec(BaseModel):
    name: str
    task: str = "segmentation"
    modality: list[str] = Field(default_factory=lambda: ["MRI"])
    channels: dict[str, str] = Field(default_factory=lambda: {"0": "MRI"})
    labels: dict[str, int]
    spacing_assumption_mm: list[float] = [1.0, 1.0, 1.0]
    dataset_id: str = ""
    num_training: int = 0
    num_test: int = 0
    source: str = ""
    created_at: str = Field(default_factory=utc_now)


class SplitSpec(BaseModel):
    train: list[str]
    val: list[str]
    test: list[str] = Field(default_factory=list)


class ModelSpec(BaseModel):
    name: str
    version: str
    backend: str = "nnunet"
    dataset: str
    dataset_id: str = "Dataset004_Hippocampus"
    configuration: str = "3d_fullres"
    folds: list[int] = Field(default_factory=lambda: [0])
    checkpoint: str = "checkpoint_best.safetensors"
    device: str = "cuda"
    labels: dict[str, int]
    note: str = ""
    display_name: str = ""
    created_at: str = Field(default_factory=utc_now)


class TrainConfig(BaseModel):
    fold: int = 0
    configuration: str = "3d_fullres"
    device: str = "cuda"
    trainer_class: str = "nnUNetTrainer"
    resume: bool = False


class LabelStat(BaseModel):
    label: int
    name: str
    voxels: int
    volume_ml: float
    volume_ratio: float
    bbox_vox: list[int]
    centroid_mm: list[float]
    components: int


class KeySlice(BaseModel):
    axis: str
    index: int
    foreground_voxels: int
    file: str


class SliceItem(KeySlice):
    """A single slice in the interactive filter wall (extends KeySlice)."""
    coordinate_mm: float
    area_ratio: float
    is_peak: bool = False
    mode: str = "overlay"


class SliceQueryResult(BaseModel):
    """Filtered slice listing for one anatomical axis."""
    axis: str
    depth: int
    step: int
    min_area: int
    sort: str
    total: int
    peak_index: int
    limit: int
    items: list[SliceItem]


class QuantResult(BaseModel):
    case_id: str
    image_file: str
    shape: list[int]
    spacing_mm: list[float]
    modality: list[str]
    labels: list[LabelStat]
    total_foreground_voxels: int
    total_foreground_volume_ml: float
    key_slices: list[KeySlice]
    model: dict[str, str]
    created_at: str = Field(default_factory=utc_now)
    disclaimer: str


class ReportSection(BaseModel):
    """One template-driven section of a generated report draft."""
    key: str
    title: str
    content: str
    required: bool = False
    hint: str = ""


class ReportTemplateRef(BaseModel):
    """Traceable reference to the department + exam template pair used."""
    name: str
    department_id: str
    department_name: str
    exam_id: str
    exam_name: str
    version: str


class ReportResult(BaseModel):
    status: str  # generated | disabled | failed
    case_id: str
    model: dict[str, str]
    provider: dict[str, str] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)
    impression: str = ""
    recommendation: str = ""
    uncertainty: str = ""
    sections: list[ReportSection] = Field(default_factory=list)
    template: ReportTemplateRef | None = None
    review_required: bool = True
    disclaimer: str
    error: str = ""
    quant_file: str = ""
    selected_slices: list[KeySlice] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now)


class Visual3dLabelMesh(BaseModel):
    """One label's marching-cubes isosurface, binary buffers encoded as base64."""
    name: str
    label: int
    color: list[int]  # RGB 0-255, same palette as the 2D slice wall
    vertices: int
    triangles: int
    positions: str  # base64 float32, xyz per vertex, millimetres
    normals: str  # base64 float32, xyz per vertex
    indices: str  # base64 uint32, three per triangle


class Visual3dAsset(BaseModel):
    """Cached 3D visualization asset served by GET /api/runs/{run_id}/visual3d."""
    version: int = 1
    case_id: str
    shape: list[int]
    spacing_mm: list[float]
    factor: int = 1  # downsample step actually applied (1 = full resolution)
    truncated: bool = False  # triangle cap exceeded even at max downsample
    labels: list[Visual3dLabelMesh] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now)

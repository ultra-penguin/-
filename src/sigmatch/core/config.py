from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class VerificationConfig:
    min_inliers: int = 10
    min_inlier_ratio: float = 0.45
    min_hull_coverage: float = 0.12
    min_grid_coverage: float = 0.25
    max_reprojection_error: float = 3.0
    min_area_ratio: float = 0.0005
    max_area_ratio: float = 1.0
    max_edge_ratio: float = 15.0
    min_visible_fraction: float = 0.95
    min_alignment_valid_fraction: float = 0.95
    stroke_tolerance_px: float = 2.5
    min_stroke_precision: float = 0.68
    min_stroke_recall: float = 0.72
    min_stroke_f1: float = 0.72
    exact_tolerance_px: float = 1.25
    min_exact_precision: float = 0.90
    min_exact_recall: float = 0.90
    min_local_agreement: float = 0.72
    local_grid_size: int = 6
    min_local_ink: int = 30
    max_chamfer_px: float = 0.85
    min_projected_short_side: float = 65
    min_ink_contrast: float = 35
    background_ink_contrast_fraction: float = 0.70
    local_window_overlap: float = 0.25


@dataclass(frozen=True)
class Config:
    max_image_side: int = 1400
    max_keypoints: int = 2048
    sift_contrast_threshold: float = 0.0066667
    ratio_threshold: float = 0.75
    ransac_threshold_px: float = 3.0
    ransac_max_iters: int = 5000
    seed: int = 20261218
    cpu_threads: int = 1
    lightglue_filter_threshold: float = 0.1
    verification: VerificationConfig = field(default_factory=VerificationConfig)

    def __post_init__(self):
        for obj in (self, self.verification):
            for f in fields(obj):
                value = getattr(obj, f.name)
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise ValueError(f"nonfinite configuration: {f.name}")
        if self.max_image_side < 64 or self.max_keypoints < 4 or self.cpu_threads < 1:
            raise ValueError("invalid image/keypoint/thread limit")
        if not 0 < self.ratio_threshold < 1 or self.ransac_threshold_px <= 0 or self.ransac_max_iters < 1:
            raise ValueError("invalid matching/RANSAC setting")
        if not 0 <= self.lightglue_filter_threshold <= 1:
            raise ValueError("invalid LightGlue filter threshold")
        v = self.verification
        for f in fields(v):
            value = getattr(v, f.name)
            if value < 0:
                raise ValueError(f"negative verification threshold: {f.name}")
            if ("ratio" in f.name and f.name != "max_edge_ratio") or any(s in f.name for s in ("coverage", "fraction", "stroke_precision", "stroke_recall", "stroke_f1", "exact_precision", "exact_recall", "local_agreement", "local_window_overlap", "background_ink_contrast_fraction")):
                if value > 1:
                    raise ValueError(f"threshold must be <= 1: {f.name}")
        if not isinstance(v.local_grid_size, int) or v.local_grid_size < 1 or v.min_local_ink < 1:
            raise ValueError("invalid local stroke grid")
        if v.min_inliers < 4 or v.max_edge_ratio < 1 or v.min_area_ratio >= v.max_area_ratio:
            raise ValueError("invalid geometric thresholds")

    @classmethod
    def load(cls, path: str | Path | None = None):
        data = json.loads(Path(path).read_text()) if path else {}
        data["verification"] = VerificationConfig(**data.get("verification", {}))
        return cls(**data)

    def to_dict(self):
        return asdict(self)

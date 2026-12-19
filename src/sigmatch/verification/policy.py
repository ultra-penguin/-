import cv2
import numpy as np
from sigmatch.verification.strokes import normalized_mask
from sigmatch.core.geometry import intersection_area


def corners(shape):
    h, w = shape[:2]
    return np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])


def geometry(H, reference_shape, target_shape, config):
    metrics, reasons = {}, []
    c = corners(reference_shape)
    homogeneous = np.column_stack([c, np.ones(4)]) @ H.T
    z = homogeneous[:, 2]
    if not np.isfinite(homogeneous).all() or np.min(np.abs(z)) < 1e-8 or not (np.all(z > 0) or np.all(z < 0)):
        return None, metrics, ["invalid_projection"]
    quad = (homogeneous[:, :2] / z[:, None]).astype(np.float32)
    area = float(cv2.contourArea(quad, oriented=True))
    if not cv2.isContourConvex(quad) or area <= 1:
        return quad, metrics, ["nonconvex_or_reflected_projection"]
    th, tw = target_shape[:2]
    area_ratio = area / (tw * th)
    edges = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    edge_ratio = float(edges.max() / max(edges.min(), 1e-8))
    visible = intersection_area(quad, corners(target_shape))
    visible_fraction = float(np.clip(visible / area, 0, 1))
    metrics.update(projected_area_ratio=area_ratio, edge_ratio=edge_ratio,
                   visible_fraction=visible_fraction)
    if not config.min_area_ratio <= area_ratio <= config.max_area_ratio:
        reasons.append("projected_area_out_of_range")
    if edge_ratio > config.max_edge_ratio:
        reasons.append("extreme_edge_ratio")
    if visible_fraction < config.min_visible_fraction:
        reasons.append("projection_outside_image")
    return quad, metrics, reasons


def stroke_similarity(reference, target, H, config):
    from sigmatch.verification.strokes import compare
    metrics, reasons, _ = compare(reference, target, H, config)
    return metrics, reasons


def verify(reference, target, H, source_points, target_points, inliers, config):
    metrics, reasons = {}, []
    count = int(inliers.sum())
    ratio = count / len(inliers)
    metrics.update(inliers=count, inlier_ratio=ratio)
    if count < config.min_inliers:
        reasons.append("insufficient_inliers")
    if ratio < config.min_inlier_ratio:
        reasons.append("low_inlier_ratio")
    src, dst = source_points[inliers], target_points[inliers]
    mask = normalized_mask(reference)
    if int(mask.sum()) < config.min_local_ink:
        reasons.append("insufficient_reference_ink")
    ys, xs = np.where(mask)
    if len(xs):
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    else:
        y0, x0 = 0, 0
        y1, x1 = np.array(reference.shape) - 1
    ink_area = max(1, (x1 - x0) * (y1 - y0))
    hull_coverage = float(cv2.contourArea(cv2.convexHull(src))) / ink_area if len(src) >= 3 else 0.0
    cells = np.floor((src - [x0, y0]) / np.maximum([x1 - x0, y1 - y0], 1) * 4)
    cells = np.clip(cells, 0, 3).astype(int)
    ink_cells = np.clip(np.floor((np.column_stack([xs, ys]) - [x0, y0]) /
                           np.maximum([x1-x0, y1-y0], 1) * 4), 0, 3).astype(int)
    occupied = {tuple(c) for c in ink_cells}
    supported = {tuple(c) for c in cells} & occupied
    grid_coverage = len(supported) / max(1, len(occupied))
    metrics.update(occupied_ink_cells=len(occupied), supported_ink_cells=len(supported),
                   reference_ink_pixels=int(mask.sum()))
    metrics.update(hull_coverage=hull_coverage, grid_coverage=grid_coverage)
    if hull_coverage < config.min_hull_coverage:
        reasons.append("poor_spatial_hull_coverage")
    if grid_coverage < config.min_grid_coverage:
        reasons.append("poor_spatial_grid_coverage")
    projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst, axis=1)
    p90 = float(np.quantile(errors, 0.9)) if len(errors) else None
    metrics.update(reprojection_mean_px=float(errors.mean()) if len(errors) else None,
                   reprojection_p90_px=p90)
    if p90 is None or not np.isfinite(p90) or p90 > config.max_reprojection_error:
        reasons.append("high_reprojection_error")
    quad, geo_metrics, geo_reasons = geometry(H, reference.shape, target.shape, config)
    metrics.update(geo_metrics)
    reasons.extend(geo_reasons)
    # Never warp a geometrically invalid candidate.
    if not geo_reasons:
        stroke_metrics, stroke_reasons = stroke_similarity(reference, target, H, config)
        metrics.update(stroke_metrics)
        reasons.extend(stroke_reasons)
    return quad, metrics, reasons

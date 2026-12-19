"""Aligned full-ink verification; no learned models or case-specific rules."""
import cv2
import numpy as np


def normalized_mask(gray):
    # Closing estimates smooth paper illumination without erasing thin dark strokes.
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    _, binary = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if float(np.ptp(normalized)) < 10:
        binary[:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 3
    return keep[labels]


def compare(reference, target, H, config):
    h, w = reference.shape
    aligned = cv2.warpPerspective(target, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255)
    valid = cv2.warpPerspective(np.ones_like(target), H, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    a, b = normalized_mask(reference), normalized_mask(aligned) & valid
    # Separate the reference pen's contrast from lighter document printing.
    # This also has an explicit limitation: similarly faint added pen marks.
    background = cv2.morphologyEx(aligned, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    normalized = cv2.divide(aligned, np.maximum(background, 1), scale=255)
    ref_background = cv2.morphologyEx(reference, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    ref_normalized = cv2.divide(reference, np.maximum(ref_background, 1), scale=255)
    pen_darkness = 255 - float(np.median(ref_normalized[a])) if a.any() else 255.
    removed = b & ((255-normalized.astype(float)) < pen_darkness * config.background_ink_contrast_fraction)
    # Retain faint/blurred pen edges near reference ink; never synthesize ink.
    reference_distance = cv2.distanceTransform((~a).astype('uint8'), cv2.DIST_L2, 5)
    removed &= reference_distance > config.stroke_tolerance_px
    b &= ~removed
    da = cv2.distanceTransform((~a).astype('uint8'), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype('uint8'), cv2.DIST_L2, 5)
    def agreement(mask, distance, tolerance):
        return float((distance[mask] <= tolerance).mean()) if mask.any() else 0.0
    precision = agreement(b, da, config.stroke_tolerance_px)
    recall = agreement(a, db, config.stroke_tolerance_px)
    ep = agreement(b, da, config.exact_tolerance_px)
    er = agreement(a, db, config.exact_tolerance_px)
    missing = a & (db > config.exact_tolerance_px)
    extra = b & (da > config.exact_tolerance_px)
    local = []
    ys, xs = np.where(a | b)
    if len(xs):
        for yy in np.array_split(np.arange(ys.min(), ys.max()+1), config.local_grid_size):
            for xx in np.array_split(np.arange(xs.min(), xs.max()+1), config.local_grid_size):
                # Overlap avoids a tiny stroke tip dominating a hard cell edge.
                py = round((ys.max()-ys.min()+1)/config.local_grid_size*config.local_window_overlap)
                px = round((xs.max()-xs.min()+1)/config.local_grid_size*config.local_window_overlap)
                wy = np.arange(max(0, int(yy[0])-py), min(h, int(yy[-1])+py+1)) if len(yy) else yy
                wx = np.arange(max(0, int(xx[0])-px), min(w, int(xx[-1])+px+1)) if len(xx) else xx
                ix = np.ix_(wy, wx)
                for mask, distance in ((a, db), (b, da)):
                    cell = mask[ix]
                    if cell.sum() >= config.min_local_ink:
                        local.append(agreement(cell, distance[ix], config.exact_tolerance_px))
    chamfer = max(float(da[b].mean()) if b.any() else float(max(h,w)),
                  float(db[a].mean()) if a.any() else float(max(h,w)))
    f1 = 2*precision*recall/max(precision+recall, 1e-8)
    metrics = dict(stroke_precision=precision, stroke_recall=recall, stroke_f1=f1,
                   exact_precision=ep, exact_recall=er, local_min_agreement=min(local, default=0.),
                   chamfer_px=chamfer, missing_ink_fraction=1-er, extra_ink_fraction=1-ep,
                   alignment_valid_fraction=float(valid.mean()), background_ink_pixels_removed=int(removed.sum()))
    reasons = []
    for key, threshold, reason in [('stroke_precision',config.min_stroke_precision,'stroke_precision_too_low'),
            ('stroke_recall',config.min_stroke_recall,'stroke_recall_too_low'),
            ('stroke_f1',config.min_stroke_f1,'stroke_f1_too_low'),
            ('exact_precision',config.min_exact_precision,'exact_precision_too_low'),
            ('exact_recall',config.min_exact_recall,'exact_recall_too_low'),
            ('local_min_agreement',config.min_local_agreement,'local_stroke_mismatch'),
            ('alignment_valid_fraction',config.min_alignment_valid_fraction,'insufficient_alignment_overlap')]:
        if metrics[key] < threshold:
            reasons.append(reason)
    if chamfer > config.max_chamfer_px:
        reasons.append('chamfer_too_high')
    quad = cv2.perspectiveTransform(np.float32([[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]]), H)[0]
    short = float(np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1).min())
    contrast = float(np.median(aligned[~b])-np.median(aligned[b])) if b.any() and (~b).any() else 0.
    metrics.update(projected_short_side=short, ink_contrast=contrast)
    if short < config.min_projected_short_side or contrast < config.min_ink_contrast:
        reasons.append('insufficient_image_quality')
    return metrics, reasons, dict(aligned=aligned, reference_mask=a, target_mask=b, missing=missing, extra=extra)

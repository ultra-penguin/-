import cv2
import numpy as np
from sigmatch.core.geometry import intersection_area


def polygon_iou(a, b):
    if a is None or b is None:
        return 0.0
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != (4, 2) or b.shape != (4, 2) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return 0.0
    if not cv2.isContourConvex(a) or not cv2.isContourConvex(b):
        return 0.0
    intersection = intersection_area(a, b)
    union = abs(cv2.contourArea(a)) + abs(cv2.contourArea(b)) - intersection
    return float(np.clip(intersection / union, 0, 1)) if union > 0 else 0.0


def summarize(rows, iou_threshold=0.5):
    tp = sum(r["positive"] and r["result"]["matched"] for r in rows)
    fp = sum(not r["positive"] and r["result"]["matched"] for r in rows)
    fn = sum(r["positive"] and not r["result"]["matched"] for r in rows)
    tn = sum(not r["positive"] and not r["result"]["matched"] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    times = [r["result"]["timings_ms"]["total"] for r in rows]
    positives = [r for r in rows if r["positive"]]
    accepted = [r for r in positives if r["result"]["matched"]]
    localized_tp = sum(r["iou"] >= iou_threshold for r in accepted)
    # A positive accepted at the wrong location contributes both a localization FP and FN.
    loc_fp = fp + tp - localized_tp
    loc_fn = len(positives) - localized_tp
    loc_precision = localized_tp / (localized_tp + loc_fp) if localized_tp + loc_fp else 0.0
    loc_recall = localized_tp / len(positives) if positives else 0.0
    uncertain = [r for r in rows if r['result'].get('decision') == 'UNCERTAIN']
    negatives = [r for r in rows if not r['positive']]
    return dict(uncertain_count=len(uncertain), uncertain_rate=len(uncertain)/len(rows) if rows else 0.,
                uncertain_positive_ids=[r['id'] for r in uncertain if r['positive']],
                hard_negative_false_positive_rate=fp/len(negatives) if negatives else None,
                cases=len(rows), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                mean_iou_all_positives=float(np.mean([r["iou"] for r in positives])) if positives else None,
                mean_iou_accepted_positives=float(np.mean([r["iou"] for r in accepted])) if accepted else None,
                localization=dict(iou_threshold=iou_threshold, tp=localized_tp, fp=loc_fp, fn=loc_fn,
                                  precision=loc_precision, recall=loc_recall,
                                  f1=2 * loc_precision * loc_recall / (loc_precision + loc_recall) if loc_precision + loc_recall else 0.0),
                cpu_ms_mean=float(np.mean(times)) if times else None,
                cpu_ms_median=float(np.median(times)) if times else None,
                cpu_ms_p95=float(np.quantile(times, 0.95)) if times else None)

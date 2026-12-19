"""Similarity-specific background normalization, without changing Exact preprocessing."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Prepared:
    canvas: np.ndarray
    quality: dict


def prepare(image, settings):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError('uint8 grayscale or BGR image required')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape
    if min(h, w) < 16 or h*w > 24_000_000 or max(h, w) > 12000:
        raise ValueError('image dimensions outside supported limits')
    scale = min(1., settings['max_side'] / max(h, w))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    flat = cv2.divide(gray, np.maximum(background, 1), scale=255)
    contrast = int(flat.max()) - int(flat.min())
    _, ink = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= settings['min_component_pixels']:
            keep[labels == label] = 255
    ys, xs = np.nonzero(keep)
    quality = dict(ink_pixels=len(xs), contrast=contrast, usable=True, reasons=[])
    if len(xs) < settings['min_ink_pixels'] or contrast < settings['min_contrast']:
        quality.update(usable=False, reasons=['insufficient_ink_or_contrast'])
        return Prepared(np.full((170, 242), 255, np.uint8), quality)
    x, y, rw, rh = int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)
    quality.update(ink_bbox=[x, y, rw, rh], aspect_ratio=rw/rh)
    # Preserve the continuous ink intensity; remove isolated threshold components.
    crop = flat[y:y+rh, x:x+rw].copy()
    crop[keep[y:y+rh, x:x+rw] == 0] = 255
    factor = min(210/rw, 138/rh)
    nw, nh = max(1, round(rw*factor)), max(1, round(rh*factor))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    canvas = np.full((170, 242), 255, np.uint8)
    oy, ox = (170-nh)//2, (242-nw)//2
    canvas[oy:oy+nh, ox:ox+nw] = crop
    return Prepared(canvas, quality)

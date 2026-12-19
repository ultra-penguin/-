"""Recall-oriented connected ink proposals; no sliding-window model inference."""
from dataclasses import asdict, dataclass
from time import perf_counter
import math
import cv2
import numpy as np


@dataclass(frozen=True)
class SearchLimits:
    max_side: int = 1800
    max_components: int = 6000
    max_candidates: int = 96
    max_match_ms: int = 5000

    def __post_init__(self):
        for key, low, high in [('max_side',256,2400), ('max_components',100,12000),
                               ('max_candidates',1,256), ('max_match_ms',1,30000)]:
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'{key} must be an integer between {low} and {high}')

    def to_dict(self):
        return asdict(self)


def overlap(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0]+a[2], b[0]+b[2]), min(a[1]+a[3], b[1]+b[3])
    intersection = max(0, right-x)*max(0, bottom-y)
    return intersection / max(1, a[2]*a[3]+b[2]*b[3]-intersection)


def generate(image, limits=None):
    limits = limits or SearchLimits()
    started = perf_counter()
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2,3):
        raise ValueError('uint8 grayscale or BGR image required')
    height, width = image.shape[:2]
    if min(height,width)<16 or height*width>24_000_000 or max(height,width)>12000:
        raise ValueError('image dimensions outside supported limits')
    scale = min(1., limits.max_side/max(height,width))
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    gray = cv2.resize(gray,(max(1,round(width*scale)),max(1,round(height*scale))),interpolation=cv2.INTER_AREA)
    sh, sw = gray.shape
    # Divide by a local background to retain faint ink under smooth shadows.
    background = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((31,31),np.uint8))
    flat = cv2.divide(gray,np.maximum(background,1),scale=255)
    ink = cv2.adaptiveThreshold(flat,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,12)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink,8)
    components = [s for s in stats[1:] if s[4]>=3]
    reasons = []
    if len(components)>limits.max_components:
        reasons.append('component_limit')
    # Largest components first when noise exhausts the cap; never silently claim full search.
    selected = sorted(range(1,count),key=lambda i:(-int(stats[i,4]),i))
    selected = [i for i in selected if stats[i,4]>=3][:limits.max_components]
    mask = np.isin(labels,selected).astype(np.uint8)*255
    median_height = float(np.median([stats[i,3] for i in selected])) if selected else 8.
    unit = max(6.,min(median_height,sh*.08))
    proposals = []
    # Fine and coarse grouping joins separated letters, strokes and nearby dots.
    # Individual ink components remain available for already connected signatures.
    groups = [mask]
    for horizontal, vertical in [(1.0,.35),(2.5,.7),(4.,1.2)]:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                    (max(3,round(unit*horizontal)),max(3,round(unit*vertical))))
        groups.append(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel))
    for level, grouped in enumerate(groups):
        _, group_labels, regions, _ = cv2.connectedComponentsWithStats(grouped,8)
        for label, (x,y,w,h,area) in enumerate(regions[1:],1):
            x,y,w,h = map(int,(x,y,w,h))
            if w<10 or h<5 or area<18 or w*h>sw*sh*.85:
                continue
            if not .15 <= w/h <= 25:
                continue
            ys,xs = np.nonzero((mask[y:y+h,x:x+w]>0) & (group_labels[y:y+h,x:x+w]==label))
            if not len(xs):
                continue
            x,y,w,h = x+int(xs.min()),y+int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)
            padding = max(3,round(unit*.35))
            left,top = max(0,x-padding), max(0,y-padding)
            right,bottom = min(sw,x+w+padding),min(sh,y+h+padding)
            # Use actual resize factors (rounding included), and exclusive right/bottom edges.
            ox,oy = math.floor(left*width/sw),math.floor(top*height/sh)
            ex,ey = min(width,math.ceil(right*width/sw)),min(height,math.ceil(bottom*height/sh))
            if ex-ox<16 or ey-oy<16:
                continue
            box = [ox,oy,ex-ox,ey-oy]
            proposals.append(dict(bbox=box,level=level,ink_area=int(area)))
    # Merge near-identical proposals, retaining different grouping sizes for matching.
    proposals.sort(key=lambda p:(-p['level'],-p['ink_area'],p['bbox']))
    indices = cv2.dnn.NMSBoxes([p['bbox'] for p in proposals],
                [1./(i+1) for i in range(len(proposals))],0.,.9) if proposals else []
    unique = [proposals[int(i)] for i in np.asarray(indices).reshape(-1)]
    total = len(unique)
    if total>limits.max_candidates:
        reasons.append('candidate_limit')
    candidates = [dict(id=i,**p) for i,p in enumerate(unique[:limits.max_candidates])]
    return dict(candidates=candidates,generated_count=total,component_count=len(components),
                omitted_count=max(0,total-len(candidates)),complete=not reasons,reasons=reasons,
                resized_size=[sw,sh],generation_ms=(perf_counter()-started)*1000)

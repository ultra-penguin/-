"""Replaceable CPU embedding adapters. ML dependencies load only on selection."""
from dataclasses import dataclass
from typing import Protocol
from pathlib import Path
import hashlib
import cv2
import numpy as np


@dataclass
class Features:
    vector: np.ndarray
    mask: np.ndarray | None = None
    distance_map: np.ndarray | None = None


class ModelAdapter(Protocol):
    identity: str
    model_bytes: int
    def encode(self, canvas: np.ndarray) -> Features: ...
    def compare(self, a: Features, b: Features) -> tuple[float, dict]: ...


def unit(x):
    x = np.asarray(x, dtype=np.float32).ravel()
    return x / max(float(np.linalg.norm(x)), 1e-12)


class CosineAdapter:
    def compare(self, a, b):
        cosine = float(np.clip(a.vector @ b.vector, -1, 1))
        return (cosine+1)/2, dict(cosine=cosine, cosine_distance=1-cosine)


class ClassicalAdapter:
    identity = 'hog-chamfer-v1'
    model_bytes = 0

    def __init__(self):
        self.hog = cv2.HOGDescriptor((256,128), (32,32), (16,16), (16,16), 9)

    def encode(self, canvas):
        image = cv2.resize(canvas, (256,128))
        mask = image < 180
        dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
        return Features(unit(self.hog.compute(image)), mask, dt)

    def compare(self, a, b):
        hog = float(np.clip(a.vector @ b.vector, 0, 1))
        # Small translation/rotation search; use both directed distances to penalize missing strokes.
        best = float('inf')
        for angle in (-5, 0, 5):
            for dx, dy in ((0,0), (-4,0), (4,0), (0,-4), (0,4)):
                transform = cv2.getRotationMatrix2D((127.5,63.5), angle, 1)
                transform[:,2] += [dx,dy]
                mask = cv2.warpAffine(b.mask.astype(np.uint8), transform, (256,128), flags=cv2.INTER_NEAREST).astype(bool)
                if not mask.any() or not a.mask.any():
                    continue
                dt = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
                distance = (float(a.distance_map[mask].mean()) + float(dt[a.mask].mean())) / 2
                best = min(best, distance)
        chamfer = float(np.exp(-best/8))
        return .55*hog+.45*chamfer, dict(hog_cosine=hog, symmetric_chamfer_pixels=best, chamfer_similarity=chamfer)


class SigNetAdapter(CosineAdapter):
    def __init__(self, settings):
        import torch
        from .signet_model import SigNet
        path = Path(settings['weights'])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != settings['sha256']:
            raise ValueError('SigNet weight checksum mismatch; run provisioning')
        self.identity = 'signet-gpds:' + digest
        self.model = SigNet().cpu().eval()
        from safetensors.torch import load_file
        self.model.load_state_dict(load_file(str(path), device='cpu'))
        self.model_bytes = sum(p.numel()*p.element_size() for p in self.model.parameters())

    def encode(self, canvas):
        import torch
        # GPDS model convention: white background -> 0, dark ink -> 1, center 150x220 crop.
        pixels = (255-canvas[10:160,11:231]).astype(np.float32)/255
        with torch.inference_mode():
            vector = self.model(torch.from_numpy(pixels)[None,None]).numpy()
        return Features(unit(vector))


class DinoAdapter(CosineAdapter):
    def __init__(self, settings):
        from transformers import Dinov2Model
        path = Path(settings['directory'])
        digest = hashlib.sha256((path/'model.safetensors').read_bytes()).hexdigest()
        if digest != settings['sha256']:
            raise ValueError('DINOv2 weight checksum mismatch; run provisioning')
        self.identity = 'dinov2-small:' + digest
        self.model = Dinov2Model.from_pretrained(str(path), local_files_only=True).cpu().eval()
        self.model_bytes = sum(p.numel()*p.element_size() for p in self.model.parameters())

    def encode(self, canvas):
        import torch
        # Letterbox into a square, without center cropping away strokes.
        square = np.full((242,242), 255, np.uint8)
        square[36:206] = canvas
        image = cv2.resize(square, (224,224)).astype(np.float32)/255
        pixels = np.repeat(image[None], 3, axis=0)
        pixels = (pixels-np.array([.485,.456,.406])[:,None,None])/np.array([.229,.224,.225])[:,None,None]
        with torch.inference_mode():
            vector = self.model(pixel_values=torch.from_numpy(pixels.astype(np.float32))[None]).last_hidden_state[:,0].numpy()
        return Features(unit(vector))


class MetricAdapter(CosineAdapter):
    def __init__(self, settings):
        from .metric_model import MetricEncoder
        from safetensors.torch import load_file
        path = Path(settings['weights'])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != settings['sha256']:
            raise ValueError('Metric weight checksum mismatch')
        self.identity = 'metric-cnn-v1:' + digest
        self.model = MetricEncoder().cpu().eval()
        self.model.load_state_dict(load_file(str(path), device='cpu'))
        self.model_bytes = sum(p.numel()*p.element_size() for p in self.model.parameters())

    def encode(self, canvas):
        return self.encode_batch([canvas])[0]

    def encode_batch(self, canvases):
        import torch
        from .metric_model import pixels
        if not canvases:
            return []
        with torch.inference_mode():
            vectors = self.model(torch.from_numpy(np.stack([pixels(c) for c in canvases]))).numpy()
        return [Features(unit(v)) for v in vectors]


def create_adapter(name, config):
    if name == 'classical':
        return ClassicalAdapter()
    if name == 'enhanced':
        import torch
        from .data_enhanced import DataEnhancedAdapter
        torch.set_num_threads(config['cpu_threads'])
        return DataEnhancedAdapter(config['models'][name], config['models']['dinov2'])
    if name in ('signet', 'dinov2', 'metric'):
        import torch
        torch.set_num_threads(config['cpu_threads'])
        return {'signet': SigNetAdapter, 'dinov2': DinoAdapter, 'metric': MetricAdapter}[name](config['models'][name])
    raise ValueError('unknown similarity model')

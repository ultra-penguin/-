"""M04-C-R1 architecture, unchanged; optional M04-E weak-writer research adapter."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .adapters import CosineAdapter, Features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixels(canvas):
    square = np.full((242, 242), 255, np.uint8)
    square[36:206] = canvas
    image = cv2.resize(square, (224, 224)).astype(np.float32) / 255
    rgb = np.repeat(image[None], 3, axis=0)
    return ((rgb - np.array([.485, .456, .406], dtype=np.float32)[:, None, None]) /
            np.array([.229, .224, .225], dtype=np.float32)[:, None, None])


def descriptor(hidden):
    grid = hidden[:, 1:].transpose(1, 2).reshape(-1, 384, 16, 16)
    spatial = F.adaptive_avg_pool2d(grid, (2, 4)).flatten(1)
    return torch.cat((hidden[:, 0], spatial), dim=1)


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(3456), nn.Linear(3456, 256),
                                    nn.GELU(), nn.Linear(256, 128))

    def forward(self, x):
        return F.normalize(self.layers(x), dim=1)


def load_encoder(settings, device):
    from transformers import Dinov2Model
    path = Path(settings['directory'])
    if sha(path / 'model.safetensors') != settings['sha256']:
        raise ValueError('DINOv2 checksum mismatch')
    model = Dinov2Model.from_pretrained(str(path), local_files_only=True).eval().to(device)
    model.requires_grad_(False)
    return model


def encode(encoder, canvases, device, batch_size=16):
    if not canvases:
        return torch.empty((0, 3456))
    output = []
    with torch.no_grad():
        for offset in range(0, len(canvases), batch_size):
            batch = torch.from_numpy(np.stack([pixels(c) for c in canvases[offset:offset + batch_size]])).to(device)
            output.append(descriptor(encoder(pixel_values=batch).last_hidden_state).cpu())
    return torch.cat(output)



class DataEnhancedAdapter(CosineAdapter):
    score_semantics = 'weak writer-trained similarity; not reviewed visual shape match or identity/authenticity probability'

    def __init__(self, settings, encoder_settings):
        from safetensors.torch import load_file
        path = Path(settings['weights'])
        digest = sha(path)
        if digest != settings['sha256']:
            raise ValueError('M04-E projection checksum mismatch')
        self.device = 'cpu'
        self.head = Projection().eval()
        self.head.load_state_dict(load_file(str(path), device='cpu'))
        self.head.requires_grad_(False)
        self.encoder = load_encoder(encoder_settings, self.device)
        self.identity = 'dinov2-weak-writer-m04-e:' + encoder_settings['sha256'] + ':' + digest
        self.model_bytes = sum(p.numel()*p.element_size() for m in (self.encoder, self.head) for p in m.parameters())

    def encode(self, canvas):
        return self.encode_batch([canvas])[0]

    def encode_batch(self, canvases):
        with torch.inference_mode():
            embeddings = self.head(encode(self.encoder, canvases, self.device)).numpy()
        return [Features(v) for v in embeddings]

import numpy as np
from .sift import SIFTBackend


class LightGlueBackend(SIFTBackend):
    name = "sift-lightglue"

    def __init__(self, config):
        super().__init__(config)
        try:
            import torch
            from lightglue import LightGlue
        except ImportError as exc:
            raise RuntimeError("LightGlue dependencies missing; install .[lightglue]") from exc
        self.torch = torch
        torch.set_num_threads(config.cpu_threads)
        # Official pretrained SIFT matcher; no training or signature data upload.
        self.model = LightGlue(features="sift", flash=False, mp=False,
                               filter_threshold=config.lightglue_filter_threshold).eval().cpu()

    def match(self, reference, target):
        if len(reference.points) < 2 or len(target.points) < 2:
            return np.empty((0, 2), np.int32)
        torch = self.torch

        def pack(f):
            return {k: torch.from_numpy(v.copy()).unsqueeze(0) for k, v in {
                "keypoints": f.points, "descriptors": f.descriptors,
                "scales": f.scales, "oris": f.orientations,
                "image_size": np.asarray(f.size, np.float32),
            }.items()}

        with torch.inference_mode():
            output = self.model({"image0": pack(reference), "image1": pack(target)})
        return output["matches"][0].cpu().numpy().astype(np.int32).reshape(-1, 2)


def create_backend(name, config):
    if name == "sift":
        return SIFTBackend(config)
    if name == "sift-lightglue":
        return LightGlueBackend(config)
    raise ValueError(f"unknown backend: {name}")

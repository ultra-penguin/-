import cv2
import numpy as np
from .base import Features


class SIFTBackend:
    name = "sift"

    def __init__(self, config):
        self.config = config
        self.extractor = cv2.SIFT_create(
            nfeatures=config.max_keypoints,
            contrastThreshold=config.sift_contrast_threshold,
            edgeThreshold=10, nOctaveLayers=4,
        )

    def extract(self, gray):
        keypoints, descriptors = self.extractor.detectAndCompute(gray, None)
        if descriptors is None:
            descriptors = np.empty((0, 128), np.float32)
        # RootSIFT is shared by both matchers, as required by official SIFT LightGlue.
        descriptors = descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1e-6)
        descriptors = np.sqrt(np.maximum(descriptors, 1e-6))
        descriptors /= np.maximum(np.linalg.norm(descriptors, axis=1, keepdims=True), 1e-6)
        return Features(
            np.array([k.pt for k in keypoints], np.float32).reshape(-1, 2),
            descriptors.astype(np.float32),
            np.array([k.size for k in keypoints], np.float32),
            np.deg2rad(np.array([k.angle for k in keypoints], np.float32)),
            gray.shape[::-1],
        )

    def match(self, reference, target):
        if len(reference.points) < 2 or len(target.points) < 2:
            return np.empty((0, 2), np.int32)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        forward = matcher.knnMatch(reference.descriptors, target.descriptors, k=2)
        reverse = matcher.match(target.descriptors, reference.descriptors)
        reverse_best = {m.queryIdx: m.trainIdx for m in reverse}
        pairs = [(a.queryIdx, a.trainIdx) for a, b in forward
                 if a.distance < self.config.ratio_threshold * b.distance
                 and reverse_best.get(a.trainIdx) == a.queryIdx]
        return np.asarray(pairs, np.int32).reshape(-1, 2)

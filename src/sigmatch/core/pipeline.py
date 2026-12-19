from dataclasses import dataclass
from time import perf_counter
import cv2
import numpy as np
from sigmatch.backends.base import Features
from sigmatch.backends.lightglue import create_backend
from sigmatch.core.config import Config
from sigmatch.core.image import prepare
from sigmatch.verification.policy import verify
from sigmatch.verification.strokes import normalized_mask


@dataclass
class RegisteredReference:
    gray: np.ndarray
    transform: np.ndarray
    features: Features
    original_size: tuple[int, int]
    owner: object
    preparation_ms: float


class Matcher:
    """One reusable backend and explicit in-memory reference feature registration.

    An instance is sequential: OpenCV RNG is reset per inference. Do not share
    it between concurrent threads. Coordinates refer to decoded image pixels.
    """

    def __init__(self, backend="sift", config=None):
        self.config = config or Config()
        cv2.setNumThreads(self.config.cpu_threads)
        start = perf_counter()
        self.backend = create_backend(backend, self.config)
        self.initialization_ms = (perf_counter() - start) * 1000

    def register(self, image):
        start = perf_counter()
        original_size = image.shape[1::-1]
        # Trim only dominant empty margins, before resizing, retaining every ink component.
        raw, _ = prepare(image, max(image.shape[:2]))
        ys, xs = np.where(normalized_mask(raw))
        offset = np.eye(3)
        if len(xs) >= 30:
            x0, y0 = max(0, int(xs.min())-8), max(0, int(ys.min())-8)
            x1, y1 = min(raw.shape[1], int(xs.max())+9), min(raw.shape[0], int(ys.max())+9)
            if (x1-x0)*(y1-y0) < raw.size * .5:
                image = image[y0:y1, x0:x1]
                offset[:2, 2] = [-x0, -y0]
        gray, transform = prepare(image, self.config.max_image_side)
        transform = transform @ offset
        features = self.backend.extract(gray)
        return RegisteredReference(gray, transform, features, original_size, self,
                                   (perf_counter() - start) * 1000)

    def match(self, reference, image):
        start = perf_counter()
        result = self._match_once(reference, image)
        attempts = [dict(rotation=0, decision=result['decision'], reasons=result['rejection_reasons'])]
        selected = 0
        if not result['matched'] and result['metrics']['matches'] >= 4:
            h, w = reference.gray.shape
            rotations = [np.array([[0,1,0],[-1,0,w-1],[0,0,1.]]),
                         np.array([[-1,0,w-1],[0,-1,h-1],[0,0,1.]]),
                         np.array([[0,-1,h-1],[1,0,0],[0,0,1.]])]
            for k, rotation in enumerate(rotations, 1):
                gray = np.ascontiguousarray(np.rot90(reference.gray, k))
                variant = RegisteredReference(gray, rotation @ reference.transform,
                    self.backend.extract(gray), reference.original_size, self, reference.preparation_ms)
                candidate = self._match_once(variant, image)
                attempts.append(dict(rotation=k*90, decision=candidate['decision'], reasons=candidate['rejection_reasons']))
                if candidate['matched']:
                    result, selected = candidate, k*90
                    break
        result['reference_rotation_degrees'] = selected
        result['rotation_attempts'] = attempts
        result['timings_ms']['total'] = (perf_counter()-start)*1000
        return result

    def _match_once(self, reference, image):
        if reference.owner is not self:
            raise ValueError("reference belongs to a different Matcher instance")
        start = perf_counter()
        timings = {}
        gray, transform = prepare(image, self.config.max_image_side)
        features = self.backend.extract(gray)
        timings["target_preparation"] = (perf_counter() - start) * 1000
        step = perf_counter()
        pairs = self.backend.match(reference.features, features)
        timings["descriptor_matching"] = (perf_counter() - step) * 1000
        result = dict(schema_version=2, decision="UNCERTAIN", backend=self.backend.name, matched=False,
                      polygon=None, bbox_xyxy=None, candidate_polygon=None, homography=None,
                      metrics=dict(reference_keypoints=len(reference.features.points),
                                   target_keypoints=len(features.points), matches=len(pairs)),
                      rejection_reasons=[], timings_ms=timings,
                      score_semantics="stroke_f1 is an uncalibrated structural similarity, not a probability")
        step = perf_counter()
        if len(pairs) < 4:
            result["rejection_reasons"].append("insufficient_matches")
        else:
            source = reference.features.points[pairs[:, 0]]
            destination = features.points[pairs[:, 1]]
            cv2.setRNGSeed(self.config.seed)
            H, mask = cv2.findHomography(source, destination, cv2.RANSAC,
                                         self.config.ransac_threshold_px,
                                         maxIters=self.config.ransac_max_iters, confidence=0.995)
            if H is None or mask is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
                result["rejection_reasons"].append("homography_failed")
            else:
                quad, metrics, reasons = verify(reference.gray, gray, H, source, destination,
                                                mask.ravel().astype(bool), self.config.verification)
                result["metrics"].update(metrics)
                result["rejection_reasons"].extend(reasons)
                original_H = np.linalg.inv(transform) @ H @ reference.transform
                original_H /= original_H[2, 2] if abs(original_H[2, 2]) > 1e-12 else np.linalg.norm(original_H)
                result["homography"] = original_H.tolist()
                if quad is not None and np.isfinite(quad).all():
                    original_quad = cv2.perspectiveTransform(quad[None], np.linalg.inv(transform))[0]
                    result["candidate_polygon"] = original_quad.tolist()
                    if not reasons:
                        result["matched"] = True
                        result["polygon"] = original_quad.tolist()
                        result["bbox_xyxy"] = [*original_quad.min(0).tolist(), *original_quad.max(0).tolist()]
        reasons = result["rejection_reasons"]
        structural = {"stroke_precision_too_low", "stroke_recall_too_low", "stroke_f1_too_low",
                      "exact_precision_too_low", "exact_recall_too_low", "local_stroke_mismatch", "chamfer_too_high"}
        evidence_failures = set(reasons) - structural
        result["decision"] = ("MATCH" if result["matched"] else
                              "NO_MATCH" if set(reasons) & structural and not evidence_failures else "UNCERTAIN")
        result["decision_reasons"] = reasons or ["geometry_and_full_stroke_agreement"]
        timings["geometry_and_verification"] = (perf_counter() - step) * 1000
        timings["total"] = (perf_counter() - start) * 1000
        timings["reference_preparation"] = reference.preparation_ms
        timings["backend_initialization"] = self.initialization_ms
        return result

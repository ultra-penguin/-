from dataclasses import replace
from unittest.mock import patch
import cv2
import numpy as np
import pytest
from sigmatch.core.config import Config, VerificationConfig
from sigmatch.core.pipeline import Matcher
from sigmatch.evaluation.dataset import signature, place
from sigmatch.evaluation.metrics import polygon_iou, summarize
from sigmatch.verification.policy import geometry, stroke_similarity


def test_identity_and_cached_reference():
    image = signature(77)
    matcher = Matcher()
    with patch.object(matcher.backend, "extract", wraps=matcher.backend.extract) as extract:
        reference = matcher.register(image)
        first = matcher.match(reference, image)
        second = matcher.match(reference, image)
    assert extract.call_count == 3  # once for registration, once per target
    assert first["matched"] and second["matched"]
    assert polygon_iou(first["polygon"], [[0, 0], [479, 0], [479, 199], [0, 199]]) > 0.99
    assert first["metrics"]["stroke_f1"] > 0.99
    assert first["bbox_xyxy"] == pytest.approx([0, 0, 479, 199], abs=0.1)


def test_original_coordinates_after_downsampling():
    reference_image = signature(91)
    target = np.full((1200, 1800), 255, np.uint8)
    target[650:850, 730:1210] = reference_image
    matcher = Matcher(config=Config(max_image_side=1000))
    result = matcher.match(matcher.register(reference_image), target)
    assert result["matched"], result["rejection_reasons"]
    assert result["bbox_xyxy"] == pytest.approx([730, 650, 1209, 849], abs=5)


@pytest.mark.parametrize("kind", ["rotation", "perspective"])
def test_transformed_localization(kind):
    reference_image = signature(222)
    target, expected = place(reference_image, kind)
    matcher = Matcher()
    result = matcher.match(matcher.register(reference_image), target)
    assert result["matched"], result["rejection_reasons"]
    assert polygon_iou(result["polygon"], expected) > 0.95


def test_blank_and_partial_are_rejected():
    image = signature(10)
    matcher = Matcher()
    reference = matcher.register(image)
    blank = matcher.match(reference, np.full((760, 1000), 255, np.uint8))
    partial = image.copy()
    partial[:, 210:] = 255
    target, _ = place(partial, "partial")
    result = matcher.match(reference, target)
    assert not blank["matched"] and "insufficient_matches" in blank["rejection_reasons"]
    assert not result["matched"]
    assert result["polygon"] is None and result["bbox_xyxy"] is None
    assert "stroke_recall_too_low" in result["rejection_reasons"]


def test_stroke_policy_rejects_different_ink_despite_perfect_geometry():
    a = np.full((200, 480), 255, np.uint8)
    b = a.copy()
    cv2.line(a, (20, 50), (450, 50), 0, 3)
    cv2.line(b, (20, 150), (450, 150), 0, 3)
    _, reasons = stroke_similarity(a, b, np.eye(3), VerificationConfig())
    assert reasons


def test_polygon_iou_coincident_boundaries_is_stable():
    a = np.float64([[0, 0], [479, 0], [479, 199], [0, 199]])
    b = a + [-1e-12, 1e-12]
    assert polygon_iou(a, b) == pytest.approx(1.0)


@pytest.mark.parametrize("H,reason", [
    (np.diag([-1., 1., 1.]), "nonconvex_or_reflected_projection"),
    (np.array([[1., 0, 0], [0, 1, 0], [0.01, 0, -1]]), "invalid_projection"),
    (np.array([[1., 0, 900], [0, 1, 700], [0, 0, 1]]), "projection_outside_image"),
])
def test_invalid_geometry(H, reason):
    _, _, reasons = geometry(H, (200, 480), (760, 1000), VerificationConfig())
    assert reason in reasons


def test_metrics_include_rejected_and_mislocalized_positives():
    def row(positive, matched, iou):
        return dict(positive=positive, iou=iou, result=dict(matched=matched, timings_ms={"total": 5.0}))
    summary = summarize([row(True, True, 1), row(True, True, 0.1),
                         row(True, False, 0), row(False, True, 0), row(False, False, 0)])
    assert (summary["tp"], summary["fp"], summary["fn"], summary["tn"]) == (2, 1, 1, 1)
    assert summary["mean_iou_all_positives"] == pytest.approx(1.1 / 3)
    assert summary["localization"]["tp"] == 1
    assert summary["localization"]["fp"] == 2
    assert summary["localization"]["fn"] == 2


def test_registration_cannot_be_reused_with_another_matcher():
    image = signature(1)
    with pytest.raises(ValueError, match="different Matcher"):
        Matcher().match(Matcher().register(image), image)


def test_config_validation():
    with pytest.raises(ValueError):
        Config(ratio_threshold=1.5)
    with pytest.raises(ValueError):
        Config(verification=replace(VerificationConfig(), min_inliers=3))


def test_deterministic_synthetic_reference():
    assert np.array_equal(signature(321), signature(321))
    assert not np.array_equal(signature(321), signature(322))


def test_three_way_decision_and_local_edit():
    image = signature(4101)
    matcher = Matcher()
    ref = matcher.register(image)
    assert matcher.match(ref, image)['decision'] == 'MATCH'
    assert matcher.match(ref, np.full_like(image,255))['decision'] == 'UNCERTAIN'
    edited = image.copy()
    cv2.line(edited,(250,30),(300,160),25,3)
    result = matcher.match(ref,edited)
    assert result['decision'] == 'NO_MATCH'
    assert not result['matched'] and result['decision_reasons']


def test_quality_failure_cannot_match():
    image = signature(4101)
    matcher = Matcher(config=Config(verification=replace(VerificationConfig(),min_ink_contrast=256)))
    result = matcher.match(matcher.register(image), image)
    assert result['decision'] == 'UNCERTAIN' and not result['matched']


def test_printing_cleanup_retains_dark_added_stroke():
    from sigmatch.verification.strokes import compare
    image = signature(4101)
    document, _ = place(image,'document')
    H = cv2.getPerspectiveTransform(np.float32([[0,0],[479,0],[479,199],[0,199]]),
                                   np.float32([[260,400],[739,400],[739,599],[260,599]]))
    metrics,reasons,_ = compare(image,document,H,VerificationConfig())
    assert not reasons
    assert metrics['background_ink_pixels_removed'] > 0
    edited=image.copy()
    cv2.line(edited,(30,40),(450,40),25,2)
    _,reasons,_ = compare(image,edited,np.eye(3),VerificationConfig())
    assert reasons


def test_blur_recovery_does_not_fabricate_missing_ink():
    from sigmatch.verification.strokes import compare
    image=signature(20261218)
    blurred=cv2.GaussianBlur(image,(7,7),1.4)
    metrics,_,_=compare(image,blurred,np.eye(3),VerificationConfig())
    partial=blurred.copy(); partial[:,210:]=255
    _,reasons,_=compare(image,partial,np.eye(3),VerificationConfig())
    assert metrics['exact_recall'] > .9
    assert 'stroke_recall_too_low' in reasons

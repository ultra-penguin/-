"""M03-A tooling tests use invented pixels only; these are not real captures."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sigmatch.evaluation.dataset import signature
from sigmatch.evaluation.real_world import benchmark, check_lock, digest, main, summary, validate, write_json


@pytest.fixture
def manifest(tmp_path):
    image = signature(39017)
    cv2.imwrite(str(tmp_path / "reference.png"), image)
    canvas = np.full((500, 800), 255, np.uint8)
    canvas[150:350, 100:580] = image
    cv2.imwrite(str(tmp_path / "photo.png"), canvas)
    cv2.imwrite(str(tmp_path / "blank.png"), np.full_like(canvas, 255))
    ref = dict(id="r1", image="reference.png", identity_group="design1", split="final", used_for_tuning=False)
    case = dict(id="p1", reference_id="r1", image="photo.png", source="synthetic",
                conditions=["frontal", "printed_background"], positive=True,
                expected_decision="MATCH", content_kind="exact_reproduction",
                polygons=[[[100, 150], [579, 150], [579, 349], [100, 349]]])
    negative = dict(case, id="n1", image="blank.png", positive=False, expected_decision="NO_MATCH", content_kind="absent", polygons=[])
    data = dict(schema_version="m03-a/1", dataset_id="test-pixels-only", status="ready", references=[ref], cases=[case, negative],
                files_sha256={n: digest(tmp_path / n) for n in ("reference.png", "photo.png", "blank.png")})
    path = tmp_path / "manifest.json"
    write_json(path, data)
    return path, data


def test_frozen_pipeline():
    lock, config = check_lock()
    assert lock["baseline_commit"].startswith("cf6b47b")
    assert config.cpu_threads == 1


def test_drift_blocks_inference(monkeypatch, tmp_path):
    import sigmatch.evaluation.real_world as module
    lock = json.loads(module.LOCK.read_text())
    lock["files_sha256"]["configs/sift.json"] = "0" * 64
    fake = tmp_path / "lock.json"
    write_json(fake, lock)
    monkeypatch.setattr(module, "LOCK", fake)
    with pytest.raises(ValueError, match="고정 파일 변경"):
        check_lock()


@pytest.mark.parametrize("corruption", ["coordinate", "nonconvex", "nan", "negative_polygon", "redrawn", "expected", "duplicate_id", "duplicate_image", "reference", "tuning", "condition", "capture", "unsafe_id", "checksum", "missing", "decode"])
def test_bad_input_is_rejected(manifest, corruption):
    path, data = manifest
    c = data["cases"][0]
    if corruption == "coordinate":
        c["polygons"][0][0] = [800, 500]
    elif corruption == "nonconvex":
        c["polygons"][0] = [[100, 100], [500, 350], [500, 100], [100, 350]]
    elif corruption == "nan":
        # Intentionally invalid JSON number accepted by json.loads, rejected by validator.
        path.write_text(path.read_text().replace('100,', 'NaN,', 1))
        with pytest.raises(ValueError):
            validate(path)
        return
    elif corruption == "negative_polygon":
        data["cases"][1]["polygons"] = c["polygons"]
    elif corruption == "redrawn":
        c["content_kind"] = "same_writer_redrawn"
    elif corruption == "expected":
        c["expected_decision"] = "UNCERTAIN"
    elif corruption == "duplicate_id":
        data["cases"].append(dict(c))
    elif corruption == "duplicate_image":
        data["cases"].append(dict(c, id="duplicate"))
    elif corruption == "reference":
        c["reference_id"] = "unknown"
    elif corruption == "tuning":
        data["references"][0]["used_for_tuning"] = True
    elif corruption == "condition":
        c["conditions"] = ["unlisted"]
    elif corruption == "capture":
        c["source"] = "real_capture"
    elif corruption == "unsafe_id":
        c["id"] = "../escape"
    elif corruption == "checksum":
        data["files_sha256"]["photo.png"] = "0" * 64
    elif corruption == "missing":
        c["image"] = "missing.jpg"
    elif corruption == "decode":
        (path.parent / "photo.png").write_text("not an image")
    write_json(path, data)
    with pytest.raises(ValueError):
        validate(path)


def test_reference_group_cannot_cross_splits(manifest):
    path, data = manifest
    data["references"].append(dict(data["references"][0], id="r2", split="tuning"))
    write_json(path, data)
    with pytest.raises(ValueError, match="split"):
        validate(path)


def test_final_rejects_historical_reference_even_if_renamed(manifest):
    path, data = manifest
    previous = path.parent / "previous.json"
    data["references"][0]["split"] = "tuning"
    write_json(previous, data)
    data["references"][0].update(id="renamed", identity_group="renamed", split="final")
    for c in data["cases"]:
        c["reference_id"] = "renamed"
    write_json(path, data)
    with pytest.raises(ValueError, match="재사용"):
        validate(path, against=[previous])


def test_final_rejects_baseline_images():
    path = Path("datasets/m03_a/synthetic_smoke.manifest.json")
    data = json.loads(path.read_text())
    # Same parent preserves the input image resolution; no files are written.
    from unittest.mock import patch
    original = Path.read_text
    for ref in data["references"]:
        ref["split"] = "final"
    def read(p, *args, **kwargs):
        return json.dumps(data) if p == path.resolve() else original(p, *args, **kwargs)
    with patch.object(Path, "read_text", read), pytest.raises(ValueError, match="기존"):
        validate(path)


def test_multiple_identical_instances_are_supported(manifest):
    path, data = manifest
    data["cases"][0]["polygons"].append([[10, 10], [50, 10], [50, 50], [10, 50]])
    data["cases"][0]["content_kind"] = "mixed"
    write_json(path, data)
    assert len(validate(path)[0]["cases"][0]["polygons"]) == 2


def test_cli_seals_then_detects_changed_bytes(manifest, monkeypatch):
    path, data = manifest
    data["files_sha256"] = {}
    write_json(path, data)
    monkeypatch.setattr("sys.argv", ["benchmark", "seal", "--manifest", str(path)])
    assert main() == 0
    assert validate(path)
    (path.parent / "photo.png").write_bytes((path.parent / "blank.png").read_bytes())
    monkeypatch.setattr("sys.argv", ["benchmark", "validate", "--manifest", str(path)])
    assert main() == 2


def test_empty_template_is_not_an_evaluation(tmp_path):
    path = Path("datasets/m03_a/real_capture.manifest.json")
    assert validate(path, allow_empty=True)[0]["status"] == "awaiting_inputs"
    with pytest.raises(ValueError, match="데이터"):
        benchmark(path, tmp_path / "results")
    assert not (tmp_path / "results").exists()


def test_uncertain_and_wrong_location_metrics():
    def row(positive, decision, iou=0):
        return dict(id=str((positive, decision)), positive=positive, iou=iou,
                    expected_decision="MATCH" if positive else "NO_MATCH",
                    result=dict(matched=decision == "MATCH", decision=decision, timings_ms={"total": 2}))
    metrics = summary([row(True, "MATCH", .1), row(True, "UNCERTAIN"), row(False, "MATCH"), row(False, "UNCERTAIN")])
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (1, 1, 1, 1)
    assert metrics["false_positive_rate"] == .5
    assert metrics["uncertain_rate"] == .5
    assert metrics["localization"]["tp"] == 0
    assert metrics["localization"]["fn"] == 2


def test_end_to_end_exports_and_source_separation(manifest, tmp_path):
    path, _ = manifest
    output = tmp_path / "results"
    report = benchmark(path, output)
    assert report["real_capture_count"] == 0
    assert report["by_source"]["real_capture"]["status"] == "not_evaluated"
    assert report["by_source"]["real_capture"]["summary"] is None
    stats = report["by_source"]["synthetic"]["summary"]
    assert stats["tp"] == 1 and stats["fp"] == 0
    assert report["rows"][0]["iou"] > .99
    assert report["rows"][1]["failures"] == ["uncertain"]
    for name in ("results.json", "samples.csv", "manifest.snapshot.json", "failures.md", "visualizations/p1.png", "visualizations/n1.png"):
        assert (output / name).is_file()
    with pytest.raises(ValueError, match="이미 존재"):
        benchmark(path, output)


def test_real_capture_requires_traceable_metadata(manifest):
    path, data = manifest
    # Test pixels remain invented; this tests declarations, not real-data provenance.
    case = data["cases"][0]
    case["source"] = "real_capture"
    case["capture"] = dict(session_id="s1", device="test-declaration-only", captured_at="2026-12-18T14:00:00+09:00", provenance="invented pixels for unit validation only")
    write_json(path, data)
    assert validate(path)
    case["capture"]["captured_at"] = "not a date"
    write_json(path, data)
    with pytest.raises(ValueError, match="ISO 8601"):
        validate(path)
    case["capture"]["captured_at"] = "2026-12-18T14:00:00"
    write_json(path, data)
    with pytest.raises(ValueError, match="시간대"):
        validate(path)

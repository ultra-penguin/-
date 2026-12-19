"""Local-only M03-A dataset validation and frozen M02-R1 CPU benchmark."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys

import cv2
import numpy as np

from sigmatch.core.config import Config
from sigmatch.core.image import load_image, save_visualization
from sigmatch.core.pipeline import Matcher
from sigmatch.evaluation.metrics import polygon_iou, summarize

ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / "datasets/m03_c/pipeline_lock.json"
CONDITIONS = {"frontal", "tilted", "distant", "lighting_shadow", "printed_background",
              "low_resolution_blur", "multiple_signatures"}
KINDS = {"exact_reproduction", "absent", "similar_signature", "same_writer_redrawn", "mixed"}
SPLITS = {"development", "tuning", "final"}
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_path(root, name):
    require(isinstance(name, str) and name and not Path(name).is_absolute(), "이미지 경로는 Manifest 기준 상대 경로여야 합니다")
    path = (root / name).resolve()
    # Local private inputs may live outside the repository; URLs are never fetched.
    require("://" not in name, "원격 이미지 URL은 허용하지 않습니다")
    require(path.is_file(), f"로컬 이미지가 없습니다: {name}")
    return path


def check_lock():
    lock = json.loads(LOCK.read_text())
    for name, expected in lock["files_sha256"].items():
        require(digest(ROOT / name) == expected, f"M03-C 고정 파일 변경 감지: {name}")
    config = Config.load(ROOT / "configs/sift.json")
    require(config.to_dict() == lock["config"], "M02-R1 설정 변경 감지")
    return lock, config


def validate(path, *, sealed=True, allow_empty=False, against=()):
    """Validate all entries before inference. Splits belong to reference groups."""
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    require(isinstance(data, dict), "Manifest는 JSON 객체여야 합니다")
    require(data.get("schema_version") == "m03-a/1", "지원하지 않는 Manifest 버전")
    require(data.get("status") in {"awaiting_inputs", "ready"}, "status 값 오류")
    require(isinstance(data.get("dataset_id"), str) and ID.fullmatch(data["dataset_id"]), "dataset_id 오류")
    refs, cases = data.get("references"), data.get("cases")
    require(isinstance(refs, list) and isinstance(cases, list), "references/cases 배열이 필요합니다")
    require(bool(cases) or allow_empty, "평가할 데이터가 없습니다. 실제 촬영 입력을 확보하세요")
    require(not cases or data["status"] == "ready", "데이터 입력 후 status를 ready로 설정하세요")
    if not cases:
        require(not refs and data["status"] == "awaiting_inputs", "빈 Manifest는 awaiting_inputs 및 빈 references를 사용하세요")
    lock = json.loads(LOCK.read_text())
    ref_map, hashes, decoded, groups, file_splits = {}, {}, {}, {}, {}

    def inspect(name, split):
        p = local_path(path.parent, name)
        if name not in hashes:
            hashes[name] = digest(p)
            decoded[name] = load_image(p).shape
        sha = hashes[name]
        require(sha not in file_splits or file_splits[sha] == split, "같은 이미지가 서로 다른 split에 있습니다")
        file_splits[sha] = split
        if split == "final":
            require(sha not in lock["previous_data_sha256"], "기존 개발/평가 이미지는 최종 독립 평가에 재사용할 수 없습니다")
        return sha, decoded[name]

    for ref in refs:
        require(isinstance(ref, dict), "reference 객체 오류")
        rid = ref.get("id")
        require(isinstance(rid, str) and ID.fullmatch(rid) and rid not in ref_map, "reference id 중복/오류")
        split = ref.get("split")
        require(split in SPLITS, "reference split 오류")
        group = ref.get("identity_group")
        require(isinstance(group, str) and ID.fullmatch(group), "identity_group 오류")
        require(type(ref.get("used_for_tuning")) is bool, "used_for_tuning은 bool이어야 합니다")
        require(not (split == "final" and ref["used_for_tuning"]), "튜닝에 사용한 기준 서명은 final에 둘 수 없습니다")
        sha, _ = inspect(ref.get("image"), split)
        for key in ("id:" + rid, "group:" + group, "sha:" + sha):
            require(key not in groups or groups[key] == split, "기준 서명 그룹이 여러 split에 걸칩니다")
            groups[key] = split
        ref_map[rid] = ref
    seen, used, pairs, sources = set(), set(), set(), {}
    for case in cases:
        require(isinstance(case, dict), "case 객체 오류")
        cid = case.get("id")
        require(isinstance(cid, str) and ID.fullmatch(cid) and cid not in seen, "case id 중복/오류")
        seen.add(cid)
        rid = case.get("reference_id")
        require(rid in ref_map, f"알 수 없는 reference_id: {rid}")
        used.add(rid)
        ref = ref_map[rid]
        require(case.get("source") in {"real_capture", "synthetic"}, "source 오류")
        conditions = case.get("conditions")
        require(isinstance(conditions, list) and conditions and all(isinstance(c, str) and c in CONDITIONS for c in conditions)
                and len(conditions) == len(set(conditions)), "conditions는 중복 없는 촬영 조건 배열이어야 합니다")
        require(type(case.get("positive")) is bool, "positive는 bool이어야 합니다")
        require(case.get("expected_decision") == ("MATCH" if case["positive"] else "NO_MATCH"), "예상 판정과 positive 불일치")
        kind = case.get("content_kind")
        require(kind in KINDS, "content_kind 오류")
        require(not case["positive"] or kind in {"exact_reproduction", "mixed"}, "동일 도안 재현만 positive로 분류하세요")
        require(case["positive"] or kind != "exact_reproduction", "exact_reproduction은 positive여야 합니다")
        if case["source"] == "real_capture":
            capture = case.get("capture")
            require(isinstance(capture, dict) and all(isinstance(capture.get(k), str) and capture[k].strip()
                    for k in ("session_id", "device", "captured_at", "provenance")), "실제 촬영은 capture 출처/기기/날짜/세션 기록이 필요합니다")
            try:
                captured_at = datetime.fromisoformat(capture["captured_at"])
            except ValueError as exc:
                raise ValueError("captured_at은 ISO 8601 날짜/시간이어야 합니다") from exc
            require(captured_at.tzinfo is not None, "captured_at에 시간대를 포함하세요")
        sha, image = inspect(case.get("image"), ref["split"])
        require((rid, sha) not in pairs, "동일 기준/검사 이미지 중복 사례입니다")
        pairs.add((rid, sha))
        require(sha not in sources or sources[sha] == case["source"], "동일 이미지를 실제/합성 출처로 중복 분류할 수 없습니다")
        sources[sha] = case["source"]
        polygons = case.get("polygons")
        require(isinstance(polygons, list) and (bool(polygons) == case["positive"]), "양성에는 정답 사각형, 음성에는 빈 polygons가 필요합니다")
        for polygon in polygons:
            try:
                points = np.asarray(polygon, dtype=np.float64)
            except (ValueError, TypeError) as exc:
                raise ValueError("정답 사각형 좌표 오류") from exc
            require(points.shape == (4, 2) and np.isfinite(points).all(), "유한한 4×2 좌표가 필요합니다")
            require((points >= 0).all() and (points[:, 0] < image[1]).all()
                    and (points[:, 1] < image[0]).all(), "정답 좌표가 디코딩 이미지 범위를 벗어납니다")
            require(cv2.isContourConvex(points.astype(np.float32)) and abs(cv2.contourArea(points.astype(np.float32))) > 1,
                    "정답은 둘레 순서의 볼록 사각형이어야 합니다")
    require(used == set(ref_map), "검사 이미지와 연결되지 않은 기준 서명이 있습니다")
    if sealed:
        require(data.get("files_sha256") == hashes, "파일 해시가 없거나 변경되었습니다. seal을 실행하거나 원본을 확인하세요")
    # Historical manifests are mandatory inputs to independent final evaluation when present.
    for previous in against:
        old, _ = validate(previous, sealed=True, allow_empty=True)
        old_refs = old["references"]
        old_keys = {key for r in old_refs for key in ("id:" + r["id"], "group:" + r["identity_group"],
                    "sha:" + old["files_sha256"][r["image"]])}
        final_keys = {key for key, split in groups.items() if split == "final"}
        require(not old_keys.intersection(final_keys), "이전 Manifest 기준 서명이 최종 평가에 재사용되었습니다")
        old_hashes = set(old["files_sha256"].values())
        require(not any(sha in old_hashes for sha, split in file_splits.items() if split == "final"), "이전 이미지가 최종 평가에 재사용되었습니다")
    return data, hashes


def summary(rows):
    result = summarize(rows)
    result["false_positive_rate"] = result["hard_negative_false_positive_rate"]
    result["positive_count"] = sum(r["positive"] for r in rows)
    result["negative_count"] = len(rows) - result["positive_count"]
    result["decision_counts"] = dict(Counter(r["result"]["decision"] for r in rows))
    result["expected_decision_accuracy"] = sum(r["result"]["decision"] == r["expected_decision"] for r in rows) / len(rows) if rows else None
    return result


def benchmark(manifest, output, *, split="final", against=()):
    lock, config = check_lock()
    data, _ = validate(manifest, against=against)
    refs = {r["id"]: r for r in data["references"]}
    cases = [c for c in data["cases"] if refs[c["reference_id"]]["split"] == split]
    require(cases, f"{split} split에 평가할 데이터가 없습니다")
    # A new directory avoids stale visualizations or silent replacement of final results.
    output = Path(output)
    require(not output.exists(), "결과 경로가 이미 존재합니다. 새 실행 경로를 지정하세요")
    output.mkdir(parents=True)
    root = Path(manifest).resolve().parent
    matcher = Matcher("sift", config)
    registered = {rid: matcher.register(load_image(root / refs[rid]["image"])) for rid in sorted({c["reference_id"] for c in cases})}
    first = cases[0]
    matcher.match(registered[first["reference_id"]], load_image(root / first["image"]))
    rows = []
    for case in cases:
        image = load_image(root / case["image"])
        result = matcher.match(registered[case["reference_id"]], image)
        iou = max((polygon_iou(result["polygon"], p) for p in case["polygons"]), default=0.)
        failures = []
        if not case["positive"] and result["matched"]:
            failures.append("false_positive")
        if case["positive"] and not result["matched"]:
            failures.append("false_negative")
        if result["decision"] == "UNCERTAIN":
            failures.append("uncertain")
        if case["positive"] and result["matched"] and iou < .5:
            failures.append("mislocalized")
        row = dict(case, split=split, result=result, iou=iou, failures=failures,
                   visualization=f"visualizations/{case['id']}.png")
        rows.append(row)
        # GT blue, accepted green, rejected candidate red; no matcher changes.
        canvas = image.copy()
        for polygon in case["polygons"]:
            cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], True, (255, 100, 0), 3)
        save_visualization(canvas, result, output / row["visualization"])
    versions = {p: importlib.metadata.version(p) for p in ("numpy", "opencv-python")}
    report = dict(schema_version="m03-a-results/1", dataset_id=data["dataset_id"],
                  executed_at=datetime.now(timezone.utc).isoformat(), manifest_sha256=digest(manifest),
                  pipeline_lock_sha256=digest(LOCK), baseline_commit=lock["baseline_commit"],
                  pipeline_revision=lock.get("pipeline_revision", "m02-r1"),
                  evaluation_files_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                      (Path(__file__).resolve(), ROOT / "src/sigmatch/evaluation/metrics.py")},
                  backend="sift", model="OpenCV SIFT/RootSIFT + BFMatcher; no learned weights", split=split,
                  config=config.to_dict(), files_sha256=data["files_sha256"],
                  independence_history=[dict(manifest_sha256=digest(p), dataset_id=json.loads(Path(p).read_text())["dataset_id"]) for p in against],
                  independence_policy="Reference groups isolated; declared history and baseline hashes checked. Undeclared or transformed duplicates require curator review.",
                  environment=dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                                   processor=platform.processor(), versions=versions, cpu_threads=config.cpu_threads),
                  timing_policy="CPU single thread; one unmeasured warmup; one measured pass; cached references; total is wall-clock latency excluding I/O, visualization, initialization, registration",
                  initialization_ms=matcher.initialization_ms,
                  registration_ms={k: v.preparation_ms for k, v in registered.items()},
                  metric_policy="MATCH only accepted; UNCERTAIN positive counts FN, negative counts TN for binary metrics; negative UNCERTAIN remains in decision_counts. IoU uses best GT quad of identical copies; rejected polygon IoU=0. Localization threshold 0.5 (evaluation only).",
                  real_capture_count=sum(c["source"] == "real_capture" for c in cases),
                  synthetic_count=sum(c["source"] == "synthetic" for c in cases),
                  by_source={}, rows=rows)
    # Never pool real and synthetic performance.
    for source in ("real_capture", "synthetic"):
        subset = [r for r in rows if r["source"] == source]
        report["by_source"][source] = dict(status="executed" if subset else "not_evaluated", count=len(subset),
            summary=summary(subset) if subset else None,
            by_condition={c: summary([r for r in subset if c in r["conditions"]]) for c in sorted(CONDITIONS) if any(c in r["conditions"] for r in subset)},
            by_reference={rid: summary([r for r in subset if r["reference_id"] == rid]) for rid in sorted({r["reference_id"] for r in subset})},
            by_content_kind={k: summary([r for r in subset if r["content_kind"] == k]) for k in sorted({r["content_kind"] for r in subset})})
    write_json(output / "results.json", report)
    write_json(output / "manifest.snapshot.json", data)
    with (output / "samples.csv").open("w", newline="") as stream:
        fields = ["id", "reference_id", "source", "split", "conditions", "positive", "expected_decision", "decision", "iou", "cpu_ms", "failures", "reasons", "visualization"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(id=r["id"], reference_id=r["reference_id"], source=r["source"], split=split,
                conditions="|".join(r["conditions"]), positive=r["positive"], expected_decision=r["expected_decision"],
                decision=r["result"]["decision"], iou=r["iou"], cpu_ms=r["result"]["timings_ms"]["total"],
                failures="|".join(r["failures"]), reasons="|".join(r["result"]["rejection_reasons"]), visualization=r["visualization"]))
    links = [f"- [{r['id']}]({r['visualization']}): {', '.join(r['failures'])}; {', '.join(r['result']['rejection_reasons']) or 'geometry_and_full_stroke_agreement'}" for r in rows if r["failures"]]
    (output / "failures.md").write_text("# 실패·불확실 사례\n\n정답: 파랑 / 승인: 초록 / 거부 후보: 빨강. UNCERTAIN 음성도 별도 확인합니다.\n\n" + ("\n".join(links) or "해당 사례 없음") + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="M03-A 로컬 데이터셋 검증 및 고정 파이프라인 평가")
    parser.add_argument("command", choices=["validate", "seal", "run"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output")
    parser.add_argument("--split", choices=sorted(SPLITS), default="final")
    parser.add_argument("--against", action="append", default=[], help="기존 개발/튜닝/평가 Manifest; 반복 지정")
    parser.add_argument("--allow-empty", action="store_true", help="입력 대기 템플릿 검증에만 사용")
    args = parser.parse_args()
    try:
        if args.command == "run":
            require(args.output, "run에는 --output이 필요합니다")
            report = benchmark(args.manifest, args.output, split=args.split, against=args.against)
            print(json.dumps(dict(status="executed", real_capture_count=report["real_capture_count"], synthetic_count=report["synthetic_count"], output=args.output), ensure_ascii=False))
        else:
            data, hashes = validate(args.manifest, sealed=args.command != "seal", allow_empty=args.allow_empty, against=args.against)
            if args.command == "seal":
                data["files_sha256"] = hashes
                write_json(args.manifest, data)
            print(json.dumps(dict(status=data["status"], cases=len(data["cases"]), real_capture_count=sum(c["source"] == "real_capture" for c in data["cases"])), ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, cv2.error) as exc:
        print(json.dumps(dict(status="error", message=str(exc)), ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

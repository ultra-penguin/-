"""Wrap the EXISTING synthetic holdout for tooling verification, never a new holdout."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    original = ROOT / "data/m02_r1/holdout/manifest.json"
    old = json.loads(original.read_text())
    prefix = "../../data/m02_r1/holdout/"
    names = sorted({c["reference"] for c in old["cases"]})
    refs = [dict(id=Path(n).stem, image=prefix+n, identity_group=Path(n).stem,
                 split="development", used_for_tuning=False) for n in names]
    condition = dict(perspective="tilted", rotation="tilted", blur="low_resolution_blur",
                     low_resolution="low_resolution_blur", shadow="lighting_shadow",
                     document="printed_background", dark_line="printed_background", faint_line="printed_background")
    cases = [dict(id=c["id"], reference_id=Path(c["reference"]).stem, image=prefix+c["target"],
                  source="synthetic", positive=c["positive"], expected_decision="MATCH" if c["positive"] else "NO_MATCH",
                  content_kind="exact_reproduction" if c["positive"] else "similar_signature" if c["category"] == "similar" else "mixed",
                  conditions=[condition.get(c["category"], "frontal")], polygons=[c["polygon"]] if c["positive"] else [],
                  notes="기존 M02-R1 합성 Holdout 재사용; 독립 평가 아님; 원래 범주: " + c["category"])
             for c in old["cases"]]
    files = {r["image"] for r in refs} | {c["image"] for c in cases}
    data = dict(schema_version="m03-a/1", dataset_id="m02-r1-synthetic-tooling-check", status="ready",
                description="기존 합성 데이터로 도구만 검증. 실촬영/신규 독립 평가 아님.",
                references=refs, cases=cases,
                files_sha256={p: hashlib.sha256((ROOT / "datasets/m03_a" / p).read_bytes()).hexdigest() for p in sorted(files)})
    dest = ROOT / "datasets/m03_a/synthetic_smoke.manifest.json"
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

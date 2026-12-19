import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from sigmatch.core.config import Config
from sigmatch.core.image import load_image, save_visualization
from sigmatch.core.pipeline import Matcher
from sigmatch.evaluation.metrics import polygon_iou, summarize


def evaluate(manifest_path, output, backends, config):
    manifest_path, output = Path(manifest_path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    root = manifest_path.parent
    for name, expected in manifest["files_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"dataset checksum mismatch: {name}")
    versions = {}
    for package in ["signature-match-m01", "numpy", "opencv-python", "torch", "lightglue"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    report = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  dataset=dict(cases=len(manifest["cases"]), real_capture_count=manifest["real_capture_count"]),
                  environment=dict(python=sys.version, platform=platform.platform(),
                                   machine=platform.machine(), processor=platform.processor(), versions=versions),
                  config=config.to_dict(), timing_policy="One unmeasured warmup per backend; one measured pass; CPU only; reference features cached; excludes I/O, registration and backend initialization",
                  backends={})
    for backend in backends:
        try:
            matcher = Matcher(backend, config)
        except (ImportError, OSError, RuntimeError) as exc:
            report["backends"][backend] = dict(status="unavailable", error=str(exc))
            continue
        references, rows = {}, []
        for case in manifest["cases"]:
            name = case["reference"]
            if name not in references:
                references[name] = matcher.register(load_image(root / name))
        first = manifest["cases"][0]
        matcher.match(references[first["reference"]], load_image(root / first["target"]))
        for case in manifest["cases"]:
            image = load_image(root / case["target"])
            result = matcher.match(references[case["reference"]], image)
            row = dict(case, result=result, iou=polygon_iou(result["polygon"], case["polygon"]))
            rows.append(row)
            save_visualization(image, result, output / backend / (case["id"] + ".png"))
        report["backends"][backend] = dict(
            status="executed", initialization_ms=matcher.initialization_ms,
            registration_ms={k: v.preparation_ms for k, v in references.items()},
            summary=summarize(rows),
            by_source={s: summarize([r for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})},
            by_category={c: summarize([r for r in rows if r["category"] == c]) for c in sorted({r["category"] for r in rows})},
            rows=rows)
        print(json.dumps({"backend": backend, **report["backends"][backend]["summary"]}), flush=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/synthetic/manifest.json")
    parser.add_argument("--output", default="artifacts/evaluation")
    parser.add_argument("--backends", nargs="+", choices=["sift", "sift-lightglue"], default=["sift", "sift-lightglue"])
    parser.add_argument("--config")
    args = parser.parse_args()
    report = evaluate(args.manifest, args.output, args.backends, Config.load(args.config))
    return 0 if all(b["status"] == "executed" for b in report["backends"].values()) else 2


if __name__ == "__main__":
    sys.exit(main())

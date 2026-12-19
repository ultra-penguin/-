import argparse
from contextlib import redirect_stdout
import json
import sys
import cv2
from pathlib import Path
from sigmatch.core.config import Config
from sigmatch.core.image import load_image, save_visualization
from sigmatch.core.pipeline import Matcher


def main():
    parser = argparse.ArgumentParser(description="Local signature instance matching")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--backend", choices=["sift", "sift-lightglue"], default="sift")
    parser.add_argument("--config")
    parser.add_argument("--output", help="JSON file; JSON is also printed to stdout")
    parser.add_argument("--visualization")
    args = parser.parse_args()
    try:
        # Keep stdout machine-readable even during the official weight download.
        with redirect_stdout(sys.stderr):
            matcher = Matcher(args.backend, Config.load(args.config))
        reference = matcher.register(load_image(args.reference))
        target = load_image(args.target)
        result = matcher.match(reference, target)
        payload = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload + "\n")
        if args.visualization:
            save_visualization(target, result, args.visualization)
        print(payload)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

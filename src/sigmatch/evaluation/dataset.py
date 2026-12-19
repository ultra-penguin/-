"""Deterministic, entirely synthetic strokes and document scenes (no human data)."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.verification.policy import corners


def signature(seed):
    rng = np.random.default_rng(seed)
    canvas = np.full((400, 960), 255, np.uint8)
    # Oversampled looping pen trajectories. These are invented marks, not human signatures.
    for part in range(4):
        t = np.linspace(0, 1, 600)
        phase = rng.uniform(-0.6, 0.6)
        loops = rng.integers(3, 6)
        x = 50 + part * 205 + 200 * t + 26 * np.sin(loops * 2 * np.pi * t + phase)
        y = 195 + rng.uniform(48, 85) * np.sin(loops * 2 * np.pi * t + phase) - 48 * t
        y += 25 * np.sin(t * 3 * np.pi + phase)
        pts = np.column_stack([x, y]).astype(np.int32)
        cv2.polylines(canvas, [pts], False, int(rng.integers(10, 55)), int(rng.integers(3, 6)), cv2.LINE_AA)
    cv2.polylines(canvas, [np.int32([[70, 305], [300, 280], [650, 260], [905, 222]])],
                  False, 35, 4, cv2.LINE_AA)
    return cv2.resize(canvas, (480, 200), interpolation=cv2.INTER_AREA)


def document(complex_background=False):
    canvas = np.full((760, 1000), 250, np.uint8)
    cv2.putText(canvas, "SYNTHETIC DOCUMENT / M01", (45, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 60, 2)
    for y in range(105, 320, 34):
        cv2.putText(canvas, "Example text 012345 - local matching evaluation", (45, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, 100, 1, cv2.LINE_AA)
    for y in (350, 670, 710):
        cv2.line(canvas, (45, y), (950, y), 130, 1)
    if complex_background:
        for x in range(60, 960, 100):
            cv2.line(canvas, (x, 365), (x, 650), 210, 1)
        for y in range(375, 650, 50):
            cv2.line(canvas, (45, y), (950, y), 210, 1)
        cv2.putText(canvas, "Approved by: ___________", (330, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 130, 1)
    return canvas


def place(strokes, kind):
    src = corners(strokes.shape)
    quad = np.float32([[260, 400], [739, 400], [739, 599], [260, 599]])
    if kind == "scale_small":
        quad = (quad - [500, 500]) * 0.58 + [500, 500]
    elif kind == "scale_large":
        quad = (quad - [500, 500]) * 1.35 + [500, 500]
    elif kind == "rotation":
        angle = np.deg2rad(-28)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        quad = (quad - [500, 500]) @ rotation.T + [500, 500]
    elif kind == "perspective":
        quad = np.float32([[245, 380], [755, 435], [695, 625], [295, 580]])
    H = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    warped = cv2.warpPerspective(strokes, H, (1000, 760), borderValue=255)
    scene = np.minimum(document(kind == "document"), warped)
    if kind == "blur":
        scene = cv2.GaussianBlur(scene, (7, 7), 1.4)
    if kind == "jpeg":
        _, encoded = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, 30])
        scene = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return scene, quad.tolist()


def handwriting(seed):
    rng = np.random.default_rng(seed)
    canvas = np.full((200, 480), 255, np.uint8)
    for row in range(3):
        for column in range(14):
            x, y = 12 + 33 * column, 45 + 52 * row
            pts = np.column_stack([x + np.linspace(0, 25, 9), y + rng.integers(-18, 12, 9)]).astype(np.int32)
            cv2.polylines(canvas, [pts], False, 30, 1, cv2.LINE_AA)
    return canvas


def generate(output, seed=20261218):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    refs = [signature(seed + i * 101) for i in range(3)]
    cases = []
    positive_kinds = ["identity", "scale_small", "scale_large", "rotation", "perspective", "blur", "jpeg", "document"]
    negative_kinds = ["different", "similar", "handwriting", "no_signature", "partial", "partial_distributed"]

    def write(name, array):
        cv2.imwrite(str(output / name), array)
        return name

    for i, reference in enumerate(refs):
        ref_name = write(f"reference_{i}.png", reference)
        for kind in positive_kinds + negative_kinds:
            positive = kind in positive_kinds
            if kind == "identity":
                scene, quad = reference.copy(), corners(reference.shape).tolist()
            else:
                strokes = reference.copy()
                if kind == "different":
                    strokes = refs[(i + 1) % len(refs)]
                elif kind == "similar":
                    # Preserve first third and underline; substitute the remaining loops.
                    strokes[:125, 170:] = refs[(i + 1) % len(refs)][:125, 170:]
                elif kind == "handwriting":
                    strokes = handwriting(seed + i)
                elif kind == "no_signature":
                    strokes[:] = 255
                elif kind == "partial":
                    strokes[:, 210:] = 255
                elif kind == "partial_distributed":
                    strokes[:, 110:370] = 255
                scene, quad = place(strokes, kind)
            target = write(f"ref{i}_{kind}.png", scene)
            cases.append(dict(id=f"ref{i}_{kind}", reference=ref_name, target=target,
                              positive=positive, polygon=quad if positive else None,
                              category=kind, source="synthetic", split="evaluation"))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("*.png"))}
    manifest = dict(schema_version=1, generator_version=1, seed=seed,
                    description="Invented procedural pen strokes; no actual photographed or human signature data",
                    real_capture_count=0, files_sha256=hashes, cases=cases)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic")
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    manifest = generate(args.output, args.seed)
    print(json.dumps(dict(cases=len(manifest["cases"]), output=args.output, real_capture_count=0)))


if __name__ == "__main__":
    main()

from pathlib import Path
import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    # imdecode supports Unicode paths across platforms.
    raw = np.frombuffer(Path(path).read_bytes(), np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    return image


def prepare(image: np.ndarray, max_side: int):
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("expected nonempty uint8 image")
    if image.ndim == 2:
        gray = image.copy()
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError("expected grayscale, BGR or BGRA image")
    h, w = gray.shape
    scale = min(1.0, max_side / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    transform = np.diag([size[0] / w, size[1] / h, 1.0])
    return gray, transform


def ink_mask(gray: np.ndarray) -> np.ndarray:
    # Dark strokes on light paper; inverted/transparent signatures are out of scope.
    if int(gray.max()) - int(gray.min()) < 10:
        return np.zeros_like(gray, dtype=bool)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return binary > 0


def save_visualization(image, result, path):
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    quad = result["polygon"] if result["matched"] else result["candidate_polygon"]
    color = (30, 150, 20) if result["matched"] else (20, 30, 220)
    if quad is not None:
        cv2.polylines(canvas, [np.rint(quad).astype(np.int32)], True, color, 3)
    label = "MATCH" if result["matched"] else result.get("decision", "REJECT") + ": " + ",".join(result["rejection_reasons"])
    cv2.putText(canvas, label[:100], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", canvas)
    if not ok:
        raise ValueError(f"cannot encode visualization: {path}")
    path.write_bytes(encoded.tobytes())

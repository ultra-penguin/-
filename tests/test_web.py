"""Bounded API checks, including two existing synthetic cases through the real CLI."""
import io
import json
from pathlib import Path
import subprocess
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from sigmatch.core.image import load_image
from sigmatch.evaluation.real_world import check_lock
from sigmatch.web import app as web

client = TestClient(web.app)
ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/m02_r1/holdout/reference_19301.png"


def post(target, backend="sift", reference=None):
    return client.post('/api/match', files={
        'reference': ('ref.png', reference or REF.read_bytes(), 'image/png'),
        'target': ('photo.png', target, 'image/png')}, data={'backend': backend})


@pytest.mark.parametrize('name,expected', [('19301_document.png', 'MATCH'), ('19301_added.png', 'NO_MATCH')])
def test_real_api_and_cli_parity(name, expected):
    path = REF.parent / name
    response = post(path.read_bytes())
    assert response.status_code == 200, response.text
    data = response.json()
    cli = subprocess.run([sys.executable, '-m', 'sigmatch.cli', '--reference', str(REF), '--target', str(path)],
                         check=True, capture_output=True, text=True)
    result = json.loads(cli.stdout)
    assert data['result']['decision'] == result['decision'] == expected
    for key in ('metrics', 'candidate_polygon', 'decision_reasons', 'homography'):
        assert data['result'][key] == result[key]
    assert data['config'] == check_lock()[1].to_dict()
    assert data['images']['candidate'] and data['images']['stroke_difference']
    assert data['inputs']['target']['width'] == load_image(path).shape[1]


def test_no_fabricated_candidate():
    _, encoded = cv2.imencode('.png', np.full((240, 500, 3), 255, np.uint8))
    data = post(encoded.tobytes()).json()
    assert data['result']['decision'] == 'UNCERTAIN'
    assert data['result']['candidate_polygon'] is None
    assert all(data['images'][k] is None for k in ('candidate', 'aligned_candidate', 'stroke_difference'))


def test_exif_matches_cli_decoder(tmp_path):
    original = Image.fromarray(np.arange(80*120*3, dtype=np.uint8).reshape(80,120,3))
    exif = Image.Exif(); exif[274] = 6
    buffer = io.BytesIO(); original.save(buffer, format='JPEG', exif=exif)
    path = tmp_path / 'oriented.jpg'; path.write_bytes(buffer.getvalue())
    assert np.array_equal(web.decode(buffer.getvalue()), load_image(path))
    assert web.decode(buffer.getvalue()).shape[:2] == (120,80)


def test_invalid_input_limits_and_local_origin(monkeypatch):
    assert post(b'not an image').status_code == 415
    assert post(REF.read_bytes(), 'invalid').status_code == 422
    assert client.post('/api/match', json={}).status_code == 415
    assert client.post('/api/match', files={'reference':('x',b'x')}).status_code == 422
    assert client.get('/api/health', headers={'Origin':'https://example.com'}).status_code == 403
    assert client.get('/api/health', headers={'Host':'example.com'}).status_code == 400
    monkeypatch.setattr(web,'MAX_FILE', 10)
    assert post(REF.read_bytes()).status_code == 413
    monkeypatch.setattr(web,'MAX_BODY', 20)
    assert post(REF.read_bytes()).status_code == 413


def test_resolution_guard(monkeypatch):
    monkeypatch.setattr(web,'MAX_PIXELS',100)
    assert post(REF.read_bytes()).status_code == 413


def test_inference_error_and_busy(monkeypatch):
    with web._lock:
        assert post(REF.read_bytes()).status_code == 429
    class Broken:
        def register(self, image):
            raise RuntimeError('test internal error')
    monkeypatch.setitem(web._matchers, 'sift', Broken())
    response = post(REF.read_bytes())
    assert response.status_code == 500
    assert 'test internal error' not in response.text


def test_health_is_lazy_and_assets():
    assert 'sift-lightglue' not in web._matchers
    assert client.get('/api/health').json()['default_backend'] == 'sift'
    assert client.get('/').status_code == 200
    assert client.get('/static/app.js').status_code == 200

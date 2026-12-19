"""Live API contract QA using generated pixels; no model downloads or data files."""
import argparse
import json

import cv2
import httpx
import numpy as np

from sigmatch.evaluation.dataset import signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8010')
    args = parser.parse_args()
    image = signature(4101)
    edited = image.copy()
    cv2.line(edited, (250, 30), (300, 160), 25, 3)
    blank = np.full_like(image, 255)
    h, w = image.shape[:2]
    roi = dict(x=0, y=0, width=w, height=h, rotation=0)
    checks = {}

    def upload(pixels):
        ok, encoded = cv2.imencode('.png', pixels)
        assert ok
        return ('generated.png', encoded.tobytes(), 'image/png')

    with httpx.Client(base_url=args.url, timeout=120) as client:
        def post(path, target, data):
            return client.post(path, files=dict(reference=upload(image), target=upload(target)), data=data)

        for path in ('/api/health', '/api/similarity/health', '/', '/similarity', '/retrieval'):
            response = client.get(path)
            response.raise_for_status()
            checks[path] = response.status_code
        assert client.get('/api/similarity/health').json()['enabled']
        for target, expected in ((image, 'MATCH'), (edited, 'NO_MATCH'), (blank, 'UNCERTAIN')):
            response = post('/api/match', target, dict(backend='sift'))
            response.raise_for_status()
            value = response.json()
            assert value['schema_version'] == 'm03-c/1'
            assert value['result']['decision'] == expected, value['result']['decision']
            assert value['result']['matched'] == (expected == 'MATCH')
            assert (value['result']['polygon'] is not None) == (expected == 'MATCH')
            checks['exact_' + expected] = True
        response = client.delete('/api/similarity/cache')
        response.raise_for_status()
        assert response.json() == dict(cleared=True)
        edits = json.dumps(dict(reference=roi, target=roi))
        for attempt in range(2):
            response = post('/api/similarity/compare', image, dict(model='classical', edits=edits))
            response.raise_for_status()
            value = response.json()
            assert value['decision'] == 'SIMILAR'
            assert value['cache_hit'] == bool(attempt)
        checks['classical_compare_and_cache'] = True
        response = post('/api/similarity/compare', blank, dict(model='classical', edits=edits))
        response.raise_for_status()
        assert response.json()['decision'] == 'UNCERTAIN'
        assert response.json()['similarity'] is None
        checks['blank_compare_uncertain'] = True
        target = np.full((500, 800), 255, np.uint8)
        target[150:150+h, 100:100+w] = image
        response = post('/api/similarity/search', target,
                        dict(model='classical', reference_edit=json.dumps(roi)))
        response.raise_for_status()
        value = response.json()
        assert value['schema_version'] == 'm04-b/1'
        assert value['complete'] and value['evaluated_count'] > 0
        assert value['decision'] == 'SIMILAR'
        assert any(c['decision'] == 'SIMILAR' for c in value['detections'])
        assert all(len(c['bbox']) == 4 for c in value['candidates'])
        checks['classical_search'] = True
        assert post('/api/match', image, dict(backend='invalid')).status_code == 422
        bad_roi = dict(roi, width=w+1)
        assert post('/api/match', image,
                    dict(reference_edit=json.dumps(bad_roi))).status_code == 422
        assert client.post('/api/match', json={}).status_code == 415
        assert client.get('/api/health', headers={'Origin': 'https://example.com'}).status_code == 403
        checks['invalid_model_roi_content_type_origin'] = True
    print(json.dumps(dict(status='passed', inputs='generated pixels only', checks=checks), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Real checkpoint, split leakage, batched decisions and provisioning failures."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from sigmatch.similarity.engine import SimilarityMatcher, DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[1]


def test_training_split_and_pixel_isolation():
    manifest = json.loads((ROOT/'datasets/m04_c/manifest.json').read_text())
    splits = manifest['splits']
    assert not set(splits['train']) & set(splits['validation']+splits['test'])
    assert not set(splits['validation']) & set(splits['test'])
    hashes = {s:{r['pixel_sha256'] for r in manifest['files'] if r['writer'] in writers}
              for s,writers in splits.items()}
    assert not hashes['train'] & (hashes['validation']|hashes['test'])
    assert not hashes['validation'] & hashes['test']


def test_metric_batch_cache_quality_and_checksum(tmp_path):
    matcher = SimilarityMatcher('metric')
    image = np.full((160,400,3),255,np.uint8)
    cv2.putText(image,'Sample',(20,110),cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,2,(0,0,0),2)
    blank = np.full_like(image,255)
    ref,hit = matcher.register(image)
    assert not hit and matcher.register(image)[1]
    single = matcher.compare(ref,image)
    batch = matcher.compare_batch(ref,[image,blank,image])
    assert batch[0]['similarity'] == pytest.approx(single['similarity'],abs=1e-6)
    assert batch[0]['decision']==single['decision']=='SIMILAR'
    assert batch[1]['decision']=='UNCERTAIN' and batch[1]['similarity'] is None
    assert batch[2]['similarity']>.999
    assert ref.features.vector.shape==(128,)
    assert np.linalg.norm(ref.features.vector)==pytest.approx(1,abs=1e-5)
    assert matcher.compare_batch(ref,[])==[]
    with pytest.raises(ValueError,match='16'):
        matcher.compare_batch(ref,[image]*17)
    cfg=json.loads(DEFAULT_CONFIG.read_text())
    cfg['models']['metric']['weights']=str(ROOT/'artifacts/m04_c/metric.safetensors')
    cfg['models']['metric']['sha256']='0'*64
    path=tmp_path/'bad.json';path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='checksum'):
        SimilarityMatcher('metric',path)


def test_legacy_config_reports_missing_metric(tmp_path):
    config=json.loads(DEFAULT_CONFIG.read_text())
    del config['models']['metric']
    del config['thresholds']['metric']
    path=tmp_path/'legacy.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='missing'):
        SimilarityMatcher('metric',path)
    assert SimilarityMatcher('classical',path).model_name=='classical'

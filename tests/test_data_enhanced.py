"""Architecture parity, exclusion policy and inference isolation for weak supervision."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from m04_c_r1_model import Projection as OriginalProjection, pixels as original_pixels
from m04_e_train import choose_writers
from sigmatch.similarity.data_enhanced import Projection, pixels, DataEnhancedAdapter
from sigmatch.similarity.engine import SimilarityMatcher


def test_projection_architecture_and_preprocessing_match_r1():
    old, new = OriginalProjection(), Projection()
    new.load_state_dict(old.state_dict(), strict=True)
    inputs = torch.randn(3, 3456)
    assert sum(p.numel() for p in new.parameters()) == 924800
    assert torch.equal(old(inputs), new(inputs))
    canvas = np.random.default_rng(2).integers(0, 256, (170, 242), dtype=np.uint8)
    assert np.array_equal(pixels(canvas), original_pixels(canvas))


def test_balanced_batches_exclude_all_65_writer_relations():
    manifest = json.loads((ROOT / 'datasets/m04_e/training_manifest.json').read_text())
    old = sorted({r['writer_id'] for r in manifest['train'] if r['origin']=='existing'})
    new = sorted({r['writer_id'] for r in manifest['train'] if r['origin']=='new'})
    forbidden = {frozenset(p) for p in manifest['excluded_writer_relations']}
    rng = np.random.default_rng(17)
    for _ in range(100):
        selected = choose_writers(old, new, forbidden, rng)
        assert len(set(selected)) == 8
        assert len(set(selected) & set(old)) == len(set(selected) & set(new)) == 4
        assert not any(frozenset((a,b)) in forbidden for i,a in enumerate(selected) for b in selected[i+1:])
    assert not {r['writer_id'] for r in manifest['train']} & {r['writer_id'] for r in manifest['early_stopping_validation']}


def test_corrupt_head_rejected_before_loading_encoder(tmp_path):
    path = tmp_path / 'corrupt.safetensors'
    path.write_bytes(b'not weights')
    with pytest.raises(ValueError, match='checksum'):
        DataEnhancedAdapter(dict(weights=str(path), sha256='0'*64), {})


def test_research_model_batch_cache_and_default_isolation():
    if not (ROOT / 'artifacts/m04_e/frozen-config.json').exists():
        pytest.skip('bounded research run not yet evaluated')
    config = json.loads((ROOT / 'src/sigmatch/similarity/default.json').read_text())
    assert 'enhanced' not in config['models']
    model = SimilarityMatcher('enhanced')
    import cv2
    image = cv2.imread(str(ROOT / 'data/m04_d/source/a_(417)/1.png'))
    ref, hit = model.register(image)
    assert not hit
    again, hit = model.register(image)
    assert hit and ref is again
    single = model.compare(ref, image)
    batched = model.compare_batch(ref, [image, image])
    assert single['similarity'] > .999
    assert all(r['similarity'] == pytest.approx(single['similarity'], abs=1e-6) for r in batched)
    assert 'weak writer' in single['score_semantics']
    assert not any(p.requires_grad for p in model.adapter.encoder.parameters())
    assert model.adapter.encode_batch([]) == []
    classical = SimilarityMatcher()
    assert classical.model_name == 'classical'
    with pytest.raises(ValueError, match='another model/config'):
        classical.compare(ref, image)

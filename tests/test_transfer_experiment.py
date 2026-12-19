"""Guard the evaluation policy and metric-learning objective against silent bias."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from m04_c_r1_evaluate import threshold, decide, metrics, assert_pairs
from m04_c_r1_model import Projection, loss_terms, ExperimentalAdapter


def row(score, positive):
    return dict(similarity=score, positive=positive)


def test_validation_fpr_budget_and_ties():
    rows = [row(.9, True)] + [row(s, False) for s in [.9, .8, .8, .6]]
    zero = threshold(rows, 0)
    assert zero['similar_min'] > .9
    assert metrics(decide(rows, zero))['fp'] == 0
    quarter = threshold(rows, .25)
    assert .8 < quarter['similar_min'] < .9
    assert metrics(decide(rows, quarter))['fp'] == 1
    half = threshold(rows, .5)
    # Never split ties to manufacture the requested false-positive rate.
    assert metrics(decide(rows, half))['fp'] == 1
    with pytest.raises(ValueError, match='calibration score'):
        threshold(rows+[row(None, True)], .05)
    with pytest.raises(ValueError, match='both'):
        threshold([row(.5, True)], .05)
    with pytest.raises(ValueError, match='no valid threshold'):
        threshold([row(1., False), row(.9, True)], 0)


def test_uncertain_and_missing_scores_stay_in_denominator():
    rows = [row(.99, True), row(.6, True), row(None, True), row(.9, False), row(None, False)]
    result = metrics(decide(rows, dict(similar_min=.9, not_similar_max=.5)))
    assert result['tp'] == 1 and result['fn'] == 2 and result['fp'] == 1
    assert result['positive'] == 3 and result['negative'] == 2
    assert result['recall'] == pytest.approx(1/3)
    assert result['fpr'] == .5 and result['null_scores'] == 2
    assert result['uncertain'] == 3


def test_batch_hard_objective_and_projection_gradients():
    # Hand-computed hardest-negative violation: all embeddings coincide.
    collapsed = torch.tensor([[1., 0.]]*4, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1])
    contrast, triplet = loss_terms(collapsed, labels)
    assert contrast.item() == pytest.approx(np.log(3), abs=1e-5)
    assert triplet.item() == pytest.approx(.2, abs=1e-5)
    model = Projection()
    embeddings = model(torch.randn(4, 3456))
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(4), atol=1e-6)
    a, b = loss_terms(embeddings, labels)
    (a + .25*b).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match='anchor'):
        loss_terms(embeddings, torch.arange(4))


def test_cache_manifest_alignment_and_checkpoint_checksum(tmp_path):
    expected = [dict(reference='a', candidate='b', positive=False, category='hard')]
    with pytest.raises(ValueError, match='cached score'):
        assert_pairs([dict(expected[0], positive=True)], expected)
    path = tmp_path/'head.safetensors'
    path.write_bytes(b'incorrect checkpoint')
    # Checksum failure must occur before loading an external encoder.
    with pytest.raises(ValueError, match='projection checksum'):
        ExperimentalAdapter({}, path, '0'*64)


def test_transfer_split_isolation_and_preserved_defaults():
    audit = json.loads((ROOT/'datasets/m04_c_r1/manifest.json').read_text())
    assert audit['cross_split_pixel_overlap'] == 0
    files = audit['selected_training_files']
    assert len(files) == len({r['pixel_sha256'] for r in files}) == 1463
    assert set(r['writer'] for r in files) == set(audit['splits']['train'])
    assert not set(audit['splits']['train']) & set(audit['splits']['validation']+audit['splits']['test'])
    config = json.loads((ROOT/'src/sigmatch/similarity/default.json').read_text())
    assert 'transfer' not in config['models']

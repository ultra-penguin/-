"""Configurable tri-state decision with reusable bounded in-memory reference embeddings."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .adapters import create_adapter
from .preprocess import prepare

DEFAULT_CONFIG = Path(__file__).with_name('default.json')


def load_config(path=None):
    config = json.loads(Path(path or DEFAULT_CONFIG).read_text())
    for name in config['thresholds']:
        t = config['thresholds'][name]
        if not 0 <= t['not_similar_max'] < t['similar_min'] <= 1:
            raise ValueError('thresholds must satisfy 0 <= low < high <= 1')
    if not 1 <= config['cache_capacity'] <= 512 or not 1 <= config['cpu_threads'] <= 16:
        raise ValueError('invalid resource limits')
    p = config['preprocessing']
    if not 64 <= p['max_side'] <= 4096 or min(p['min_ink_pixels'], p['min_component_pixels'], p['min_contrast']) <= 0:
        raise ValueError('invalid preprocessing settings')
    # Relative model paths are relative to this explicit config file, never the upload file.
    for model in config['models'].values():
        for key in ('weights','directory'):
            if key in model:
                model[key] = str((Path(path or DEFAULT_CONFIG).resolve().parent / model[key]).resolve())
    return config


@dataclass(frozen=True)
class Reference:
    key: str
    model_identity: str
    config_identity: str
    features: object
    quality: dict


class SimilarityMatcher:
    def __init__(self, model='classical', config_path=None):
        self.model_name = model
        if model == 'enhanced' and config_path is None:
            config_path = Path(__file__).resolve().parents[3] / 'artifacts/m04_e/frozen-config.json'
        self.config = load_config(config_path)
        if model not in self.config['thresholds'] or (model != 'classical' and model not in self.config['models']):
            raise ValueError('selected model missing from similarity config')
        self.config_identity = hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest()
        start = perf_counter()
        self.adapter = create_adapter(model, self.config)
        self.initialization_ms = (perf_counter()-start)*1000
        self.cache = OrderedDict()

    def register(self, image):
        key = hashlib.sha256(image.tobytes()+str(image.shape).encode()+self.config_identity.encode()+self.adapter.identity.encode()).hexdigest()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key], True
        prepared = prepare(image, self.config['preprocessing'])
        features = self.adapter.encode(prepared.canvas) if prepared.quality['usable'] else None
        # Embeddings are owned by the matcher; no uploaded pixels are retained in the ML cache.
        reference = Reference(key, self.adapter.identity, self.config_identity, features, prepared.quality)
        self.cache[key] = reference
        while len(self.cache) > self.config['cache_capacity']:
            self.cache.popitem(last=False)
        return reference, False

    def compare(self, references, image):
        started = perf_counter()
        result = self._compare_prepared(references, prepare(image, self.config['preprocessing']))
        result['inference_ms'] = (perf_counter()-started)*1000
        return result

    def compare_batch(self, references, images):
        # Bound memory; retrieval uses chunks of 16 candidates.
        if len(images) > 16:
            raise ValueError('batch exceeds 16 candidates')
        started = perf_counter()
        prepared = [prepare(image, self.config['preprocessing']) for image in images]
        usable = [p.canvas for p in prepared if p.quality['usable']]
        encoder = getattr(self.adapter, 'encode_batch', None)
        features = iter(encoder(usable) if encoder else [self.adapter.encode(c) for c in usable])
        results = [self._compare_prepared(references, p, next(features) if p.quality['usable'] else None)
                   for p in prepared]
        for result in results:
            result['inference_ms'] = (perf_counter()-started)*1000 / max(len(images), 1)
            result['timing_semantics'] = 'amortized batch preprocessing, encoding and comparison'
        return results

    def _compare_prepared(self, references, prepared, encoded=None):
        start = perf_counter()
        refs = [references] if isinstance(references, Reference) else list(references)
        if not refs:
            raise ValueError('at least one reference required')
        if len(refs) > self.config['cache_capacity']:
            raise ValueError('too many references')
        for ref in refs:
            if ref.model_identity != self.adapter.identity or ref.config_identity != self.config_identity:
                raise ValueError('reference belongs to another model/config')
        valid = [ref for ref in refs if ref.features is not None]
        metrics, score, selected = {}, None, None
        reasons = []
        if not valid or not prepared.quality['usable']:
            decision = 'UNCERTAIN'
            reasons = ['insufficient_reference_or_candidate_ink']
        else:
            features = encoded if encoded is not None else self.adapter.encode(prepared.canvas)
            scores = [self.adapter.compare(ref.features, features) for ref in valid]
            index = int(np.argmax([s[0] for s in scores]))
            score, metrics = scores[index]
            selected = valid[index].key
            threshold = self.config['thresholds'][self.model_name]
            decision = ('SIMILAR' if score >= threshold['similar_min'] else
                        'NOT_SIMILAR' if score <= threshold['not_similar_max'] else 'UNCERTAIN')
            reasons = [dict(SIMILAR='score_above_upper_threshold',NOT_SIMILAR='score_below_lower_threshold',UNCERTAIN='score_in_review_band')[decision]]
        return dict(schema_version='m04-a/1', decision=decision, similarity=score, model=self.model_name,
                    model_identity=self.adapter.identity, selected_reference=selected, reference_count=len(refs),
                    aggregation='maximum_similarity', metrics=metrics, reasons=reasons,
                    candidate_quality=prepared.quality, reference_quality=[r.quality for r in refs],
                    thresholds=self.config['thresholds'][self.model_name], config_identity=self.config_identity,
                    preprocessing=self.config['preprocessing'], inference_ms=(perf_counter()-start)*1000,
                    model_bytes=self.adapter.model_bytes, reference_feature_bytes=[sum(getattr(r.features,field).nbytes for field in ('vector','mask','distance_map') if getattr(r.features,field) is not None) if r.features is not None else 0 for r in refs], score_semantics=getattr(self.adapter, 'score_semantics', 'shape similarity; not identity or authenticity probability'))

    def clear_cache(self):
        self.cache.clear()

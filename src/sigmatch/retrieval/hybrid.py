"""Bounded, validation-calibrated research retrieval. No model training."""
import json
from pathlib import Path
import numpy as np
from .candidates import overlap

ROOT = Path(__file__).resolve().parents[3]


def normalize(score, negatives):
    if score is None or not np.isfinite(score):
        return None
    # Strict empirical negative CDF: equal negative scores do not gain confidence.
    return float(np.searchsorted(negatives, score, side='left') / len(negatives))


def fuse(a, b, policy, reviewer):
    values = [normalize(a, policy['negative_scores']['r1']),
              normalize(b, policy['negative_scores'][reviewer])]
    return None if None in values else min(values)


def finish(result, reviewer_scores, policy, reviewer, target='0.01'):
    """Apply identical ranking, tri-state decisions and NMS online and offline."""
    cut = policy['thresholds']['r1+' + reviewer][target]
    ranked = sorted(result['candidates'], key=lambda c: (-(c['similarity'] if c['similarity'] is not None else -1), c['id']))
    pool = ranked[:policy['top_k']]
    for rank, c in enumerate(ranked, 1):
        raw = c['similarity']
        reviewed = reviewer_scores.get(c['id']) if rank <= policy['top_k'] else None
        score = fuse(raw, reviewed, policy, reviewer) if rank <= policy['top_k'] else None
        c.update(r1_similarity=raw, reviewer_similarity=reviewed,
                 normalized_r1=normalize(raw, policy['negative_scores']['r1']),
                 normalized_reviewer=normalize(reviewed, policy['negative_scores'][reviewer]),
                 similarity=score, retrieval_rank=rank,
                 decision='UNCERTAIN' if score is None else 'SIMILAR' if score >= cut['similar_min'] else
                 'NOT_SIMILAR' if score <= cut['not_similar_max'] else 'UNCERTAIN')
        if rank > policy['top_k']:
            c['decision'] = 'NOT_SIMILAR'  # outside bounded retrieval scope, not a pair judgement
            c['review_status'] = 'outside_top_k'
        else:
            c['review_status'] = 'confirmed_by_policy' if c['decision']=='SIMILAR' else 'needs_review' if c['decision']=='UNCERTAIN' else 'rejected'
    pool.sort(key=lambda c: (-(c['similarity'] if c['similarity'] is not None else -1), c['id']))
    detections, suppressed = [], []
    for c in pool:
        if c['decision']=='NOT_SIMILAR':
            continue
        duplicate = next((d for d in detections if overlap(c['bbox'],d['bbox']) >= .35), None)
        if duplicate:
            suppressed.append(dict(id=c['id'], by=duplicate['id']))
        else:
            detections.append(c)
    result.update(model='hybrid-'+reviewer, thresholds=cut, candidates=pool+ranked[policy['top_k']:],
                  detections=detections, suppressed=suppressed, top_k=pool,
                  confirmed_candidates=[c for c in detections if c['decision']=='SIMILAR'],
                  review_candidates=[c for c in detections if c['decision']=='UNCERTAIN'],
                  score_semantics='minimum validation negative percentile; weak writer evidence, not visual-match probability',
                  decision='SIMILAR' if any(c['decision']=='SIMILAR' for c in detections) else
                  'UNCERTAIN' if not result['complete'] or any(c['decision']=='UNCERTAIN' for c in detections) else 'NOT_SIMILAR')
    return result


class HybridMatcher:
    def __init__(self, reviewer='enhanced'):
        import hashlib
        from types import SimpleNamespace
        from sigmatch.similarity.engine import SimilarityMatcher, load_config
        from sigmatch.similarity.data_enhanced import DataEnhancedAdapter
        self.policy = json.loads((ROOT/'artifacts/m04_f/policy.json').read_text())
        self.reviewer_name = reviewer
        self.r1 = SimilarityMatcher('classical', ROOT/'artifacts/m04_c_r1/frozen-config.json')
        self.r1.adapter = DataEnhancedAdapter(self.r1.config['models']['transfer'], self.r1.config['models']['dinov2'])
        self.r1.model_name = 'transfer'
        self.reviewer = SimilarityMatcher(reviewer)
        self.model_name = 'hybrid-'+reviewer
        self.config = dict(self.r1.config)
        self.config['thresholds'] = dict(self.config['thresholds'], **{self.model_name:self.policy['thresholds']['r1+'+reviewer]['0.01']})
        self.config_identity = hashlib.sha256(json.dumps(self.policy, sort_keys=True).encode()).hexdigest()
        self.adapter = SimpleNamespace(identity=self.r1.adapter.identity+'+'+self.reviewer.adapter.identity)
        self.initialization_ms = self.r1.initialization_ms + self.reviewer.initialization_ms

    def register(self, image):
        a, hit = self.r1.register(image)
        b, _ = self.reviewer.register(image)
        return (a,b), hit

    def clear_cache(self):
        self.r1.clear_cache()
        self.reviewer.clear_cache()

    def search(self, reference, target, limits):
        from time import perf_counter
        from .pipeline import search
        started = perf_counter()
        result = search(self.r1, reference[0], target, limits)
        ranked = sorted(result['candidates'], key=lambda c: (-(c['similarity'] if c['similarity'] is not None else -1), c['id']))[:self.policy['top_k']]
        scores = {}
        for c in ranked:
            if (perf_counter()-started)*1000 >= limits.max_match_ms:
                result['complete'] = False
                if 'matching_time_limit' not in result['reasons']:
                    result['reasons'].append('matching_time_limit')
                break
            x,y,w,h = c['bbox']
            scores[c['id']] = self.reviewer.compare(reference[1],target[y:y+h,x:x+w])['similarity']
        result = finish(result, scores, self.policy, self.reviewer_name)
        result.update(config_identity=self.config_identity, model_identity=self.adapter.identity,
                      reranked_count=len(scores), search_ms=(perf_counter()-started)*1000)
        result['matching_ms'] = result['search_ms']-result['candidate_generation']['generation_ms']
        return result

"""Reuse M04-A encoders, cache and decision policy for each bounded ink proposal."""
from time import perf_counter
from .candidates import SearchLimits, generate, overlap


def search(matcher, reference, target, limits=None):
    started = perf_counter()
    limits = limits or SearchLimits()
    proposals = generate(target,limits)
    reasons = list(proposals['reasons'])
    results, failures = [], []
    matching_started = perf_counter()
    batch_size = 16 if hasattr(getattr(matcher, 'adapter', None), 'encode_batch') else 1
    for offset in range(0, len(proposals['candidates']), batch_size):
        if (perf_counter()-matching_started)*1000 >= limits.max_match_ms:
            reasons.append('matching_time_limit')
            break
        chunk = proposals['candidates'][offset:offset+batch_size]
        try:
            images = [target[y:y+h,x:x+w] for x,y,w,h in (c['bbox'] for c in chunk)]
            compared = (matcher.compare_batch(reference, images) if batch_size > 1
                        else [matcher.compare(reference, images[0])])
            results.extend(dict(**c, **r) for c,r in zip(chunk, compared))
        except (ValueError,RuntimeError) as exc:
            failures.extend(dict(id=c['id'],bbox=c['bbox'],reason='candidate_matching_failed',
                                 error_type=type(exc).__name__) for c in chunk)
    matching_ms = (perf_counter()-matching_started)*1000
    if failures:
        reasons.append('candidate_matching_failed')
    if not proposals['candidates']:
        reasons.append('no_candidates')
    if reference.features is None:
        reasons.append('unusable_reference')
    results.sort(key=lambda r:-(r['similarity'] if r['similarity'] is not None else -1))
    # Score-ordered NMS; only accepted/reviewable results suppress one another.
    detections, suppressed = [], []
    for result in results:
        if result['decision']=='NOT_SIMILAR':
            continue
        box = result['bbox']
        duplicate = next((r for r in detections if overlap(box,r['bbox'])>=.35),None)
        if duplicate is not None:
            suppressed.append(dict(id=result['id'],by=duplicate['id']))
        else:
            detections.append(result)
    complete = not reasons
    similar = any(r['decision']=='SIMILAR' for r in detections)
    uncertain = any(r['decision']=='UNCERTAIN' for r in detections)
    decision = 'SIMILAR' if similar else 'UNCERTAIN' if not complete or uncertain else 'NOT_SIMILAR'
    return dict(schema_version='m04-b/1',decision=decision,complete=complete,reasons=reasons,
                model=matcher.model_name,model_identity=matcher.adapter.identity,
                thresholds=matcher.config['thresholds'][matcher.model_name],config_identity=matcher.config_identity,
                score_semantics=getattr(matcher.adapter, 'score_semantics', 'shape similarity; not identity or authenticity probability'),
                coordinate_system='EXIF-oriented decoded original pixels; bbox=[x,y,width,height]',
                target_size=list(target.shape[1::-1]),limits=limits.to_dict(),candidate_generation=proposals,
                candidates=results,detections=detections,suppressed=suppressed,failures=failures,
                evaluated_count=len(results),unprocessed_count=len(proposals['candidates'])-len(results)-len(failures),
                matching_ms=matching_ms,search_ms=(perf_counter()-started)*1000,
                coverage_note='Heuristic proposals do not guarantee all signatures were located; no match is not proof of absence.')

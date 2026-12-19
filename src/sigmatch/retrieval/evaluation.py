"""Detection and final retrieval metrics with one-to-one original-coordinate assignment."""
from collections import Counter
from .candidates import overlap


def evaluate_scene(result, annotations, iou_threshold=.5):
    proposals = result['candidate_generation']['candidates']
    positives = [a for a in annotations if a['similar']]
    best_ious = [max((overlap(a['bbox'],c['bbox']) for c in proposals),default=0.) for a in annotations]
    predictions = [c for c in result['detections'] if c['decision']=='SIMILAR']
    pairs = sorted(((overlap(p['bbox'],a['bbox']),i,j) for i,p in enumerate(predictions)
                    for j,a in enumerate(positives)),reverse=True)
    used_predictions, used_truth = set(),set()
    for iou,i,j in pairs:
        if iou>=iou_threshold and i not in used_predictions and j not in used_truth:
            used_predictions.add(i);used_truth.add(j)
    misses = []
    evaluated = {c['id'] for c in result['candidates']}
    for j,a in enumerate(positives):
        if j in used_truth:
            continue
        covering = [p for p in proposals if overlap(a['bbox'],p['bbox'])>=iou_threshold]
        if not covering:
            cause = 'candidate_detection_failed'
        elif not any(p['id'] in evaluated for p in covering):
            cause = 'candidate_not_evaluated'
        else:
            accepted = [p for p in result['candidates'] if p['id'] in evaluated and
                        overlap(a['bbox'],p['bbox'])>=iou_threshold and p['decision']=='SIMILAR']
            cause = 'nms_or_localization_failed' if accepted else 'similarity_rejected_or_uncertain'
        misses.append(dict(bbox=a['bbox'],cause=cause))
    return dict(tp=len(used_truth),fp=len(predictions)-len(used_predictions),fn=len(positives)-len(used_truth),
                positive_count=len(positives),signature_count=len(annotations),best_candidate_ious=best_ious,
                covered_count=sum(i>=iou_threshold for i in best_ious),
                multi_signature_success=len(positives)>1 and len(used_truth)==len(positives),
                generated_count=result['candidate_generation']['generated_count'],
                candidate_count=len(proposals),generation_ms=result['candidate_generation']['generation_ms'],
                matching_ms=result['matching_ms'],search_ms=result['search_ms'],complete=result['complete'],
                misses=misses,uncertain_count=sum(c['decision']=='UNCERTAIN' for c in result['detections']))


def summarize(rows):
    tp,fp,fn = (sum(r[k] for r in rows) for k in ('tp','fp','fn'))
    signatures = sum(r['signature_count'] for r in rows)
    multi = [r for r in rows if r['positive_count']>1]
    count = len(rows)
    ious = [v for r in rows for v in r['best_candidate_ious']]
    return dict(images=count,tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                candidate_recall=sum(r['covered_count'] for r in rows)/signatures if signatures else None,
                mean_best_candidate_iou=sum(ious)/len(ious) if ious else None,
                mean_candidates=sum(r['candidate_count'] for r in rows)/count if count else None,
                mean_generation_ms=sum(r['generation_ms'] for r in rows)/count if count else None,
                mean_search_ms=sum(r['search_ms'] for r in rows)/count if count else None,
                mean_total_ms=sum(r['total_ms'] for r in rows)/count if count else None,
                multi_signature_success_rate=sum(r['multi_signature_success'] for r in multi)/len(multi) if multi else None,
                incomplete_images=sum(not r['complete'] for r in rows),
                misses_by_cause=dict(Counter(m['cause'] for r in rows for m in r['misses'])))

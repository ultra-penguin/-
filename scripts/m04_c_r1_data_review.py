"""Small deterministic training-only label review and memorization diagnostic. No fitting."""
import json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from sigmatch.similarity.engine import load_config
from sigmatch.similarity.preprocess import prepare
from m04_c_r1_model import ROOT, ExperimentalAdapter
from m04_c_r1_evaluate import OUT, decide, distribution, metrics


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    manifest = json.loads((ROOT/'datasets/m04_c_r1/manifest.json').read_text())
    groups = defaultdict(list)
    for record in manifest['selected_training_files']:
        if len(groups[record['writer']]) < 4:
            groups[record['writer']].append(record)
    writers = sorted(groups)
    selected = writers[::max(1, len(writers)//12)][:12]
    contact = np.full((12*110, 3*270, 3), 255, np.uint8)
    for y, writer in enumerate(selected):
        for x, record in enumerate(groups[writer][:3]):
            image = cv2.imread(str(ROOT/record['path']))
            contact[y*110+20:y*110+105, x*270:x*270+260] = cv2.resize(image, (260, 85))
            label = f'writer {writer} / {Path(record["path"]).name}'
            cv2.putText(contact, label, (x*270+4, y*110+15), cv2.FONT_HERSHEY_SIMPLEX, .4, (0,0,0), 1)
    cv2.imwrite(str(OUT/'training-label-review.png'), contact)
    config = load_config(OUT/'frozen-config.json')
    settings = config['models']['transfer']
    adapter = ExperimentalAdapter(config['models']['dinov2'], settings['weights'], settings['sha256'])
    records = [r for writer in writers for r in groups[writer]]
    prepared = [prepare(cv2.imread(str(ROOT/r['path'])), config['preprocessing']) for r in records]
    if not all(p.quality['usable'] for p in prepared):
        raise ValueError('training review found unusable selected input')
    features = adapter.encode_batch([p.canvas for p in prepared])
    mapping = dict(zip([r['path'] for r in records], features))
    rng = np.random.default_rng(20261219)
    rows = []
    for writer in writers:
        ref = groups[writer][0]
        positive = groups[writer][1:]
        negatives = [r for r in records if r['writer'] != writer]
        other = [negatives[i] for i in rng.choice(len(negatives), 3, replace=False)]
        for candidate in positive + other:
            similarity, _ = adapter.compare(mapping[ref['path']], mapping[candidate['path']])
            rows.append(dict(reference=ref['path'], candidate=candidate['path'], writer=writer,
                             candidate_writer=candidate['writer'], positive=writer==candidate['writer'], similarity=similarity))
    thresholds = json.loads((OUT/'thresholds.json').read_text())['models']['transfer']
    report = dict(purpose='post-run training-only descriptive diagnostic; no model or threshold changes',
                  sample='first four deduplicated files per each of 54 training writers; three repeats and three seeded random other-writer negatives per anchor',
                  pair_count=len(rows), score_distribution=distribution(rows),
                  operating_points={target: metrics(decide(rows, cut)) for target, cut in thresholds.items()},
                  comparability='training sample has no HOG-selected hard-negative stratum; differences from validation are descriptive, not an unbiased generalization estimate',
                  visual_review=dict(writers=selected, images=36, independent_human_shape_labels=False,
                                     findings='Broad repeated motifs visible within sampled writer groups. Some images show ruled lines, clipped strokes or weak ink. This limited review does not certify identity or all shape labels.'),
                  pairs=rows)
    (OUT/'training-diagnostic.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='pairs'}, indent=2))

if __name__ == '__main__':
    main()

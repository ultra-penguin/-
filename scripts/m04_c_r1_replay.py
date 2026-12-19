"""Replay saved candidate scores through unchanged search/NMS at predeclared cutoffs.
No image embeddings, training, new threshold fitting or latency benchmark occurs.
"""
import json
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from sigmatch.retrieval.pipeline import search
from sigmatch.retrieval.evaluation import evaluate_scene, summarize
from m04_c_r1_model import ROOT
from m04_c_r1_evaluate import OUT, MODELS, decide, paired_writer_bootstrap


class CachedMatcher:
    def __init__(self, name, candidates, cut):
        self.model_name = name
        self.adapter = SimpleNamespace(identity='saved-scores', encode_batch=True)
        self.config_identity = 'offline-replay'
        self.config = dict(thresholds={name: cut})
        self.candidates = candidates
        self.offset = 0
        self.cut = cut

    def compare_batch(self, ref, images):
        rows = self.candidates[self.offset:self.offset+len(images)]
        self.offset += len(images)
        return [{k:r[k] for k in ('similarity','decision')} for r in decide(rows, self.cut)]


def main():
    thresholds = json.loads((OUT/'thresholds.json').read_text())
    manifest = json.loads((ROOT/'datasets/m04_b/synthetic.manifest.json').read_text())
    scenes = {s['id']:s for s in manifest['scenes']}
    sources = {name: json.loads((OUT/f'{name}-evaluation.json').read_text()) for name in MODELS}
    outputs = {}
    for target in ('0.0','0.01','0.05'):
        models = {}
        for name in MODELS:
            saved = sources[name]
            rows = []
            for prediction, old in zip(saved['predictions'], saved['scenes']):
                if prediction['reasons'] or prediction['failures'] or prediction['unprocessed_count']:
                    raise ValueError('cannot replay incomplete search as complete')
                cut = thresholds['models'][name][target]
                candidates = prediction['candidates']
                cached = CachedMatcher(name, candidates, cut)
                proposals = dict(candidates=[{k:r[k] for k in ('id','bbox')} for r in candidates],
                                 reasons=[], generated_count=old['generated_count'], generation_ms=0.)
                # Search uses only the target's shape/slices; values never enter a real model.
                max_x = max(c['bbox'][0]+c['bbox'][2] for c in candidates)
                max_y = max(c['bbox'][1]+c['bbox'][3] for c in candidates)
                blank = np.zeros((max_y, max_x, 3), np.uint8)
                with patch('sigmatch.retrieval.pipeline.generate', return_value=proposals):
                    result = search(cached, SimpleNamespace(features=True), blank)
                evaluated = evaluate_scene(result, scenes[old['id']]['annotations'])
                evaluated.update(id=old['id'], total_ms=0.)
                rows.append(evaluated)
            summary = summarize(rows)
            # Do not misrepresent cached replay timings as real inference latency.
            summary = {k:v for k,v in summary.items() if '_ms' not in k}
            if target == '0.05':
                for key in ('tp','fp','fn','recall','precision','f1'):
                    if summary[key] != saved['summary']['retrieval'][key]:
                        raise ValueError('primary replay does not reproduce original search')
            models[name] = dict(summary=summary, scenes=rows)
        pairs = {name: decide(sources[name]['pairs'], thresholds['models'][name][target]) for name in MODELS}
        outputs[target] = dict(models=models, transfer_vs_signet=paired_writer_bootstrap(pairs['transfer'], pairs['signet']))
    result = dict(purpose='secondary predeclared operating points; cached scores replayed through unchanged pipeline',
                  primary_replay_exact=True, new_model_inferences=0, results=outputs,
                  limitation='No operating point is promoted based on this independent evaluation.')
    (OUT/'secondary-operating-points.json').write_text(json.dumps(result, indent=2)+'\n')
    for target, values in outputs.items():
        print(target, {name: v['summary'] for name,v in values['models'].items()}, values['transfer_vs_signet'])

if __name__ == '__main__':
    main()

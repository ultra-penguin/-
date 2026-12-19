"""Reproduce frozen evaluation without training or changing its policy."""
import contextlib
import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import m04_f_evaluate as evaluate


def main():
    root = evaluate.ROOT
    output = root / 'artifacts/m04_f'
    reproduced = {}
    with tempfile.TemporaryDirectory(prefix='m04-f-verify-') as directory:
        evaluate.OUT = Path(directory)
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate.main()
        for name in ('policy.json', 'comparison.json', 'comparison.csv', 'rankings.json'):
            reproduced[name] = (evaluate.OUT / name).read_bytes() == (output / name).read_bytes()
        assert all(reproduced.values()), reproduced
    preserved = {}
    for name, expected in json.loads((output / 'preservation.json').read_text()).items():
        current = (root / name).read_bytes()
        base = subprocess.check_output(['git', 'show', f'bff7653:{name}'], cwd=root)
        preserved[name] = current == base and hashlib.sha256(current).hexdigest() == expected['sha256']
    assert all(preserved.values()), preserved
    provenance = json.loads((output / 'provenance.json').read_text())
    assert all(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
               for name, digest in provenance.items())
    report = dict(base_commit='bff7653', frozen_outputs_byte_identical=reproduced,
                  preserved=preserved, source_provenance_verified=True,
                  training_runs=0, threshold_changes=0)
    (output / 'reverification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

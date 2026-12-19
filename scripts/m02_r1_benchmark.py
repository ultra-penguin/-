"""One measured pass per backend/version; historical baselines are read from git."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

python=sys.executable
for revision,label in [('b2204b4','m01'),('491c0b0','m02')]:
    with tempfile.TemporaryDirectory(prefix='sigmatch-r1-') as directory:
        root=Path(directory)
        names=subprocess.check_output(['git','ls-tree','-r','--name-only',revision,'src'],text=True).splitlines()
        for name in names:
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(subprocess.check_output(['git','show',f'{revision}:{name}']))
        subprocess.run([python,'-m','sigmatch.evaluation.evaluate','--manifest','data/m02_r1/holdout/manifest.json',
            '--output',f'artifacts/m02_r1/holdout_{label}','--backends','sift'],env={**os.environ,'PYTHONPATH':str(root/'src')},check=True)
for label,manifest in [('previous_evaluation','data/m02/evaluation/manifest.json'),('holdout_r1','data/m02_r1/holdout/manifest.json')]:
    subprocess.run([python,'-m','sigmatch.evaluation.evaluate','--manifest',manifest,'--output',f'artifacts/m02_r1/{label}',
        '--backends','sift'],env={**os.environ,'PYTHONPATH':'src'},check=True)

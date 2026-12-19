"""Explicit provisioning only. Never called by web inference; sends no user images."""
import hashlib
import json
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = '9f23129c55e308f8409741508107286dc61296abd3891953c3ae030bca4fb931'
DINO_REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--research-signet',action='store_true',help='비상업 연구용 조건을 확인한 경우에만 SigNet을 준비')
    args=parser.parse_args()
    directory=ROOT/'models';directory.mkdir(exist_ok=True)
    from huggingface_hub import snapshot_download
    snapshot_download('facebook/dinov2-small',revision=DINO_REVISION,local_dir=directory/'dinov2-small',
                      allow_patterns=['config.json','model.safetensors','preprocessor_config.json','README.md'])
    if args.research_signet:
        import gdown
        source=directory/'signet.pth'
        if not source.exists():
            gdown.download(id='1l8NFdxSvQSLb2QTv71E6bKcTgvShKPpx',output=str(source))
        if hashlib.sha256(source.read_bytes()).hexdigest()!=SOURCE_SHA:
            raise ValueError('official SigNet checkpoint checksum mismatch')
        # Official historical checkpoint uses a pre-1.6 pickle format. Only this pinned source is converted.
        import torch
        from safetensors.torch import save_file
        state=torch.load(source,map_location='cpu',weights_only=False)[0]
        save_file({key:value.contiguous() for key,value in state.items()},directory/'signet.safetensors')
    config=json.loads((ROOT/'src/sigmatch/similarity/default.json').read_text())
    paths={'dinov2':directory/'dinov2-small/model.safetensors','signet':directory/'signet.safetensors'}
    for name,path in paths.items():
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()!=config['models'][name]['sha256']:
            raise ValueError(f'{name} converted/downloaded checkpoint checksum mismatch')
    print('로컬 가중치 준비 및 해시 검증 완료')


if __name__=='__main__':main()

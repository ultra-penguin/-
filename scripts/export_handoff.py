"""Export tracked text only, without Git history, image pixels or model binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {'.py', '.md', '.json', '.csv', '.txt', '.toml', '.html', '.js', '.css', '.log'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('출력 디렉터리가 이미 존재합니다.')
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    kept, omitted = {}, []
    for name in filter(None, paths):
        source = ROOT / name
        if (source.is_symlink() or Path(name).parts[0] in ('data', 'models') or
                (source.suffix not in TEXT_SUFFIXES and name != '.gitignore')):
            omitted.append(name)
            continue
        raw = source.read_bytes()
        raw.decode('utf-8')
        if b'\0' in raw:
            raise ValueError(f'텍스트가 아닌 파일: {name}')
        kept[name] = hashlib.sha256(raw).hexdigest()
    output.mkdir(parents=True)
    for name in kept:
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    report = dict(source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
                  policy='tracked UTF-8 text only; no data/models, symlinks, images, weights or Git history',
                  files_sha256=kept, omitted=omitted)
    path = output / 'artifacts/handoff/export-manifest.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(output=str(output), included_count=len(kept), omitted=omitted), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

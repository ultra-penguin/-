"""Read-only M04-E source verification; never converts writer IDs into shape truth."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
from sigmatch.similarity.engine import load_config
from sigmatch.similarity.preprocess import prepare

ROOT = Path(__file__).resolve().parents[1]
BASE = '2d2ffff5e8c3a1abbfd379ec7449ac0857e5c17e'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def split_summary(rows):
    return {split: dict(images=len(group), writers=len({r['writer_id'] for r in group}))
            for split in ('train', 'validation', 'test')
            for group in [[r for r in rows if r['split'] == split]]}


def leakage(rows):
    result = {}
    for key in ('writer_id', 'source_id', 'sha256', 'pixel_sha256'):
        groups = defaultdict(set)
        for row in rows:
            groups[row[key]].add(row['split'])
        result[key] = sum(len(splits) > 1 for splits in groups.values())
    if any(result.values()):
        raise ValueError('Cross-split source leakage: ' + str(result))
    return result


def audit(data_root):
    # Preserve the entire approved baseline, including original CRLF evaluation CSVs.
    files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', BASE], cwd=ROOT,
                                    text=True).splitlines()
    preserved = {}
    for name in files:
        original = subprocess.check_output(['git', 'show', f'{BASE}:{name}'], cwd=ROOT)
        digest = hashlib.sha256(original).hexdigest()
        if sha(ROOT / name) != digest:
            raise ValueError('Baseline modified: ' + name)
        preserved[name] = digest
    if any(Path(name).suffix.lower() in {'.png', '.jpg', '.jpeg', '.rar', '.zip', '.pth'}
           or name.startswith(('data/', 'models/')) for name in files):
        raise ValueError('Unexpected image/archive in approved snapshot')

    source = read(ROOT / 'artifacts/m04_d/sources.json')
    previous = read(ROOT / 'datasets/m04_c/manifest.json')
    for name, expected in [('m04_a/1-100.rar', previous['archive_sha256']),
                           ('m04_d/401-420.rar', source['sha256'])]:
        if sha(data_root / name) != expected:
            raise ValueError('Archive differs from pinned local checksum: ' + name)

    records = read(ROOT / 'datasets/m04_d/manifest.json')['records']
    if len(records) != 3600:
        raise ValueError('Unexpected source population')
    preprocessing = load_config()['preprocessing']
    new_quality = {}
    for record in records:
        relative = Path(record['path'])
        if relative.parts[0] != 'data':
            raise ValueError('Unexpected source path')
        path = data_root.joinpath(*relative.parts[1:])
        if path.parent.name != f'a_({record["original_writer"]})':
            raise ValueError('Writer-directory label mismatch')
        if record['writer_id'] != 'mendeley-v1:' + record['original_writer']:
            raise ValueError('Writer identity mismatch')
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or sha(path) != record['sha256']:
            raise ValueError('Source file verification failed: ' + str(relative))
        digest = hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest()
        if digest != record['pixel_sha256']:
            raise ValueError('Decoded pixel mismatch: ' + str(relative))
        if record['license'] != 'CC-BY-4.0':
            raise ValueError('Unexpected source license')
        if int(record['original_writer']) > 100 and not record['quarantined'] and not record['duplicate']:
            new_quality[record['path']] = prepare(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), preprocessing).quality

    retained = [r for r in records if not r['quarantined'] and not r['duplicate']]
    new = [r for r in retained if int(r['original_writer']) > 100]
    old = [r for r in retained if int(r['original_writer']) <= 100]
    overlap = len({r['pixel_sha256'] for r in new} & {r['pixel_sha256'] for r in old})
    if overlap or len(new) != 552 or len({r['writer_id'] for r in new}) != 20:
        raise ValueError('Unexpected new dataset or overlap')
    split_overlap = leakage(retained)
    legacy = read(ROOT / 'datasets/m04_c_r1/manifest.json')['selected_training_files']
    indexed = {r['path']: r for r in retained}
    for record in legacy:
        if record['path'] not in indexed or indexed[record['path']]['split'] != 'train':
            raise ValueError('Previously selected training record no longer eligible')
        if sha(data_root / Path(record['path']).relative_to('data')) != record['sha256']:
            raise ValueError('Previously selected training checksum mismatch')

    scenes = read(ROOT / 'datasets/m04_d/crops.json')
    crops = [candidate for scene in scenes for candidate in scene['candidates']]
    hard = read(ROOT / 'artifacts/m04_d/hard_negative_review.json')
    if len(crops) != 1824 or len(hard) != 65:
        raise ValueError('Excluded queue changed; review PM decision against new version')
    collection_status = Counter(read(path).get('review_status', 'unknown')
                                for path in (data_root / 'm04_d/consented').glob('*/record.json'))
    if collection_status.get('approved', 0):
        raise ValueError('New approved collection data found; audit it before declaring labels unavailable')
    # Both queues are excluded regardless of their current label values.
    shape_approved = [r for r in new if r.get('shape_review_status') == 'approved'
                      and r.get('shape_id') and r.get('shape_reviewer')]
    reasons = []
    if not shape_approved:
        reasons.append('New writer labels are verified, but no reviewed cross-image shape labels exist.')
    reasons.append('No verified shape hard negatives outside the excluded 65-pair queue were found.')
    reasons.append('No reviewed shape pair ground truth is supplied for validation and independent evaluation.')

    manifest = dict(base_commit=BASE, attribution=source,
                    label_scope='Source writer labels verified; no automatic cross-image shape positives or negatives.',
                    new_source_verified=new,
                    new_preprocessing_quality=new_quality,
                    previously_selected_training_files=legacy,
                    supervised_shape_training_selection=[],
                    exclusions=dict(candidate_crops=[r['path'] for r in crops], hard_negative_pairs=hard))
    report = dict(base_commit=BASE, source_files_verified=len(records), archives_verified=2,
                  decoded_pixel_hash_policy='SHA-256(grayscale pixels + encoded shape), as in M04-D',
                  new_source=dict(images=len(new), writers=20, splits=split_summary(new),
                                  review_status=dict(Counter(r['review_status'] for r in new))),
                  retained_existing=dict(images=len(old), splits=split_summary(old)),
                  previously_selected_training_images=len(legacy),
                  old_new_retained_pixel_overlap=overlap, cross_split_overlap=split_overlap,
                  excluded=dict(candidate_crops=len(crops), unreviewed_shape_pairs=len(hard)),
                  verified_new_shape_label_images=len(shape_approved),
                  new_preprocessing_usable_images=sum(q['usable'] for q in new_quality.values()),
                  collection_review_status=dict(collection_status),
                  source_label_usable_for='Writer-disjoint grouping, provenance; same-image augmentation positives with quality checks.',
                  not_established='Cross-image same-shape positives, verified shape hard negatives, shape evaluation truth.',
                  training_gate=dict(ready=False, reasons=reasons, actual_photos_required_for_this_gate=False),
                  training_runs=0, new_evaluation_runs=0,
                  limitations=['Publisher checksums unavailable; archives checked against locally pinned M04-D hashes.',
                               'Grayscale hash preserves M04-D policy; no perceptual near-duplicate certification.',
                               'Public writer-directory labels do not independently authenticate identity or shape.',
                               'New independent-test allocation contains only one writer; robust new-writer FPR coverage is limited.'])
    return manifest, report, dict(base_commit=BASE, verified_files=len(preserved), sha256=preserved)


def main():
    parser = argparse.ArgumentParser(description='M04-E 읽기 전용 데이터·보존 감사')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    manifest, report, preservation = audit(args.data_root.resolve())
    out = ROOT / 'artifacts/m04_e'
    dataset = ROOT / 'datasets/m04_e'
    out.mkdir(parents=True, exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)
    for path, value in [(out / 'audit.json', report), (out / 'preservation.json', preservation),
                        (dataset / 'source_verified_manifest.json', manifest)]:
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

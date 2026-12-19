"""Generate reproducible FP diagnostics and measured comparison report."""
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.core.config import Config
from sigmatch.verification.strokes import compare
from sigmatch.evaluation.metrics import summarize

out = Path('artifacts/m02/analysis'); out.mkdir(parents=True,exist_ok=True)
old = json.loads(Path('artifacts/evaluation/results.json').read_text())['backends']['sift']
legacy = json.loads(Path('artifacts/m02/legacy/results.json').read_text())['backends']['sift']
lines = ['# M02 정밀 서명 검증 보고서','',
'기준: `b2204b4`. 모든 데이터는 절차적으로 생성한 합성 데이터이며 실제 촬영은 0건이다. 상용 정확도를 입증하지 않는다.',
'', '## 구현 및 정책', '',
'21px morphological closing으로 배경을 추정하고 나눗셈 정규화 후 Otsu 및 3px 미만 연결요소 제거로 획을 추출한다. Homography 역정렬 후 기존 2.5px 일치도에 1.25px 정밀 Precision/Recall, 양방향 거리 평균의 최댓값, 6×6 국소 최저 일치도를 추가했다. 평균이 높아도 국소 누락·추가를 거부한다. Skeleton은 이중선과 저해상도 분기 불안정성 때문에 채택하지 않았다.',
'',
'`MATCH`는 모든 검증 통과, `NO_MATCH`는 기하 및 품질 검증 통과 후 구조 불일치, `UNCERTAIN`은 특징점·정렬·품질 근거 부족이다. 가림과 실제 누락을 단일 이미지로 완전히 구분할 수 없다. `matched`는 MATCH에만 true이며 기존 polygon/CLI 계약을 유지한다. `decision_reasons`와 상세 metrics를 추가했다. 임계값은 configs/*.json에 보관한다. SIFT 기본 및 선택적 LightGlue 경로를 유지했으며 이번 측정은 CPU SIFT만 실행했다.',
'', '## 기존 오탐 원인과 Before/After', '']
for row in old['rows']:
    if row['positive'] or not row['result']['matched']: continue
    cid = row['id']; after = next(r for r in legacy['rows'] if r['id']==cid)['result']
    root=Path('data/synthetic'); ref=cv2.imread(str(root/row['reference']),0); target=cv2.imread(str(root/row['target']),0)
    H=np.array(row['result']['homography']); metrics,_,diag=compare(ref,target,H,Config().verification)
    sift=cv2.SIFT_create(nfeatures=2048,contrastThreshold=.0066667)
    ka,da=sift.detectAndCompute(ref,None); kb,db=sift.detectAndCompute(target,None)
    pairs=[m for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance<.75*n.distance]
    src=np.float32([ka[m.queryIdx].pt for m in pairs]); dst=np.float32([kb[m.trainIdx].pt for m in pairs])
    _, mask=cv2.findHomography(src,dst,cv2.RANSAC,3)
    matches=cv2.drawMatches(ref,ka,target,kb,pairs,None,matchesMask=mask.ravel().tolist(),flags=2)
    cv2.imwrite(str(out/(cid+'_matches.png')),matches)
    diff=np.full((*ref.shape,3),255,np.uint8)
    diff[diag['reference_mask'] & diag['target_mask']]=(0,0,0)
    diff[diag['missing']]=(0,0,255); diff[diag['extra']]=(255,0,0)
    panels=[]
    for label,im in [('REFERENCE',ref),('TARGET',target),('ALIGNED',diag['aligned']),('MISSING RED / EXTRA BLUE',diff)]:
        im=cv2.resize(im,(480,200)); im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR) if im.ndim==2 else im
        im=cv2.copyMakeBorder(im,30,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255))
        cv2.putText(im,label,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1); panels.append(im)
    cv2.imwrite(str(out/(cid+'.png')),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    m=row['result']['metrics']
    lines += [f"### {cid}",'',f"M01 MATCH → M02 {after['decision']}. Inliers {m['inliers']}, hull {m['hull_coverage']:.3f}, grid {m['grid_coverage']:.3f}; 기존 Precision/Recall {m['stroke_precision']:.3f}/{m['stroke_recall']:.3f}. 정밀 Precision/Recall {metrics['exact_precision']:.3f}/{metrics['exact_recall']:.3f}, 국소 최솟값 {metrics['local_min_agreement']:.3f}, Chamfer {metrics['chamfer_px']:.3f}px.",
    '앞부분과 밑줄이 보존되어 특징점과 Homography가 넓게 분포한다. 나머지 반복 루프의 교체로 누락·추가 획이 함께 발생하지만 기존 거리 허용치와 전역 평균 임계값을 통과했다. 정렬 자체의 실패보다 부분 공통 구조를 전체 동일성으로 승인한 것이 원인이다.',
    f"![기준·검사·정렬·차이](../artifacts/m02/analysis/{cid}.png)",f"![RANSAC 일치 특징점](../artifacts/m02/analysis/{cid}_matches.png)",'']
base=json.loads(Path('artifacts/m02/baseline/results.json').read_text())['backends']['sift']
ev=json.loads(Path('artifacts/m02/evaluation/results.json').read_text())['backends']['sift']
lines += ['## 평가 설계','',
'M01 42건은 생성기를 변경하지 않고 그대로 재생성했다. 추가 조정용 36건(seed 4101–4103), 독립 평가 36건(seed 8201–8203)은 원본 seed가 분리되며 원본 변형은 split을 넘지 않는다. 설정은 조정용 평가 후 고정했고 독립 평가로 재조정하지 않았다. 누락·추가·유사·부분·손글씨·영역 일치 음성과 원근·조명·그림자·저해상도·압축·문서 간섭 양성을 포함한다. 각 split에 양성 18, 음성 18건. 음성은 모두 hard negative로 집계한다. 독립 데이터도 같은 생성기 계열이므로 현실 도메인 독립성을 뜻하지 않는다.',
'', '## 측정 비교','',
'같은 데이터에 원본 M01 코드와 M02를 실행했다. warmup 1회, 측정 1회, 참조 캐시 사용, I/O 제외. 기존 42건 M01 수치는 보존된 M01 결과이며 CPU 시간은 당시 환경이다. 독립 36건 M01은 이번 환경에서 재실행했다. UNCERTAIN 양성도 FN에 포함한다.','',
'| 데이터 / 버전 | P | R | F1 | FP | FN | Hard negative FPR | UNCERTAIN | 양성 IoU 전체/승인 | CPU 평균 ms |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for label,backend in [('기존42 M01',old),('기존42 M02',legacy),('독립36 M01',base),('독립36 M02',ev)]:
    s=summarize(backend['rows']); u=s['uncertain_rate']
    us=f'{u:.1%}' if 'M02' in label else '미지원'
    lines += [f"| {label} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['fp']} | {s['fn']} | {s['hard_negative_false_positive_rate']:.1%} | {us} | {s['mean_iou_all_positives']:.3f}/{s['mean_iou_accepted_positives']:.3f} | {s['cpu_ms_mean']:.1f} |"]
lines += ['', '## 실패 및 승인 기준 판단','']
for label,b in [('기존42',legacy),('독립36',ev)]:
    lines += [f"{label} UNCERTAIN 양성: {summarize(b['rows'])['uncertain_positive_ids'] or '없음'}."]
    for r in b['rows']:
        if r['positive'] and not r['result']['matched']:
            lines += [f"- {r['id']}: {r['result']['decision']}, {', '.join(r['result']['decision_reasons'])}"]
lines += ['',
'기존 오탐 3건 MATCH 제거는 달성했으나 Recall 유지 기준은 미달이다. 인쇄선이 추가 획으로 인식되는 양성과 흐림 경계의 정밀 마스크 차이가 주요 원인이다. 조명 정규화는 완만한 그림자에 유효하지만 실제 촬영, 가림, 복잡한 인쇄 배경을 검증하지 못했다. 임계값 완화로 수치를 보정하지 않았다.',
'', '## 검증 및 재현','',
'핵심 pytest 16개 통과. `PYTHONPATH=src .venv/bin/python scripts/m02_dataset.py`로 데이터 생성 후 `python -m sigmatch.evaluation.evaluate --manifest data/m02/evaluation/manifest.json --output artifacts/m02/evaluation --backends sift` 실행. `scripts/m02_report.py`가 시각화와 보고서를 생성한다. 결과 JSON에 환경·설정·개별 근거·해시가 포함된다.',
'', '## M03 제안 (미착수)','',
'실제 촬영 원본 단위 분리 데이터 확보, 인쇄선과 실제 추가 획을 구분하는 문서 맥락 처리, 가림과 누락을 구분할 추가 관측, 해상도별 허용치 검증이 필요하다. PM 승인 대기하며 M03 작업은 진행하지 않는다.']
Path('docs/M02_REPORT.md').write_text('\n'.join(lines)+'\n')

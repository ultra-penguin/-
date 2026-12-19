"""Build R1 failure diagnostics and report from measured results, without rerunning inference."""
import json
from pathlib import Path
import cv2
import numpy as np
from sigmatch.core.config import Config
from sigmatch.evaluation.metrics import summarize
from sigmatch.verification.strokes import compare, normalized_mask


def load(path):
    return json.loads(Path(path).read_text())['backends']['sift']

m01=load('artifacts/evaluation/results.json')
m02=load('artifacts/m02/legacy/results.json')
r1=load('artifacts/m02_r1/legacy/results.json')
p01=load('artifacts/m02/baseline/results.json')
p02=load('artifacts/m02/evaluation/results.json')
p1=load('artifacts/m02_r1/previous_evaluation/results.json')
h01=load('artifacts/m02_r1/holdout_m01/results.json')
h02=load('artifacts/m02_r1/holdout_m02/results.json')
h1=load('artifacts/m02_r1/holdout_r1/results.json')
out=Path('artifacts/m02_r1/analysis');out.mkdir(parents=True,exist_ok=True)
lines=['# M02-R1 Recall Recovery','',
'기준 커밋 `491c0b0`. SIFT CPU 검증만 실행했으며 선택적 LightGlue 구조와 CLI/JSON 계약 및 3단계 정책은 유지한다. 모든 데이터는 합성이며 실제 촬영은 0건이다.',
'', '## 원인과 변경','',
'전체 Precision/Recall·F1·Chamfer·국소 일치 임계값 및 거리 허용치는 M02와 동일하다. M01 결과를 승인 우회로로 사용하지 않는다. 변경은 검증 모듈의 배경 픽셀 분리와 국소 창 구성에 한정한다.',
'',
'문서 사례는 인쇄선과 인쇄 문자가 기준 펜보다 밝은데도 Otsu 이진화에 함께 포함되었다. 기준 펜의 정규화 대비 중앙값을 구하고, 그 대비의 70% 미만인 후보 픽셀을 배경 후보로 분리한다. 기준 획에서 기존 거리 허용치 2.5px 이내 픽셀은 보호하여 흐림으로 밝아진 펜 가장자리의 소실을 막는다. 픽셀을 새로 생성하거나 누락 획을 채우지 않는다. 제거 픽셀 수는 `background_ink_pixels_removed`로 반환한다.',
'',
'흐림 사례는 국소 셀 경계의 작은 획 끝이 최저 점수를 지배했다. 6×6 영역 각각을 셀 너비/높이의 25%만큼 양쪽으로 확장해 겹친 창에서 비교한다. 양방향 거리와 최저 국소 점수 조건을 유지하므로 넓은 구조 불일치는 계속 거부한다. 새 설정도 두 백엔드 설정 파일에서 관리한다.',
'', '## M01 MATCH → M02 비승인 양성 전수 분석','',
'기존42에서 4건, 이전 독립36에서 3건이다. 모두 M02 NO_MATCH이며 UNCERTAIN 양성은 0건이다. 아래 표의 재투영 p90은 특징점 기반 오차이며 실제 정렬 오차의 완전한 측정은 아니다. 코너 RMS는 합성 정답 사각형과 예측의 차이이다.',
'',
'| 사례 | M02 거부 단계 | 재투영 p90 / 코너 RMS px | M02 전체 F1 / 정밀 Recall | 국소 M02 → R1 | R1 결과 / 배경 제거 px |',
'|---|---|---:|---:|---:|---|']
failures=[]
for before01,before02,after,root in [(m01,m02,r1,Path('data/synthetic')),(p01,p02,p1,Path('data/m02/evaluation'))]:
    prior={r['id']:r for r in before01['rows']}; current={r['id']:r for r in after['rows']}
    for r in before02['rows']:
        if not (r['positive'] and prior[r['id']]['result']['matched'] and not r['result']['matched']):continue
        cid=r['id'];b=r['result'];a=current[cid]['result'];bm=b['metrics'];am=a['metrics']
        rms=float(np.sqrt(np.mean(np.sum((np.array(b['candidate_polygon'])-np.array(r['polygon']))**2,axis=1))))
        lines.append(f"| {cid} | {', '.join(b['rejection_reasons'])} | {bm['reprojection_p90_px']:.3f} / {rms:.3f} | {bm['stroke_f1']:.3f} / {bm['exact_recall']:.4f} | {bm['local_min_agreement']:.3f} → {am['local_min_agreement']:.3f} | {a['decision']} / {am['background_ink_pixels_removed']} |")
        cause=('흐림에 의한 획 두께 증가와 작은 셀의 경계 민감도. 전체 F1=1이고 정밀 Recall도 거의 1이므로 전처리 획 손실이나 큰 정렬 실패보다 국소 최솟값의 과민성이 원인이다.' if 'blur' in cid else
               '정밀 Recall=1이므로 기준 획 손실이 거부 원인이 아니다. 인쇄 문자/선이 추가 획으로 남아 국소 점수 0과 큰 Chamfer를 유발했다. 작은 재투영 오차에서도 발생하므로 Homography 보정은 추가하지 않았다.')
        failures.append(f'- **{cid}**: {cause} R1 {a["decision"]}.')
        ref=cv2.imread(str(root/r['reference']),0);tar=cv2.imread(str(root/r['target']),0)
        _,_,d=compare(ref,tar,np.array(a['homography']),Config().verification)
        panels=[]
        for label,img in [('REFERENCE',ref),('ALIGNED',d['aligned']),('M02 RAW MASK',np.uint8(normalized_mask(d['aligned']))*255),('R1 MASK',np.uint8(d['target_mask'])*255)]:
            img=cv2.resize(img,(480,200));img=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
            img=cv2.copyMakeBorder(img,30,0,0,0,cv2.BORDER_CONSTANT,value=(255,255,255));cv2.putText(img,label,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1);panels.append(img)
        cv2.imwrite(str(out/(cid+'.png')),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
lines += ['',*failures,'','시각화: [사례별 전처리 Before/After](../artifacts/m02_r1/analysis). 동일 정렬에서 raw mask와 정제 mask를 비교하며 검정 배경의 흰 픽셀이 획이다.',
'', '## 데이터 구분과 평가 방법','',
'기존 M01 42건은 제거 없이 유지했다. M02 당시 오탐 방지 대상은 기존 유사 서명 3건과 이전 독립36에서 M01이 승인했던 음성 9건으로 별도 집계한다. M02 자체 FP는 0이었다. 이전 독립36은 이번 원인 분석에 사용하여 더 이상 미사용 독립 데이터로 부르지 않는다. 조정용36도 개발 데이터이며 Holdout에 포함하지 않는다.',
'',
'새 Holdout은 원본 seed 19301–19304의 64건(양성32/음성32)이다. 이전 seed와 중복되지 않으며 모든 변형은 원본 단위로 같은 split에 둔다. 원근·회전·흐림·문서·그림자·저해상도·압축·획 두께 변화 양성과 유사·누락·추가·부분·손글씨·어두운 직선·희미한 직선 음성을 포함한다. 최종 정책을 고정한 후 각 버전을 한 번 평가했으며 Holdout 결과로 재조정하지 않았다. 같은 합성 생성기 계열이므로 현실 도메인의 독립성을 뜻하지 않는다.',
'',
'원본 M01 및 M02 코드는 git에서 임시 폴더로 읽어 새 Holdout에서 실행했다. 백엔드별 warmup 1회와 측정 1회, 참조 캐시 사용, CPU 단일 스레드, I/O 제외. 기존 M01/M02 비교는 보존된 결과를 사용하므로 시점·시스템 부하 차이가 있으며 시간 변화의 유의성을 주장하지 않는다. UNCERTAIN 양성도 FN에 포함한다.',
'', '## 성능 비교','',
'| 데이터 | 버전 | P | R | F1 | FP | FN | UNCERTAIN 수/비율 | 양성 UNCERTAIN | CPU 평균/p95 ms |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for dataset,versions in [('기존42',[m01,m02,r1]),('이전 독립36 (재사용)',[p01,p02,p1]),('신규 Holdout64',[h01,h02,h1])]:
    for version,b in zip(['M01','M02','M02-R1'],versions):
        s=summarize(b['rows']);u=f"{s['uncertain_count']}/{s['uncertain_rate']:.1%}" if version!='M01' else '미지원'
        lines.append(f"| {dataset} | {version} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | {s['fp']} | {s['fn']} | {u} | {len(s['uncertain_positive_ids'])} | {s['cpu_ms_mean']:.1f}/{s['cpu_ms_p95']:.1f} |")
lines += ['', '## 오탐 회귀 집합','']
for label,old,after in [('기존 유사서명',m01,r1),('이전 독립 음성',p01,p1)]:
    ids={r['id'] for r in old['rows'] if not r['positive'] and r['result']['matched']}
    rows=[r for r in after['rows'] if r['id'] in ids]
    lines.append(f"- {label}: {len(ids)}건, R1 MATCH {sum(r['result']['matched'] for r in rows)}건. 대상: {', '.join(sorted(ids))}.")
lines += ['', '## 신규 Holdout 오탐·미탐 전수 및 한계','']
for b,label in [(h1,'M02-R1')]:
    for r in b['rows']:
        if r['result']['matched'] != r['positive']:
            result=r['result']; lines.append(f"- {r['id']}: 정답 {'양성' if r['positive'] else '음성'}, {result['decision']}, 근거 {', '.join(result['decision_reasons'])}.")
lines += ['',
"19301_dark_line은 R1에서 새로 발생한 오탐이다. 배경 제거는 0px이고 정밀 Precision 0.952 및 Chamfer 0.675px는 이미 통과했으나 국소 창 확장으로 최솟값이 0.511에서 0.757로 올라 0.72를 넘었다. 작은 추가 직선이 주변 정상 획에 희석된 것으로, 국소 안정성 개선과 국소 차이 감지 사이의 부작용이다. 기존 오탐 집합 재발 목표는 충족했지만 새 Holdout의 FP는 4→5건으로 늘어 전체 오탐 성능 유지에는 한계가 있다.",
'',
"faint_line 4건은 모두 M02에서도 이미 MATCH였다. Otsu 단계에서 희미한 추가 획이 획 마스크에 포함되지 않았고, R1 추가 배경 제거 수는 0px이다. 이번 대비 분리의 신규 부작용으로 단정할 수 없지만 같은 종류의 광학적 모호성은 남는다.",
'',
"19303_blur는 R1에서도 정밀 Precision 0.850 및 국소 최솟값 0.508로 거부되었다(각 기준 0.90/0.72). 정밀 Recall 0.961로 누락보다 흐린 획의 두께·위치 변동이 주요 문제다. 해당 양성을 UNCERTAIN으로 바꾸어 미탐을 숨기지 않았다.",
'',
'희미한 추가 직선은 밝은 인쇄물과 광학적으로 유사하여 배경 분리가 실제 추가 획까지 제거할 수 있다. 두께·흐림 변형도 정렬된 획의 경계를 바꾸므로 모든 촬영 변형에서 회복을 보장하지 않는다. 가림과 실제 누락 구분 및 실촬영 검증은 여전히 미해결이다. Holdout에서 확인한 실패를 숨기거나 임계값을 재조정하지 않았다.',
'', '## 검증 및 재현','',
'핵심 pytest 18개 통과. CLI에서 MATCH/NO_MATCH/UNCERTAIN 및 기존 위치 시각화 계약 유지. `scripts/m02_r1_holdout.py`로 고정 Holdout 생성, `scripts/m02_r1_benchmark.py`로 세 버전 Holdout 및 이전 독립36 재평가, `scripts/m02_r1_report.py`로 보고서 생성. 기존42는 기존 evaluate 명령으로 `artifacts/m02_r1/legacy`에 평가한다. 각 results.json에 환경·설정·시점별 원시 판정·시간을 기록했다.',
'', '## 승인 상태','',
'기존42 Recall 100%로 95% 목표를 충족하며 기존 오탐 대상 MATCH 재발은 0건이다. 신규 Holdout의 잔여 실패는 위에 전수 기록했다. 상용 정확도 승인을 의미하지 않는다. 로컬 커밋 후 PM 승인 대기하며 M03은 진행하지 않는다.']
Path('docs/M02_R1_REPORT.md').write_text('\n'.join(lines)+'\n')

'use strict';
const $ = id => document.getElementById(id);
let busy = false, results = {}, current = null;
const urls = {};
const reasons = {
 geometry_and_full_stroke_agreement:'기하 검증과 전체 획 비교를 통과했습니다.',
 insufficient_reference_ink:'기준 획 정보 부족', insufficient_matches:'특징점 매칭이 부족해 후보를 생성하지 못했습니다.',
 homography_failed:'안정적인 정렬 변환을 구하지 못했습니다.',
 insufficient_inliers:'Inlier 수 부족', low_inlier_ratio:'Inlier 비율 부족',
 poor_spatial_hull_coverage:'매칭 영역의 공간 분포 부족',poor_spatial_grid_coverage:'매칭 격자 분포 부족',
 high_reprojection_error:'재투영 오차 초과',invalid_projection:'유효하지 않은 투영',
 nonconvex_or_reflected_projection:'비볼록 또는 반전 투영', projected_area_out_of_range:'후보 면적 범위 초과',
 extreme_edge_ratio:'후보 변형 비율 초과',projection_outside_image:'후보가 사진 경계를 벗어남',
 stroke_precision_too_low:'획 정밀도 부족',stroke_recall_too_low:'획 재현율 부족',stroke_f1_too_low:'획 유사도 부족',
 exact_precision_too_low:'정밀 비교에서 추가 획 검출',exact_recall_too_low:'정밀 비교에서 누락 획 검출',
 local_stroke_mismatch:'국소 영역의 획 불일치',chamfer_too_high:'획 간 거리 초과',
 insufficient_alignment_overlap:'정렬 유효 영역 부족',insufficient_image_quality:'후보 크기 또는 대비 부족'
};
function image(id, src) {const img=$(id); img.hidden=!src; if(src) img.src=src; else img.removeAttribute('src'); const empty=img.parentElement.querySelector('span'); if(empty) empty.hidden=!!src;}
function controls(){ $('search').disabled=busy||!$('reference').files.length||!$('target').files.length||!roi; ['reference','target','backend','reset','clear-target','roi-rotate','roi-restore','roi-x','roi-y','roi-width','roi-height'].forEach(id=>$(id).disabled=busy); $('export').disabled=busy||!current; }
function clearResult(){current=null;results={};$('decision').textContent='검사 대기';$('decision').className='decision';$('time').textContent='';$('reason').textContent='이미지를 선택한 후 서명 검색을 실행하세요.';$('overlay').replaceChildren();$('location-note').textContent='검출 위치는 검색 후 표시됩니다.';['candidate','aligned-reference','aligned-candidate','stroke-difference'].forEach(id=>image(id,null));$('diagnostic-summary').textContent='검색 후 제공';$('diagnostic-content').textContent='엔진이 제공한 지표만 표시합니다.';$('error').hidden=true;$('save-status').textContent='';$('expected').value='';$('notes').value='';controls();}
for (const key of ['reference','target']) $(key).addEventListener('change',()=>{
 clearResult(); if(urls[key]) URL.revokeObjectURL(urls[key]);const file=$(key).files[0];$(key+'-name').textContent=file?file.name:'선택된 파일 없음';
 urls[key]=file?URL.createObjectURL(file):null;
 if(key==='reference'){loadROI(urls[key]);image('reference-preview',urls[key]);$('reference-empty').hidden=!!file;}
 else {image('target-preview',urls[key]);$('image-stage').hidden=!file;$('photo-empty').hidden=!!file;}
 $('progress').textContent='이미지 선택 후 검색할 수 있습니다.';controls();
});
$('clear-target').onclick=()=>{$('target').value='';$('target').dispatchEvent(new Event('change'));};
$('reset').onclick=()=>{for(const key of ['reference','target']){$(key).value='';$(key).dispatchEvent(new Event('change'));}$('progress').textContent='이미지 두 장을 선택하세요.';};
$('backend').onchange=()=>{clearDisplayOnly();controls();};
function clearDisplayOnly(){current=null;$('decision').textContent='재검색 필요';$('decision').className='decision';$('reason').textContent='선택한 백엔드로 검색하세요.';$('overlay').replaceChildren();$('time').textContent='';['candidate','aligned-reference','aligned-candidate','stroke-difference'].forEach(id=>image(id,null));$('location-note').textContent='선택한 백엔드 검색 후 표시됩니다.';$('diagnostic-summary').textContent='재검색 필요';$('diagnostic-content').replaceChildren();}
function diagnostics(r){
 const root=$('diagnostic-content');root.replaceChildren();const table=document.createElement('table');const caption=document.createElement('caption');caption.textContent='Core의 원본 지표';table.append(caption);
 const labels={matches:'특징점 매칭 수',reference_keypoints:'기준 특징점',target_keypoints:'대상 특징점',inliers:'Inlier 수',inlier_ratio:'Inlier 비율',stroke_f1:'획 유사도 · F1',local_min_agreement:'국소 영역 최소 일치도'};
 for(const [key,value] of Object.entries(r.metrics)){const tr=document.createElement('tr');for(const val of [labels[key]||key,typeof value==='number'?(Number.isInteger(value)?String(value):value.toFixed(5)):String(value)]){const td=document.createElement('td');td.textContent=val;tr.append(td);}table.append(tr);}root.append(table);
 const geometry=document.createElement('p'); geometry.textContent='기하 검증: '+('stroke_f1' in r.metrics?'통과 · 획 비교 실행':r.homography?'거부 · 획 비교 미실행':'변환 미생성');root.prepend(geometry);
 const rejection=document.createElement('p');rejection.textContent='거부된 검증 단계: '+(r.rejection_reasons.map(x=>`${reasons[x]||x} (${x})`).join(', ')||'없음');root.append(rejection);
 const pre=document.createElement('pre');pre.textContent=JSON.stringify({timings_ms:r.timings_ms,homography:r.homography,candidate_polygon:r.candidate_polygon},null,2);root.append(pre);
 $('diagnostic-summary').textContent=`매칭 ${r.metrics.matches} · Inlier ${r.metrics.inliers??'미제공'}`;
}
$('match-form').onsubmit=async event=>{
 event.preventDefault();if(busy)return;clearDisplayOnly();$('decision').textContent='분석 중';$('reason').textContent='선택한 백엔드로 추론하고 있습니다.';busy=true;controls();$('error').hidden=true;$('progress').textContent=$('backend').value==='sift'?'SIFT 추론 중…':'선택 모델 로드 및 추론 중… 첫 실행은 가중치 준비 시간이 필요할 수 있습니다.';$('match-form').setAttribute('aria-busy','true');
 try{const form=new FormData();for(const key of ['reference','target'])form.append(key,$(key).files[0]);form.append('backend',$('backend').value);if(roi)form.append('reference_edit',JSON.stringify(roi));
 const response=await fetch('/api/match',{method:'POST',body:form});const data=await response.json();if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:'입력을 확인하고 다시 검색하세요.');
 current=data;results[data.result.backend]=data;const r=data.result;
 image('target-preview',data.images.target);$('decision').textContent=r.decision;$('decision').className='decision '+r.decision;$('time').textContent=`Core ${r.timings_ms.total.toFixed(1)} ms · 요청 ${data.request_ms.toFixed(1)} ms`;$('reason').textContent=r.decision_reasons.map(x=>reasons[x]||x).join(' · ');
 const overlay=$('overlay');overlay.replaceChildren();overlay.setAttribute('viewBox',`0 0 ${data.inputs.target.width} ${data.inputs.target.height}`);
 if(r.candidate_polygon){const polygon=document.createElementNS('http://www.w3.org/2000/svg','polygon');polygon.setAttribute('points',r.candidate_polygon.map(p=>p.join(',')).join(' '));if(!r.matched)polygon.classList.add('rejected');overlay.append(polygon);}
 $('location-note').textContent=r.candidate_polygon?(r.matched?'초록 실선: 승인된 검출 영역':'빨강 점선: 엔진이 반환한 거부 후보 · 검출 확정 아님'):'엔진이 후보 영역을 생성하지 못했습니다. 표시할 검출 영역이 없습니다.';
 for(const [id,key] of [['candidate','candidate'],['aligned-reference','aligned_reference'],['aligned-candidate','aligned_candidate'],['stroke-difference','stroke_difference']])image(id,data.images[key]);diagnostics(r);$('progress').textContent='추론 완료 · 기준 서명을 유지하고 검사 사진을 교체할 수 있습니다.';
 }catch(error){clearDisplayOnly();$('decision').textContent='추론 오류';$('error').textContent=error.message;$('error').hidden=false;$('progress').textContent='입력 또는 서버 상태를 확인하고 다시 검색하세요.';}
 finally{busy=false;$('match-form').removeAttribute('aria-busy');controls();}
};
$('export').onclick=()=>{
 if(!current)return;const expected=$('expected').value||null;
 const clean=data=>{const {images,...rest}=data;return rest;};
 const capture={schema_version:'m03-b-capture/1',exported_at:new Date().toISOString(),expected_decision:expected,positive:expected===null?null:expected==='MATCH',notes:$('notes').value,
 inputs:{reference:{...current.inputs.reference,filename:$('reference').files[0].name},target:{...current.inputs.target,filename:$('target').files[0].name}},
 results:Object.fromEntries(Object.entries(results).map(([key,data])=>[key,clean(data)])),
 manifest_mapping:{schema_version:'m03-a/1',status:'needs_curation',required:['local image paths','reference identity_group and split','source','conditions','content_kind','capture metadata for real_capture','ground-truth polygons for positive cases'],policy:'사용자 예상 판정만 정답으로 사용합니다. 검출 좌표는 정답 다각형으로 복사하지 않습니다. 정답 미지정은 평가에서 제외합니다.'}};
 const url=URL.createObjectURL(new Blob([JSON.stringify(capture,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`signature-case-${Date.now()}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('save-status').textContent='결과 JSON 다운로드를 요청했습니다.';
};
fetch('/api/health').then(r=>{if(!r.ok)throw Error();return r.json();}).then(()=>$('health').textContent='서버 연결됨 · 로컬 추론').catch(()=>$('health').textContent='서버 연결 실패');

let roi=null, roiImage=null, drag=null, roiLoad=0;
const roiCanvas=$('roi-canvas'), ctx=roiCanvas.getContext('2d');
async function loadROI(url){
 const generation=++roiLoad;roi=null;roiImage=null;$('roi-editor').hidden=!url;if(!url)return;
 const img=new Image();img.src=url;try{await img.decode();}catch(error){if(generation===roiLoad){$('error').textContent='기준 이미지를 읽을 수 없습니다. JPEG, PNG, WebP 파일을 선택하세요.';$('error').hidden=false;}return;}if(generation!==roiLoad)return;roiImage=img;restoreROI();
}
function restoreROI(){if(!roiImage)return;roi={x:0,y:0,width:roiImage.naturalWidth,height:roiImage.naturalHeight,rotation:0};updateROI();}
function updateROI(){
 clearResult();for(const key of ['x','y','width','height'])$('roi-'+key).value=roi[key];
 const scale=Math.min(1,800/Math.max(roiImage.naturalWidth,roiImage.naturalHeight));
 roiCanvas.width=Math.round(roiImage.naturalWidth*scale);roiCanvas.height=Math.round(roiImage.naturalHeight*scale);
 ctx.drawImage(roiImage,0,0,roiCanvas.width,roiCanvas.height);ctx.strokeStyle='#167047';ctx.lineWidth=2;ctx.strokeRect(roi.x*scale,roi.y*scale,roi.width*scale,roi.height*scale);
 const preview=document.createElement('canvas'), swap=roi.rotation%180!==0;
 preview.width=swap?roi.height:roi.width;preview.height=swap?roi.width:roi.height;
 const c=preview.getContext('2d');c.translate(preview.width/2,preview.height/2);c.rotate(roi.rotation*Math.PI/180);
 c.drawImage(roiImage,roi.x,roi.y,roi.width,roi.height,-roi.width/2,-roi.height/2,roi.width,roi.height);
 image('reference-preview',preview.toDataURL('image/png'));$('roi-info').textContent=`${roi.width} × ${roi.height} px · 시계 방향 ${roi.rotation}°`;
}
function position(event){const r=roiCanvas.getBoundingClientRect();return [Math.max(0,Math.min(roiImage.naturalWidth,Math.round((event.clientX-r.left)/r.width*roiImage.naturalWidth))),Math.max(0,Math.min(roiImage.naturalHeight,Math.round((event.clientY-r.top)/r.height*roiImage.naturalHeight)))];}
roiCanvas.onpointerdown=e=>{if(busy||!roi)return;drag=position(e);roiCanvas.setPointerCapture(e.pointerId);};
roiCanvas.onpointermove=e=>{if(!drag||busy)return;const p=position(e);const width=Math.abs(p[0]-drag[0]),height=Math.abs(p[1]-drag[1]);if(width<16||height<16)return;roi={...roi,x:Math.min(drag[0],p[0]),y:Math.min(drag[1],p[1]),width,height};updateROI();};
roiCanvas.onpointerup=()=>drag=null;roiCanvas.onpointercancel=()=>drag=null;
for(const key of ['x','y','width','height'])$('roi-'+key).onchange=()=>{if(!roi)return;const next={...roi,[key]:Math.round(Number($('roi-'+key).value))};if(next.x>=0&&next.y>=0&&next.width>=16&&next.height>=16&&next.x+next.width<=roiImage.naturalWidth&&next.y+next.height<=roiImage.naturalHeight){roi=next;}updateROI();};
$('roi-rotate').onclick=()=>{if(roi){roi.rotation=(roi.rotation+90)%360;updateROI();}};$('roi-restore').onclick=restoreROI;

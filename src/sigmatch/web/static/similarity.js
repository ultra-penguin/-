'use strict';
const $ = id => document.getElementById(id);
const regions = {};
let busy = false, result = null;
function invalidate() {
  result = null; $('decision').textContent = '비교 대기'; $('decision').dataset.value = '';
  $('summary').textContent = '현재 선택 영역으로 비교하세요.'; $('details').textContent = '아직 실행하지 않았습니다.';
  $('download').disabled = true; $('error').hidden = true;
  ['reference','target'].forEach(k => $('normalized-'+k).hidden = true);
}
function ready() { $('compare').disabled = busy || !regions.reference?.image || !regions.target?.image; }
function update(k) {
  const r = regions[k]; if (!r.image) return;
  const c = $(k+'-canvas'), ctx = c.getContext('2d');
  ctx.clearRect(0,0,c.width,c.height);ctx.drawImage(r.image,0,0,c.width,c.height);
  const scale = c.width/r.image.width, e = r.edit;
  ctx.strokeStyle='#176342';ctx.lineWidth=2;ctx.fillStyle='rgba(23,99,66,.12)';
  ctx.fillRect(e.x*scale,e.y*scale,e.width*scale,e.height*scale);ctx.strokeRect(e.x*scale,e.y*scale,e.width*scale,e.height*scale);
  ['x','y','width','height'].forEach(f => $(k+'-'+f).value = e[f]);
  $(k+'-info').textContent = `${r.image.width} × ${r.image.height}px · 선택 ${e.width} × ${e.height}px`;
}
function full(k) { const r=regions[k];if(!r.image)return;r.edit={x:0,y:0,width:r.image.width,height:r.image.height,rotation:0};invalidate();update(k); }
for (const k of ['reference','target']) {
  const r=regions[k]={image:null,edit:null,drag:null};
  for (const [f,title] of [['x','X'],['y','Y'],['width','너비'],['height','높이']]) {
    const label=document.createElement('label');label.textContent=title;
    const input=document.createElement('input');input.type='number';input.id=k+'-'+f;input.min=f==='width'||f==='height'?16:0;
    input.addEventListener('change',()=>{
      if(!r.image)return;let v=Number(input.value);
      if(!Number.isInteger(v)){update(k);return;}
      const e={...r.edit,[f]:v};
      if(e.x<0||e.y<0||e.width<16||e.height<16||e.x+e.width>r.image.width||e.y+e.height>r.image.height){update(k);return;}
      r.edit=e;invalidate();update(k);
    });label.append(input);$(k+'-fields').append(label);
  }
  $(k+'-file').addEventListener('change',async()=>{
    invalidate();r.image=null;const loadId=r.loadId=(r.loadId||0)+1;ready();const file=$(k+'-file').files[0];if(!file)return;
    if(file.size>15*1024*1024){$('error').textContent='파일은 15 MiB 이하여야 합니다.';$('error').hidden=false;return;}
    const url=URL.createObjectURL(file), image=new Image();
    try {await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=reject;image.src=url;});
      if(loadId!==r.loadId)return;
      if(Math.min(image.width,image.height)<16||image.width*image.height>24000000||Math.max(image.width,image.height)>12000)throw new Error();
      r.image=image;const c=$(k+'-canvas');const scale=Math.min(1,600/image.width,340/image.height);c.width=Math.max(1,Math.round(image.width*scale));c.height=Math.max(1,Math.round(image.height*scale));full(k);
    } catch { $('error').textContent='이미지를 읽을 수 없거나 크기 제한을 초과했습니다.';$('error').hidden=false; }
    finally {URL.revokeObjectURL(url);ready();}
  });
  $(k+'-full').onclick=()=>full(k);
  const c=$(k+'-canvas');
  function point(e){const box=c.getBoundingClientRect();return{x:Math.round(Math.max(0,Math.min(1,(e.clientX-box.left)/box.width))*r.image.width),y:Math.round(Math.max(0,Math.min(1,(e.clientY-box.top)/box.height))*r.image.height)};}
  c.onpointerdown=e=>{if(busy||!r.image)return;r.drag=point(e);c.setPointerCapture(e.pointerId);};
  c.onpointerup=e=>{if(!r.drag||busy)return;const p=point(e),x=Math.min(p.x,r.drag.x),y=Math.min(p.y,r.drag.y),w=Math.abs(p.x-r.drag.x),h=Math.abs(p.y-r.drag.y);r.drag=null;if(w>=16&&h>=16){r.edit={x,y,width:w,height:h,rotation:0};invalidate();update(k);}};
}
$('model').onchange=invalidate;
$('similarity-form').onsubmit=async e=>{
  e.preventDefault();if(busy)return;invalidate();busy=true;
  document.querySelectorAll('form input,form button,form select').forEach(el=>el.disabled=true);$('status').textContent='비교 중 · 최초 실행 시 모델 로딩이 포함됩니다.';
  try {const data=new FormData();for(const k of ['reference','target'])data.append(k,$(k+'-file').files[0]);
    data.append('model',$('model').value);data.append('edits',JSON.stringify({reference:regions.reference.edit,target:regions.target.edit}));
    const response=await fetch('/api/similarity/compare',{method:'POST',body:data});const payload=await response.json();if(!response.ok)throw new Error(payload.detail||'비교 요청 실패');
    result=payload;$('decision').textContent=payload.decision;$('decision').dataset.value=payload.decision;
    $('summary').textContent=`${payload.model==='enhanced'?'작성자 약지도 유사도':'형태 유사도'} ${payload.similarity===null?'측정 불가':payload.similarity.toFixed(4)} · ${payload.model} · 추론 ${payload.inference_ms.toFixed(1)} ms · 전체 ${payload.request_ms.toFixed(1)} ms · 기준 캐시 ${payload.cache_hit?'재사용':'등록'}`;
    $('details').textContent=JSON.stringify({...payload,images:undefined},null,2);
    for(const k of ['reference','target']){$('normalized-'+k).src=payload.images[k];$('normalized-'+k).hidden=false;}
    $('download').disabled=false;$('status').textContent='비교 완료';
  }catch(error){$('error').textContent=error.message;$('error').hidden=false;$('status').textContent='비교 실패';}
  finally{busy=false;document.querySelectorAll('form input,form button,form select').forEach(el=>el.disabled=false);ready();}
};
$('clear').onclick=async()=>{if(busy)return;invalidate();for(const k of ['reference','target']){regions[k].image=null;regions[k].loadId=(regions[k].loadId||0)+1;$(k+'-file').value='';const c=$(k+'-canvas');c.getContext('2d').clearRect(0,0,c.width,c.height);$(k+'-info').textContent='선택된 이미지 없음';}ready();try{const response=await fetch('/api/similarity/cache',{method:'DELETE'});if(!response.ok)throw new Error();$('status').textContent='입력·기준 캐시를 초기화했습니다.';}catch{$('status').textContent='입력 초기화 완료 · 서버 캐시 초기화 실패';}};
$('download').onclick=()=>{if(!result)return;const url=URL.createObjectURL(new Blob([JSON.stringify({...result,images:undefined},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='signature-similarity.json';a.click();URL.revokeObjectURL(url);};

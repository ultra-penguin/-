const result = document.querySelector('#result');
document.querySelector('#collection').addEventListener('submit', async e => {
  e.preventDefault();
  const data = new FormData(e.target); data.set('policy', 'm04-d-v1');
  try { const r = await fetch('/api/collection', {method:'POST',body:data}); const value = await r.json(); result.textContent=JSON.stringify(value,null,2); if(r.ok) e.target.reset(); }
  catch { result.textContent='저장 요청에 실패했습니다.'; }
});
document.querySelector('#withdraw').addEventListener('submit', async e => {
  e.preventDefault(); const data=new FormData(e.target);
  try { const r=await fetch('/api/collection/'+encodeURIComponent(data.get('id')), {method:'DELETE',headers:{'X-Withdrawal-Token':data.get('token')}}); result.textContent=JSON.stringify(await r.json(),null,2); }
  catch { result.textContent='삭제 요청에 실패했습니다.'; }
});

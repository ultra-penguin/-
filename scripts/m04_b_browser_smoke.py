"""Real browser workflow: reference ROI only, multiple hits, debug, caps and model choice."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/m04_b'


def main():
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8005');args=p.parse_args()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True);page=browser.new_page(viewport={'width':1440,'height':1100})
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(args.url+'/retrieval')
        for key,name in [('reference','demo-reference.png'),('target','demo-target.png')]:
            page.locator('#'+key+'-file').set_input_files(OUT/name)
            page.wait_for_function('key => document.getElementById(key+"-info").textContent.includes("px")',arg=key)
        # Actual pointer-drag on the reference; target has no ROI controls.
        c=page.locator('#reference-canvas');box=c.bounding_box()
        page.mouse.move(box['x']+box['width']*.025,box['y']+box['height']*.1);page.mouse.down()
        page.mouse.move(box['x']+box['width']*.95,box['y']+box['height']*.95);page.mouse.up()
        assert page.locator('#target-fields').count()==0
        with page.expect_response('**/api/similarity/search') as response:page.locator('#compare').click()
        payload=response.value.json();assert response.value.status==200,payload
        assert len([c for c in payload['detections'] if c['decision']=='SIMILAR'])==2,payload
        page.wait_for_function("() => document.getElementById('status').textContent==='검색 완료'")
        page.locator('#debug').check()
        assert page.locator('#candidates button').count()==len(payload['candidates'])
        page.locator('#candidates button').last.click()
        assert page.locator('#normalized-target').is_visible()
        page.screenshot(path=OUT/'retrieval-desktop.png',full_page=True)
        with page.expect_response('**/api/similarity/search') as response:page.locator('#compare').click()
        assert response.value.json()['cache_hit']
        models={}
        for name in ('signet','dinov2'):
            page.locator('#model').select_option(name)
            assert page.locator('#download').is_disabled() and page.locator('#candidates button').count()==0
            with page.expect_response('**/api/similarity/search',timeout=60000) as response:page.locator('#compare').click()
            data=response.value.json();assert response.value.status==200,data
            assert data['model']==name and data['candidates']
            models[name]={'request_ms':data['request_ms'],'decision':data['decision'],'loaded_only_when_selected':True}
        page.locator('#model').select_option('classical');page.locator('#max-candidates').fill('1')
        with page.expect_response('**/api/similarity/search') as response:page.locator('#compare').click()
        capped=response.value.json();assert 'candidate_limit' in capped['reasons'] and not capped['complete']
        page.wait_for_function("() => document.getElementById('coverage').textContent.includes('후보 수 제한')")
        page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=OUT/'retrieval-mobile.png',full_page=True)
        with page.expect_download() as download:page.locator('#download').click()
        assert download.value.suggested_filename=='signature-retrieval.json'
        page.locator('#clear').click()
        page.wait_for_function("() => document.getElementById('status').textContent.includes('캐시를 초기화')")
        assert page.locator('#compare').is_disabled()
        for path in ('/','/similarity'):
            page.goto(args.url+path);assert page.locator('a[href="/retrieval"]').count()==1
        assert not errors,errors
        (OUT/'browser-check.json').write_text(json.dumps(dict(reference_drag_roi=True,target_without_roi=True,
            multiple_hits=True,debug_all_candidates=True,candidate_selection_preview=True,cache_reuse=True,
            limits_visible=True,model_switch_invalidates=True,json_download=True,mobile_no_overflow=True,
            existing_pages=True,js_errors=errors,models=models),indent=2)+'\n')
        browser.close()


if __name__=='__main__':main()

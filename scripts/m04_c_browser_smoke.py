"""Browser integration checks; no performance measurements or dataset tuning."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m04_c'
URL='http://127.0.0.1:8006'


def main():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(URL+'/retrieval')
        health=page.request.get(URL+'/api/similarity/health').json()
        assert health['loaded_models']==[]
        for key,name in [('reference','demo-reference.png'),('target','demo-target.png')]:
            page.locator('#'+key+'-file').set_input_files(ROOT/'artifacts/m04_b'/name)
            page.wait_for_function('key => document.getElementById(key+"-info").textContent.includes("px")',arg=key)
        box=page.locator('#reference-canvas').bounding_box()
        page.mouse.move(box['x']+box['width']*.025,box['y']+box['height']*.1)
        page.mouse.down()
        page.mouse.move(box['x']+box['width']*.95,box['y']+box['height']*.95)
        page.mouse.up()
        page.locator('#model').select_option('metric')
        with page.expect_response('**/api/similarity/search') as response:
            page.locator('#compare').click()
        data=response.value.json()
        assert response.value.status==200,data
        assert data['model']=='metric' and data['evaluated_count']>0
        page.wait_for_function("() => document.getElementById('status').textContent==='검색 완료'")
        with page.expect_response('**/api/similarity/search') as response:
            page.locator('#compare').click()
        assert response.value.json()['cache_hit']
        loaded=page.request.get(URL+'/api/similarity/health').json()['loaded_models']
        assert loaded==['metric'],loaded
        page.screenshot(path=OUT/'retrieval-desktop.png',full_page=True)
        page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=OUT/'retrieval-mobile.png',full_page=True)
        page.locator('#model').select_option('classical')
        assert page.locator('#download').is_disabled()
        for route in ('/','/similarity'):
            page.goto(URL+route)
            assert page.locator('a[href="/retrieval"]').count()==1
        assert page.locator('#model option[value="metric"]').count()==1
        assert not errors,errors
        (OUT/'browser-check.json').write_text(json.dumps(dict(metric_search=True,reference_drag=True,
            cache_reuse=True,loaded_models=loaded,unselected_models_not_loaded=True,
            model_change_clears_result=True,mobile_no_overflow=True,existing_pages=True,js_errors=errors),indent=2)+'\n')
        browser.close()

if __name__=='__main__':
    main()

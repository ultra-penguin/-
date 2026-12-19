"""Exercise real browser uploads, two ROIs, CPU inference, invalidation and responsive layout."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m04_a'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--url',default='http://127.0.0.1:8004');args=parser.parse_args()
    temp=ROOT/'data/m04_a/browser';temp.mkdir(parents=True,exist_ok=True)
    image=np.full((300,700,3),255,np.uint8);cv2.putText(image,'Sample',(90,180),cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,3,(0,0,0),3)
    cv2.imwrite(str(temp/'sample.png'),image)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True);page=browser.new_page(viewport={'width':1440,'height':1000})
        errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(args.url+'/similarity')
        for k in ('reference','target'):
            page.locator('#'+k+'-file').set_input_files(temp/'sample.png')
            page.wait_for_function("id => document.getElementById(id).textContent.includes('700')",arg=k+'-info')
            canvas=page.locator('#'+k+'-canvas');box=canvas.bounding_box()
            page.mouse.move(box['x']+box['width']*.1,box['y']+box['height']*.15)
            page.mouse.down();page.mouse.move(box['x']+box['width']*.9,box['y']+box['height']*.9);page.mouse.up()
        with page.expect_response('**/api/similarity/compare') as response:
            page.locator('#compare').click()
        payload=response.value.json();assert payload['decision']=='SIMILAR',payload
        assert payload['edits']['target']['width']<700
        assert payload['edits']['reference']['width']<700
        page.wait_for_function("() => document.getElementById('decision').textContent==='SIMILAR'")
        page.screenshot(path=OUT/'similarity-desktop.png',full_page=True)
        # Same selection must reuse cached reference; updates must discard previous result.
        with page.expect_response('**/api/similarity/compare') as response:page.locator('#compare').click()
        assert response.value.json()['cache_hit']
        page.locator('#model').select_option('dinov2')
        assert page.locator('#decision').inner_text()=='비교 대기'
        with page.expect_response('**/api/similarity/compare') as response:page.locator('#compare').click()
        dino=response.value.json();assert dino['model']=='dinov2' and dino['similarity']>.999
        page.locator('#model').select_option('signet')
        with page.expect_response('**/api/similarity/compare') as response:page.locator('#compare').click()
        signet=response.value.json();assert signet['model']=='signet' and signet['similarity']>.999
        page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=OUT/'similarity-mobile.png',full_page=True)
        page.locator('#target-full').click();assert page.locator('#decision').inner_text()=='비교 대기'
        assert page.locator('#download').is_disabled()
        page.locator('#clear').click()
        page.wait_for_function("() => document.getElementById('status').textContent.includes('캐시를 초기화')")
        assert page.locator('#compare').is_disabled()
        assert not errors,errors
        (OUT/'browser-check.json').write_text(json.dumps(dict(real_api=True,two_roi=True,cache_reuse=True,
            model_switch_clears_result=True,all_three_cpu_models=True,mobile_no_overflow=True,js_errors=errors,
            results={r['model']:{k:r[k] for k in ('decision','similarity','inference_ms','registration_ms','initialization_ms')} for r in (payload,dino,signet)}),indent=2)+'\n')
        browser.close()


if __name__=='__main__':main()

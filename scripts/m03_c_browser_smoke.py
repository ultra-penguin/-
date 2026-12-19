"""Bounded browser check for real ROI requests, rotation and restoration."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/m03_c'
with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={'width':1440,'height':1080})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://127.0.0.1:8001')
    page.locator('#reference').set_input_files(ROOT/'data/m02_r1/holdout/reference_19301.png')
    expect(page.locator('#roi-info')).to_contain_text('480 × 200')
    box=page.locator('#roi-canvas').bounding_box()
    page.mouse.move(box['x']+box['width']*.03,box['y']+box['height']*.03)
    page.mouse.down();page.mouse.move(box['x']+box['width']*.97,box['y']+box['height']*.97);page.mouse.up()
    assert int(page.locator('#roi-width').input_value())<480
    page.locator('#roi-rotate').click()
    expect(page.locator('#roi-info')).to_contain_text('90°')
    page.locator('#target').set_input_files(ROOT/'data/m02_r1/holdout/19301_document.png')
    with page.expect_response('**/api/match') as response:
        page.locator('#search').click()
    data=response.value.json()
    assert data['reference_edit']['rotation']==90
    assert data['reference_edit']['width']<480
    expect(page.locator('#decision')).to_have_text('MATCH')
    page.screenshot(path=str(OUT/'roi-match.png'),full_page=True)
    for width in (1440,390):
        page.set_viewport_size({'width':width,'height':1080})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        a=page.locator('#target-preview').bounding_box();b=page.locator('#overlay').bounding_box()
        assert all(abs(a[k]-b[k])<1 for k in ('x','y','width','height'))
    page.locator('#roi-restore').click()
    expect(page.locator('#roi-info')).to_contain_text('480 × 200 px · 시계 방향 0°')
    assert page.locator('#export').is_disabled()
    page.locator('#target').set_input_files(ROOT/'data/m02_r1/holdout/19301_added.png')
    page.locator('#search').click()
    expect(page.locator('#decision')).to_have_text('NO_MATCH',timeout=30000)
    assert not errors,errors
    (OUT/'browser-check.json').write_text(json.dumps({'status':'passed','checks':['drag ROI','rotation applied in API','MATCH','restore','NO_MATCH','stale result cleared','overlay bounds desktop/mobile','no overflow','no JS errors']},indent=2)+'\n')
    browser.close()
print('Browser check passed')

"""One bounded browser pass using existing synthetic inputs, never real captures.

Install separately: pip install playwright; playwright install chromium
Run with the demo already serving on 127.0.0.1:8000.
"""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/m03_b'
OUT.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={'width':1440,'height':1080}, device_scale_factor=1)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto('http://127.0.0.1:8000')
    page.locator('#reference').set_input_files(ROOT/'data/m02_r1/holdout/reference_19301.png')
    page.locator('#target').set_input_files(ROOT/'data/m02_r1/holdout/19301_document.png')
    page.locator('#search').click()
    expect(page.locator('#decision')).to_have_text('MATCH')
    page.locator('#diagnostics').evaluate('(el)=>el.open=true')
    page.screenshot(path=str(OUT/'desktop-match.png'), full_page=True)
    # SVG and rendered image must have identical bounds before and after resize.
    for width in (1440, 980, 390):
        page.set_viewport_size({'width':width,'height':1080})
        page.wait_for_timeout(80)
        image = page.locator('#target-preview').bounding_box()
        svg = page.locator('#overlay').bounding_box()
        assert all(abs(image[k]-svg[k])<1 for k in ('x','y','width','height'))
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.screenshot(path=str(OUT/'mobile-match.png'), full_page=True)
    page.set_viewport_size({'width':1440,'height':1080})
    page.locator('#target').set_input_files(ROOT/'data/m02_r1/holdout/19301_added.png')
    assert page.locator('#reference').evaluate('(el)=>el.files[0].name') == 'reference_19301.png'
    assert page.locator('#overlay polygon').count() == 0
    assert page.locator('#export').is_disabled()
    page.locator('#search').click()
    expect(page.locator('#decision')).to_have_text('NO_MATCH')
    assert page.locator('#overlay polygon.rejected').count() == 1
    page.locator('#expected').select_option('NO_MATCH')
    page.locator('#notes').fill('합성 Negative: 추가 획 검증')
    with page.expect_download() as download:
        page.locator('#export').click()
    payload=json.loads(Path(download.value.path()).read_text())
    assert payload['expected_decision']=='NO_MATCH'
    assert payload['results']['sift']['result']['decision']=='NO_MATCH'
    assert 'images' not in payload['results']['sift']
    page.screenshot(path=str(OUT/'desktop-no-match.png'),full_page=True)
    page.locator('#reset').click()
    assert page.locator('#search').is_disabled()
    assert page.locator('#target').evaluate('(el)=>el.files.length')==0
    assert not errors, errors
    (OUT/'browser-check.json').write_text(json.dumps(dict(status='passed',synthetic_only=True,
        checks=['MATCH','NO_MATCH','reference retained','stale result cleared','JSON export',
                'overlay bounds at 1440/980/390','no horizontal overflow','reset','no JS errors']),indent=2)+'\n')
    browser.close()
print('Browser smoke passed')

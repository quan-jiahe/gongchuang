"""UI/integration. Only subprocess dashboard --demo and synthetic resources."""
from pathlib import Path
import subprocess
import sys
import os
import time
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parents[1]
def test():
    proc=subprocess.Popen([sys.executable,'-B','dashboard.py','--demo','--port','0'],cwd=ROOT,stdout=subprocess.PIPE,text=True)
    try:
        addr=proc.stdout.readline().split()[0]
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path=os.getenv('B3_BROWSER'),args=['--no-sandbox','--disable-dev-shm-usage'])
            page=browser.new_page(viewport={'width':1320,'height':1040},locale='zh-CN')
            errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(addr,wait_until='domcontentloaded')
            expect(page.locator('#link')).to_have_text('通讯正常')
            expect(page.locator('#uart-detail')).to_contain_text('SW1 (PD3) 采样：松开')
            expect(page.locator('#camera')).to_be_visible()
            expect(page.locator('#notice')).to_contain_text('按下停机')
            assert page.evaluate('''async()=> (await fetch('/api/prepare',{
                method:'POST',headers:{'Content-Type':'application/json'},body:'{}'})).status''')==403
            page.locator('#sim-key').click()
            expect(page.locator('#phase')).to_have_text('SW1 停机')
            expect(page.locator('[data-drive="forward"]')).to_be_disabled()
            page.locator('#sim-key').click()
            page.locator('[data-jog="left:positive"]').click()
            expect(page.locator('#last-run')).to_contain_text('正常到时')
            expect(page.locator('#mark')).to_be_enabled()
            page.locator('#mark').click()
            expect(page.locator('#notice')).to_contain_text('已手工记录 10%')
            data=page.request.get(addr+'/starts.csv').body().decode('utf-8-sig')
            assert 'left,positive,10,' in data
            for role,target,us in [('gate',210,1667),('gimbal',120,1667)]:
                page.locator(f'[data-center="{role}"]').click()
                expect(page.locator(f'#{role} .ref')).to_contain_text('1500')
                page.locator(f'#{role} .deg').fill(str(target))
                page.locator(f'[data-servo="{role}"]').click()
                expect(page.locator(f'#{role} .servo-set')).to_contain_text(f'{target}° / {us}')
                expect(page.locator(f'#{role} .ref')).to_contain_text(str(us))
                expect(page.locator(f'#{role}').get_by_text('无角度反馈')).to_be_visible()
            el=page.locator('[data-drive="forward"]')
            el.scroll_into_view_if_needed()
            expect(el).to_be_enabled()
            box=el.bounding_box()
            page.mouse.move(box['x']+box['width']/2,box['y']+box['height']/2)
            page.mouse.down()
            expect(page.locator('#last-run')).to_contain_text('本次：前进')
            page.wait_for_timeout(1800)
            expect(page.locator('#phase')).to_have_text('动作中')
            page.mouse.up()
            expect(page.locator('#last-run')).to_contain_text('手动停机')
            el=page.locator('[data-drive="left"]');expect(el).to_be_enabled();box=el.bounding_box()
            page.mouse.move(box['x']+box['width']/2,box['y']+box['height']/2)
            page.mouse.down()
            expect(page.locator('#last-run')).to_contain_text('本次：左转')
            page.evaluate("window.dispatchEvent(new Event('blur'))")
            expect(page.locator('#last-run')).to_contain_text('手动停机')
            page.mouse.up()
            page.locator('#stop').click()
            page.wait_for_timeout(300)
            assert not errors,errors
            page.evaluate('scrollTo(0,0)')
            mobile=browser.new_page(viewport={'width':394,'height':800},is_mobile=True,has_touch=True)
            mobile.goto(addr);expect(mobile.locator('#camera')).to_be_visible()
            assert mobile.evaluate('document.documentElement.scrollWidth')==394
            print('Chromium PASS: local handshake, synthetic camera, CSRF denial, single jog, CSV mark, both servo setpoints, hold/release, blur STOP, mobile layout')
    finally:
        proc.terminate();proc.wait(5)
if __name__=='__main__':test()

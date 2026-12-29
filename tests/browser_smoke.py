"""Optional end-to-end smoke: pip install playwright; playwright install chromium.
Run this script from any directory. Uses a temporary loopback server only.
Set PLAYWRIGHT_CHANNEL=chrome to use an installed Chrome browser.
"""
from pathlib import Path
import functools
import http.server
import os
import threading
from playwright.sync_api import sync_playwright, expect

class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

def run():
    docs = Path(__file__).resolve().parents[1] / 'docs'
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(QuietHandler, directory=str(docs)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            launch = {'headless': True}
            if os.getenv('PLAYWRIGHT_CHANNEL'):
                launch['channel'] = os.environ['PLAYWRIGHT_CHANNEL']
            if os.getenv('PLAYWRIGHT_EXECUTABLE'):
                launch['executable_path'] = os.environ['PLAYWRIGHT_EXECUTABLE']
            browser = p.chromium.launch(**launch)
            page = browser.new_page(viewport={'width': 390, 'height': 844})
            errors = []
            page.on('pageerror', lambda exc: errors.append(str(exc)))
            page.goto(f'http://127.0.0.1:{server.server_port}/')
            patterns={'Fist':'00000','One':'01000','Peace':'01100','Three':'01110','Four':'01111','Open Hand':'11111','Pinky':'00001','Thumbs Up':'10000'}
            target=page.locator('#target').inner_text()
            for i,value in enumerate(patterns[target]):
                page.locator(f'[data-i="{i}"]').set_checked(value=='1')
            page.locator('#submit').click()
            expect(page.locator('#score')).to_have_text('Score: 1')
            assert page.locator('#target').inner_text()!=target
            page.locator('#submit').click()
            expect(page.locator('#score')).to_have_text('Score: 1')
            page.locator('[data-i="0"]').set_checked(True)
            page.locator('#restart').click()
            expect(page.locator('#score')).to_have_text('Score: 0')
            assert page.locator('input:checked').count()==0
            page.locator('#tableAll').click()
            expect(page.locator('#batchSummary')).to_contain_text('8 labeled of 32 patterns')
            expect(page.locator('#results tr')).to_have_count(32)
            page.locator('#patterns').fill('00000 00101 11111')
            page.locator('#inspect').click()
            expect(page.locator('#batchSummary')).to_contain_text('2 labeled of 3 patterns')
            expect(page.locator('#results tr')).to_have_count(3)
            expect(page.locator('#results tr').nth(1)).to_contain_text('Unlabelled')
            page.locator('#patterns').fill('01x10')
            page.locator('#inspect').click()
            expect(page.locator('#batchError')).to_contain_text('five-bit patterns')
            expect(page.locator('#results tr')).to_have_count(3)
            page.get_by_role('button',name='Try a synthetic peace sign').click()
            expect(page.locator('#frameResult')).to_have_text('01100 · 2 fingers · Peace')
            page.locator('#hand').select_option('Left')
            expect(page.locator('#frameResult')).to_be_empty()
            page.get_by_role('button',name='Inspect frame').click()
            expect(page.locator('#frameResult')).to_contain_text('11100 · 3 fingers · Unlabelled')
            page.locator('#frame').fill('[]')
            page.locator('#readFrame').click()
            expect(page.locator('#frameError')).to_contain_text('exactly 21')
            expect(page.locator('#frameResult')).to_be_empty()
            page.locator('#exampleFrame').click()
            expect(page.locator('#frameError')).to_be_empty()
            expect(page.locator('#frameResult')).to_contain_text('Peace')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            assert not errors, errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()

if __name__ == '__main__':
    run()
    print('Mobile browser smoke passed')

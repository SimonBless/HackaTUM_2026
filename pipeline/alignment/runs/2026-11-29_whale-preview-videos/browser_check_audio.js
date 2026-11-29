const { chromium } = require('playwright-core');
(async () => {
  const b = await chromium.launch({executablePath: '/usr/bin/google-chrome', args: ['--headless=new', '--no-sandbox', '--autoplay-policy=no-user-gesture-required']});
  const p = await (await b.newContext({viewport: {width: 1280, height: 1000}})).newPage();
  const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto('http://localhost:8766/whale?rec=dswp_heldout', {waitUntil: 'networkidle'});
  await p.waitForFunction(() => typeof P !== 'undefined' && P.src && P.src.id === 'dswp_heldout' && P.segs.length > 0);
  await p.waitForFunction(() => document.querySelector('#p-specimg').complete && document.querySelector('#p-audio').readyState >= 1);
  const box = await p.evaluate(() => { const r = e => { const b = document.querySelector(e).getBoundingClientRect(); return [Math.round(b.width), Math.round(b.height)]; };
    return {stage: r('#p-spec'), audio: r('#p-audio'), img: [document.querySelector('#p-specimg').naturalWidth, document.querySelector('#p-specimg').getBoundingClientRect().width]}; });
  console.log('sizes', JSON.stringify(box));
  // play from 10 s and sample
  await p.evaluate(() => { const a = document.querySelector('#p-audio'); a.muted = true; a.currentTime = 10; return a.play(); });
  let n = 0, badCap = 0, bad5 = 0, badScroll = 0, badBox = 0, caps = new Set();
  for (let k = 0; k < 25; k++) {
    await p.waitForTimeout(120);
    const r = await p.evaluate(() => { const t = P.time(), g = P.segs.find(g => t >= g.t0 && t < g.end), x = P.wins.find(x => t >= x.t0 && t < x.end);
      const tr = new DOMMatrix(getComputedStyle(document.querySelector('#p-specimg')).transform).m41;
      const st = document.querySelector('#p-spec').getBoundingClientRect(), wb = document.querySelector('#p-wbox').getBoundingClientRect(), mid = st.left + st.width / 2;
      return {t, cap: (document.querySelector('#p-cap').firstChild || {}).textContent || '', want: g ? g.word : '',
        top: [...document.querySelectorAll('#p-top5 .topw .w')].map(e => e.firstChild.textContent).join(','),
        want5: x ? [0,1,2,3,4].map(r => P.v.words[P.pred[x.i * P.k + r]]).join(',') : '',
        scrollErrPx: Math.abs(tr + t * 80), boxHidden: document.querySelector('#p-wbox').hidden, inBox: x ? (wb.left <= mid && mid <= wb.right) : true}; });
    n++; if (r.cap !== r.want) badCap++; if (r.top !== r.want5) bad5++; if (r.scrollErrPx > 8) badScroll++; if (!r.inBox) badBox++; caps.add(r.cap);
  }
  console.log(`playing: caption ${n - badCap}/${n}, top-5 ${n - bad5}/${n}, spectrogram offset within 8 px (0.1 s) ${n - badScroll}/${n}, playhead inside the window box ${n - badBox}/${n}, ${caps.size} captions`);
  await p.evaluate(() => document.querySelector('#p-audio').pause());
  // click 200 px right of the playhead: should jump 2.5 s ahead
  const before = await p.evaluate(() => P.time());
  const st = await p.$eval('#p-spec', e => { const r = e.getBoundingClientRect(); return {x: r.left + r.width / 2 + 200, y: r.top + r.height / 2}; });
  await p.mouse.click(st.x, st.y);
  await p.waitForTimeout(400);
  const after = await p.evaluate(() => { const a = document.querySelector('#p-audio'); a.pause(); return a.currentTime; });
  console.log(`click 200 px right of the playhead: ${before.toFixed(2)} s -> ${after.toFixed(2)} s (want about +2.5 s)`);
  await p.evaluate(() => { document.querySelector('#p-audio').currentTime = 21.0; });
  await p.waitForTimeout(500);
  await p.evaluate(() => window.scrollTo(0, document.querySelector('#p-note').getBoundingClientRect().top + scrollY - 10));
  await p.screenshot({path: 'audio_after.png'});
  console.log('errors', errs.length ? errs : 'none');
  await b.close();
})().catch(e => { console.error(e); process.exit(1); });
